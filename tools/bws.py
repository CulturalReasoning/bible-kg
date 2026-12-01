"""Best-worst scaling: tuples for expert/LLM annotation

"""
from __future__ import annotations

import collections
import csv
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import requests
from requests.adapters import HTTPAdapter

from .corpus import Corpus
from .gold import GoldSet
from .paths import ANNOTATIONS, PER_QUERY_OOF, annotation_file
from .rounds import model_slug, record_input, record_model
from .sparse import BM25Retriever
from .text import jaccard, load_dacy_tokens

TOP_K = 3            #: candidates taken from each retriever
REPS = 4             #: tuples each pair appears in
TUPLE_SIZE = 4
MAX_PER_ANNOTATION = 2   #: pairs sharing one Blixen passage inside a tuple
MAX_PER_BIN = 2          #: pairs from one bin inside a tuple
DEFAULT_SEED = 20260906

BINS = ("1_both", "2_bm25_only", "3_dfmft_only_jac", "4_dfmft_only_zero")

# ---- LLM best-worst annotation -----------------------------------------

MUNIN_MODEL = "danish-foundation-models/munin-qwen3.5-9B"
DEEPSEEK_MODEL = "deepseek-flash"
ANTHROPIC_MODEL = "claude-sonnet-5-5"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: models that accept the server-side refusal fallback (skill: Fable/Opus/Sonnet 5)
ANTHROPIC_FALLBACK_MODELS = ("claude-fable-5-2", "claude-mythos-5-2",
                             "claude-fable-5-1", "claude-mythos-5-1",
                             "claude-opus-5-5", "claude-opus-5",
                             "claude-sonnet-5-5")
BACKENDS = ("munin", "deepseek", "anthropic")
MAX_NEW_TOKENS = 512
ANTHROPIC_MAX_TOKENS = 8192
RETRIES = 5
DEFAULT_WORKERS = 30   #: concurrent API requests (DeepSeek limit is 2500 for deepseek-flash)

# requests' default pool holds only 10 connections, which would throttle the threads
_DEEPSEEK_SESSION = requests.Session()
_DEEPSEEK_SESSION.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=512))

_LABEL_PAIR = re.compile(r"\b(best|worst)\b\s*[:=]?\s*(?:\w+\s+){0,2}[\"']?([1-4])\b",
                          re.IGNORECASE)

LABELS = "1234"
CHOICES = set(LABELS)

SYSTEM_PROMPT = (
    "You are an expert on intertextuality between Danish literature and the "
    "Danish Bible. You judge how convincing a proposed intertextual reference "
    "is: a passage from Karen Blixen's short stories paired with a candidate "
    "Bible verse. A valid intertextual reference can be a quotation that "
    "reproduces distinctive wording from a biblical source passage, allowing "
    "for minor linguistic variation, a paraphrase that reformulates the "
    "content of a localized source passage without preserving its wording, or "
    "an allusion that evokes a particular biblical passage, event, figure, or "
    "motif more indirectly. The Blixen passage is shown together with its "
    "surrounding context, where the passage itself is marked with [[double "
    "brackets]]. In a best-worst scaling task you must pick, among four "
    "candidate pairs, the pair with the most convincing intertextual "
    "relationship (BEST) and the pair with the least convincing one (WORST)."
)

# Few-shot example: tuple Q0001 from ANNOTATIONS/bws_tuples.csv, annotated by
# an expert (BEST=3, WORST=1).
FEW_SHOT = [
    {
        "blixen_text": ("som Samson, da han stod op om Midnat og tog fat paa "
                        "Dørene af Stadens Port og paa begge Stolperne, og "
                        "løftede dem op med Bommen og lagde dem paa sine "
                        "Skuldre og bar dem op paa Bjergets Top, som er lige "
                        "for Hebron"),
        "blixen_context": ("… denne Pige parat til at ride bort fra "
                           "Seven-Klostret ligervis [[som Samson, da han stod "
                           "op om Midnat og tog fat paa Dørene af Stadens Port "
                           "og paa begge Stolperne, og løftede dem op med "
                           "Bommen og lagde dem paa sine Skuldre og bar dem op "
                           "paa Bjergets Top, som er lige for Hebron]]. Men "
                           "hvis hun nu virkelig skulde faa Øje paa …"),
        "reference": "Esajas' Bog 46:7",
        "bible_text": ("De løfte den op, de bære den paa Skuldrene og sætte "
                       "den paa dens Sted; der staar den, den viger ikke fra "
                       "sit Sted, vil nogen end raabe til den, skal den dog "
                       "ikke svare, den kan ikke frelse nogen af hans Nød."),
    },
    {
        "blixen_text": "prædikede for os om vor Forfængelighed, og alle Tings Forgængelighed",
        "blixen_context": ("… straalende Øjne. »Hvor de gamle Tanter havde "
                           "Ret, naar de [[prædikede for os om vor "
                           "Forfængelighed, og alle Tings Forgængelighed]]: De "
                           "Folk, der raader de Unge til, fremfor alt, …"),
        "reference": "Prædikerens Bog 6:11",
        "bible_text": ("Thi der er mange Ting, de foraarsage megen "
                       "Forfængelighed; hvad Fordel har et Menneske deraf?"),
    },
    {
        "blixen_text": "ren af Hjertet",
        "blixen_context": ("… som var den vor egen. Hvis jeg havde været saa "
                           "[[ren af Hjertet]] som hun var, kunde jeg vel have "
                           "tænkt paa at …"),
        "reference": "Ordsprogenes Bog 20:9",
        "bible_text": "Hvo kan sige: Jeg har renset mit Hjerte; jeg er ren for min Synd?",
    },
    {
        "blixen_text": "i din egen hellige Bog, at alle Ting tjener den tilgode, der elsker Gud",
        "blixen_context": ("… hvor som helst jeg færdes. Det staar jo ogsaa "
                           "skrevet [[i din egen hellige Bog, at alle Ting "
                           "tjener den tilgode, der elsker Gud]].« »Kom nu "
                           "denne Kærlighedserklæring,« spurgte Lincoln, »fra "
                           "Hjertet? Eller …"),
        "reference": "Salmernes Bog 119:128",
        "bible_text": ("Derfor holder jeg alle dine Befalinger om alle Ting "
                       "for at være rette; jeg hader al Løgnens Vej. XVII."),
    },
]
FEW_SHOT_ANSWER = {
    "best": "3",
    "worst": "1"
}

# Few-shot pairs for aligning an LLM with human annotators. The pairs come
# from the binary judgement sheet agent_extracted_15: for "Alexander" and
# "Jens", `positive` holds pairs that annotator accepted while the other
# rejected, and `negative` holds the reverse. "neutral" is the control: pairs
# both annotators agreed on (every positive agreement is a repeat of a
# benchmark entry). Judgement provenance, batch and pair_id are not shown in
# the prompt. Source: the sheets in data/human_disagreement.
CANDIDATES = {
    "Alexander": {
        "positive": [
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0115",
                "annotator_judgement": "y",
                "other_judgement": "n",
                "blixen_text": ("Hvis jeg efter vor nuværende Verdens Undergang blev "
                                "sat til at udse noget enkelt Menneske til at skabe "
                                "en ny Verden"),
                "blixen_context": ("Maaske var de to Sider af hans Natur til syvende "
                                   "og sidst Een og den samme: Alt syntes ham muligt "
                                   "og alt i lige Grad skikket til at føje sig ind "
                                   "med en skøn og harmonisk Verdensplan. Paven selv "
                                   "sagde siden om ham: »Hvis jeg efter vor "
                                   "nuværende Verdens Undergang blev sat til at udse "
                                   "noget enkelt Menneske til at skabe en ny Verden, "
                                   "vilde den eneste, til hvem jeg turde betro "
                                   "Opgaven, være min unge Hamilcar.« Hvorpaa han dog "
                                   "hurtigt gjorde Korsets Tegn et Par Gange."),
                "reference": "Johannes' Åbenbaring 21:1",
                "bible_text": ("Og jeg saa en ny Himmel og en ny Jord; thi den "
                               "forrige Himmel og den forrige Jord var veget bort, "
                               "og Havet var ikke mere."),
            },
        ],
        "negative": [
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0116",
                "annotator_judgement": "n",
                "other_judgement": "y",
                "blixen_text": "man havde set ham gaa paa Bølgerne",
                "blixen_context": ("Medens han boede i Norderney, gjorde den haarde "
                                   "og tunge Kystbefolkning sig mærkelige "
                                   "Forestillinger om ham. Efter Oversvømmelsen var "
                                   "der mange, som fortalte, at man havde set ham gaa "
                                   "paa Bølgerne. Han kan ikke have fundet denne "
                                   "Bedrift let at løbe til, thi han var en af dem, "
                                   "hvem Døden allerførst kom op til og saa i Øjnene, "
                                   "og Blikket mærkede ham for Resten af hans "
                                   "Levetid."),
                "reference": "Jobs Bog 9:8",
                "bible_text": ("han er ene den, som udbreder Himmelen, og som træder "
                               "paa Havets Bølger;"),
            },
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0245",
                "annotator_judgement": "n",
                "other_judgement": "y",
                "blixen_text": "nedlagte med Myrrha og balsamiske Urter",
                "blixen_context": ("Det var dem en Tilfredsstillelse, at de vilde "
                                   "komme til at forsvinde saa overmaade yndefuldt. "
                                   "De kunde ikke gaa i Fordærvelse, som det hændte "
                                   "nogle af deres Venner, for de var allerede, som om "
                                   "de havde været elegante aandelige Mumier, nedlagte "
                                   "med Myrrha og balsamiske Urter. Naar de var i "
                                   "deres venlige Humør, og især i Omgangen med de "
                                   "yngre Generationer, udspredte de en fin, krydret "
                                   "Duft af Hellighed, en Odor sanctitatis, som sad de "
                                   "unge Mennesker lifligt i Næsen hele Livet "
                                   "igennem."),
                "reference": "Johannesevangeliet 19:39-40",
                "bible_text": ("Men ogsaa Nikodemus, som første Gang var kommen til "
                               "Jesus om Natten, kom og bragte en Blanding af Myrra "
                               "og Aloe, omtrent hundrede Pund. De toge da Jesu "
                               "Legeme og bandt det i Linklæder med de vellugtende "
                               "Urter, som Jødernes Skik er at fly Lig til Jorde."),
            },
        ],
    },
    "Jens": {
        "positive": [
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0116",
                "annotator_judgement": "y",
                "other_judgement": "n",
                "blixen_text": "man havde set ham gaa paa Bølgerne",
                "blixen_context": ("Medens han boede i Norderney, gjorde den haarde "
                                   "og tunge Kystbefolkning sig mærkelige "
                                   "Forestillinger om ham. Efter Oversvømmelsen var "
                                   "der mange, som fortalte, at man havde set ham gaa "
                                   "paa Bølgerne. Han kan ikke have fundet denne "
                                   "Bedrift let at løbe til, thi han var en af dem, "
                                   "hvem Døden allerførst kom op til og saa i Øjnene, "
                                   "og Blikket mærkede ham for Resten af hans "
                                   "Levetid."),
                "reference": "Jobs Bog 9:8",
                "bible_text": ("han er ene den, som udbreder Himmelen, og som træder "
                               "paa Havets Bølger;"),
            },
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0245",
                "annotator_judgement": "y",
                "other_judgement": "n",
                "blixen_text": "nedlagte med Myrrha og balsamiske Urter",
                "blixen_context": ("Det var dem en Tilfredsstillelse, at de vilde "
                                   "komme til at forsvinde saa overmaade yndefuldt. "
                                   "De kunde ikke gaa i Fordærvelse, som det hændte "
                                   "nogle af deres Venner, for de var allerede, som om "
                                   "de havde været elegante aandelige Mumier, nedlagte "
                                   "med Myrrha og balsamiske Urter. Naar de var i "
                                   "deres venlige Humør, og især i Omgangen med de "
                                   "yngre Generationer, udspredte de en fin, krydret "
                                   "Duft af Hellighed, en Odor sanctitatis, som sad de "
                                   "unge Mennesker lifligt i Næsen hele Livet "
                                   "igennem."),
                "reference": "Johannesevangeliet 19:39-40",
                "bible_text": ("Men ogsaa Nikodemus, som første Gang var kommen til "
                               "Jesus om Natten, kom og bragte en Blanding af Myrra "
                               "og Aloe, omtrent hundrede Pund. De toge da Jesu "
                               "Legeme og bandt det i Linklæder med de vellugtende "
                               "Urter, som Jødernes Skik er at fly Lig til Jorde."),
            },
        ],
        "negative": [
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0113",
                "annotator_judgement": "n",
                "other_judgement": "y (but unsure)",
                "blixen_text": ("i den sorte Fortvivlelsens Nat havde udsendt et "
                                "stort hvidt Lys over de fraadende skumle Bølger"),
                "blixen_context": ("Den benævntes saaledes, fordi den rædselslagne "
                                   "Befolkning midt i sin Elendighed fik Hjælp og "
                                   "Trøst fra en allerede halvt sagnagtig Skikkelse, "
                                   "og følte, at en Skytsengel her var dem nær i "
                                   "Mørket. Mange Aar efter stod det i Bøndernes "
                                   "Erindring som om hans Nærværelse i den sorte "
                                   "Fortvivlelsens Nat havde udsendt et stort hvidt "
                                   "Lys over de fraadende skumle Bølger. Kardinal "
                                   "Hamilcar von Sehested havde tilbragt den Sommer i "
                                   "et lille Fiskerhus noget fra Badestedet, for at "
                                   "samle mange Aars Optegnelser sammen i en Bog om "
                                   "Den Helligaand."),
                "reference": "Matthæusevangeliet 4:16",
                "bible_text": ("det Folk, som sad i Mørke, har set et stort Lys, og "
                               "for dem, som sad i Dødens Land og Skygge, for dem er "
                               "der opgaaet et Lys.“"),
            },
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0115",
                "annotator_judgement": "n",
                "other_judgement": "y",
                "blixen_text": ("Hvis jeg efter vor nuværende Verdens Undergang blev "
                                "sat til at udse noget enkelt Menneske til at skabe "
                                "en ny Verden"),
                "blixen_context": ("Maaske var de to Sider af hans Natur til syvende "
                                   "og sidst Een og den samme: Alt syntes ham muligt "
                                   "og alt i lige Grad skikket til at føje sig ind "
                                   "med en skøn og harmonisk Verdensplan. Paven selv "
                                   "sagde siden om ham: »Hvis jeg efter vor "
                                   "nuværende Verdens Undergang blev sat til at udse "
                                   "noget enkelt Menneske til at skabe en ny Verden, "
                                   "vilde den eneste, til hvem jeg turde betro "
                                   "Opgaven, være min unge Hamilcar.« Hvorpaa han dog "
                                   "hurtigt gjorde Korsets Tegn et Par Gange."),
                "reference": "Johannes' Åbenbaring 21:1",
                "bible_text": ("Og jeg saa en ny Himmel og en ny Jord; thi den "
                               "forrige Himmel og den forrige Jord var veget bort, "
                               "og Havet var ikke mere."),
            },
        ],
    },
    "neutral": {
        "positive": [
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0002",
                "alexander_judgement": "y (repeat)",
                "jens_judgement": "y",
                "blixen_text": "den hellige Jomfru i deres Forlovelsestid",
                "blixen_context": ("Thi jeg har lige fra min Barndom haft den mest "
                                   "indgroede Rædsel for at føde Børn, og da jeg var "
                                   "ung Pige, og en Adelsmand, hvis første Hustru "
                                   "var død i Barselseng, anholdt om min Haand, "
                                   "stillede jeg den Betingelse, at jeg aldrig selv "
                                   "skulde være nødt til at føde ham noget Barn, og "
                                   "for mit smukke Ansigt, og min store Medgifts "
                                   "Skyld, gik han ind herpaa. Denne lille Pige, "
                                   "Anna, var saa yndig, at jeg med mine egne Øjne "
                                   "har set St. Josephs Statue i Basilicaen dreje "
                                   "Hovedet efter hende, saa levende mindede hun ham "
                                   "om den hellige Jomfru i deres Forlovelsestid. "
                                   "Hendes Fødder var som Svanenæb, og Skomageren "
                                   "syede os vore Sko over samme Læst."),
                "reference": "Lukasevangeliet 1:27",
                "bible_text": ("til en Jomfru, som var trolovet med en Mand ved Navn "
                               "Josef, af Davids Hus; og Jomfruens Navn var Maria."),
            },
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0076",
                "alexander_judgement": "y (repeat)",
                "jens_judgement": "y",
                "blixen_text": "det ny Jerusalem",
                "blixen_context": ("Han havde gennem hele sit Liv vænnet sig til "
                                   "Fattigdom og Modgang og havde i Tidens Løb lært "
                                   "sig at leve paa et Slags aandeligt Bogholderi, "
                                   "hvorefter alle jordiske Prøvelser blev "
                                   "Sparepenge, som trak Renter i den anden Verden. "
                                   "Hans egen private Konto kunde opgøres med ganske "
                                   "smaa Tal, det vidste han, men han havde følt sig "
                                   "som Aktionær i den gamle Greves Sorger og i ham "
                                   "set en af Herrens Udvalgte, hvis Skatte i det ny "
                                   "Jerusalem voksede ustandseligt, lig Safir, "
                                   "Chrysopras og Ametyst, som yngler paa egen "
                                   "Haand. Nu var han dybt rystet og vidste ikke, "
                                   "hvad han skulde tro, hvad der for ham var en "
                                   "uudholdelig Tilstand."),
                "reference": "Johannes' Åbenbaring 21:2",
                "bible_text": ("Og jeg saa den hellige Stad, det nye Jerusalem, "
                               "stige ned fra Himmelen fra Gud, beredet som en "
                               "Brud, der er smykket for sin Brudgom."),
            },
        ],
        "negative": [
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0275",
                "alexander_judgement": "n",
                "jens_judgement": "n",
                "blixen_text": "det kommer mig omtrent ud paa eet",
                "blixen_context": ("Det kan ikke mere narre mig til at tro, at den "
                                   "ene Ting er mere værd end den anden. Dagslys og "
                                   "Mørke, Ven og Fjende, det kommer mig omtrent ud "
                                   "paa eet. Hvordan kan man saa forskrække andre, "
                                   "naar man selv har glemt, hvad Frygt er?"),
                "reference": "Jobs Bog 9:22",
                "bible_text": ("Det kommer ud paa eet! Derfor sagde jeg: Han "
                               "udrydder den uskyldige med den skyldige."),
            },
            {
                "batch": "agent_extracted_15",
                "pair_id": "P0336",
                "alexander_judgement": "n",
                "jens_judgement": "n",
                "blixen_text": "Kød og Blod",
                "blixen_context": ("Det var paa Historiens Arena og i dens ophøjede "
                                   "Selskab at han ønskede at leve evigt. Nu var det "
                                   "enten det dybe Indtryk, som Poesien havde gjort "
                                   "paa ham, da den for hans Øjne saa herligt "
                                   "iklædte sig Kød og Blod, eller en medfødt "
                                   "Forkærlighed i hans eget Hjerte, som man maaske "
                                   "ikke vilde have ventet sig hos ham, men hvem kan "
                                   "sige saadan noget, naar man tænker paa, hvor lidt "
                                   "vi i det hele taget ved om Hjerter, – som "
                                   "forvoldte, at denne ene Muse af de ni kom til at "
                                   "spille en saa stor Rolle i hans Liv. Poesien var "
                                   "for ham alt, uden den var der intet rigtigt Ideal "
                                   "i Livet, og heller ikke nogen attraaværdig "
                                   "Udødelighed."),
                "reference": "Matthæusevangeliet 16:17",
                "bible_text": ("Og Jesus svarede og sagde til ham: „Salig er du, "
                               "Simon Jonas’s Søn! thi Kød og Blod har ikke "
                               "aabenbaret dig det, men min Fader, som er i "
                               "Himlene."),
            },
        ],
    },
}


def load_finetuned_rankings() -> dict[str, list[int]]:
    rows = json.loads(annotation_file(PER_QUERY_OOF).read_text(encoding="utf-8"))
    return {row["id"]: row["ft_oof_top20"] for row in rows}


def build_pool(corpus: Corpus, gold: GoldSet) -> list[dict]:
    tokens = load_dacy_tokens()
    tokens.check_alignment(len(corpus))
    corpus_tokens = [set(t) for t in tokens.corpus_stem]
    bm25 = BM25Retriever(tokens.corpus_stem)
    finetuned = load_finetuned_rankings()

    rows: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for reference in gold:
        query_tokens = sorted(set(tokens.query_stem[reference.id]))
        bm25_ranks = {doc: rank for rank, doc
                      in enumerate(bm25.search(query_tokens, 200), start=1)}
        ft_ranks = {int(doc): rank for rank, doc
                    in enumerate(finetuned[reference.id], start=1)}

        excluded = (corpus.duplicates_of(reference.gold)
                    | _adjacent_verses(corpus, reference))
        bm25_top = {d for d in bm25.search(query_tokens, TOP_K) if d not in excluded}
        ft_top = {int(d) for d in finetuned[reference.id][:TOP_K] if int(d) not in excluded}

        for candidate in sorted(bm25_top | ft_top):
            if (reference.id, candidate) in seen:
                continue
            seen.add((reference.id, candidate))
            overlap = jaccard(query_tokens, corpus_tokens[candidate])
            verse = corpus[candidate]
            rows.append({
                "pair_id": f"{reference.id}__{verse.book}{verse.chapter}.{verse.verse}",
                "annotation_id": reference.id,
                "reference": corpus.reference(candidate),
                "category": reference.band,
                "bin": _bin_for(candidate, bm25_top, ft_top, overlap),
                "jaccard": f"{overlap:.3f}",
                "blixen_text": reference.text,
                "bible_text": verse.text,
                "bm25_lemstem_rank": bm25_ranks.get(candidate, ""),
                "dfm_ft_rank": ft_ranks.get(candidate, ""),
            })

    rows.sort(key=lambda r: (r["bin"], r["annotation_id"], r["reference"]))
    return rows


def _adjacent_verses(corpus: Corpus, reference) -> set[int]:
    ordered = sorted(reference.gold)
    first, last = corpus[ordered[0]], corpus[ordered[-1]]
    neighbours = (corpus.index_of(first.book, first.chapter, first.verse - 1),
                  corpus.index_of(last.book, last.chapter, last.verse + 1))
    return {i for i in neighbours if i is not None}


def _bin_for(candidate: int, bm25_top: set[int], ft_top: set[int], overlap: float) -> str:
    if candidate in bm25_top and candidate in ft_top:
        return "1_both"
    if candidate in bm25_top:
        return "2_bm25_only"
    return "3_dfmft_only_jac" if overlap > 0 else "4_dfmft_only_zero"


def build_tuples(pool: list[dict], reps: int = REPS, size: int = TUPLE_SIZE,
                 seed: int = DEFAULT_SEED) -> tuple[list[list[str]], int]:
    """Assign pool rows into 4-tuples. Returns (tuples, dropped slots).

    greedy, fill each tuple from the largest bin that has not hit its cap, skipping
    pairs already in the tuple or over the per-annotation cap
    """
    rng = random.Random(seed)
    by_bin: dict[str, list[str]] = collections.defaultdict(list)
    for row in pool:
        by_bin[row["bin"]].extend([row["pair_id"]] * reps)
    for bin_name in by_bin:
        rng.shuffle(by_bin[bin_name])

    info = {row["pair_id"]: row for row in pool}
    tuples: list[list[str]] = []

    while sum(len(v) for v in by_bin.values()) >= size:
        chosen: list[str] = []
        per_annotation: collections.Counter = collections.Counter()
        per_bin: collections.Counter = collections.Counter()

        while len(chosen) < size:
            available = [b for b in by_bin if by_bin[b] and per_bin[b] < MAX_PER_BIN]
            placed = False
            for bin_name in sorted(available, key=lambda b: -len(by_bin[b])):
                for position, pair_id in enumerate(by_bin[bin_name]):
                    annotation = info[pair_id]["annotation_id"]
                    if pair_id in chosen or per_annotation[annotation] >= MAX_PER_ANNOTATION:
                        continue
                    chosen.append(by_bin[bin_name].pop(position))
                    per_annotation[annotation] += 1
                    per_bin[bin_name] += 1
                    placed = True
                    break
                if placed:
                    break
            if not placed:
                break

        if len(chosen) == size:
            rng.shuffle(chosen)
            tuples.append(chosen)
        else:
            for pair_id in chosen:                # return unusable slots and stop
                by_bin[info[pair_id]["bin"]].append(pair_id)
            break

    return tuples, sum(len(v) for v in by_bin.values())


def write_study(pool: list[dict], tuples: list[list[str]], out_dir: Path) -> tuple[Path, Path]:
    info = {row["pair_id"]: row for row in pool}
    annotator_rows, key_rows = [], []
    for number, tuple_pairs in enumerate(tuples, start=1):
        tuple_id = f"T{number:04d}"
        for position, pair_id in enumerate(tuple_pairs, start=1):
            row = info[pair_id]
            annotator_rows.append({
                "tuple_id": tuple_id, "position": position, "pair_id": pair_id,
                "reference": row["reference"], "blixen_text": row["blixen_text"],
                "bible_text": row["bible_text"], "BEST": "", "WORST": "",
            })
            key_rows.append({
                "tuple_id": tuple_id, "position": position, "pair_id": pair_id,
                "annotation_id": row["annotation_id"], "reference": row["reference"],
                "category": row["category"], "bin": row["bin"], "jaccard": row["jaccard"],
                "bm25_lemstem_rank": row["bm25_lemstem_rank"],
                "dfm_ft_rank": row["dfm_ft_rank"],
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, rows in (("bws_tuples_annotator.csv", annotator_rows),
                       ("bws_tuples_key.csv", key_rows)):
        path = out_dir / name
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    return paths[0], paths[1]


def write_pool(pool: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "bws_annotation_pool.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pool[0].keys()))
        writer.writeheader()
        writer.writerows(pool)
    return path


def load_pool(input_path: Path) -> list[dict]:
    """load the tuples to be annotated. check sanity"""
    with input_path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"no rows found in {input_path}")
    expected = ("tuple_id", "position", "relation", "pair_id", "reference",
                "bible_url", "blixen_text", "blixen_context", "bible_text",
                "BEST", "WORST")
    missing = [field for field in expected if field not in rows[0]]
    if missing:
        raise ValueError(f"missing columns {missing} in {input_path}")
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["tuple_id"], []).append(row)
    tuples: list[dict] = []
    for tuple_id, members in grouped.items():
        members.sort(key=lambda r: int(r["position"]))

        if len(members) != 4:
            raise ValueError(f"something wrong. {tuple_id} has {len(members)} rows ")
        tuples.append({"tuple_id": tuple_id, "members": members})
    return tuples


def _gold_picks(members: list[dict]) -> tuple[str, str]:
    """gold BEST/WORST from the input rows, marked with an "x" in the columns"""
    marked = lambda column: next(
        (member["position"] for member in members
         if member.get(column, "").strip().lower() == "x"), "")
    return marked("BEST"), marked("WORST")


def _format_candidates(candidates: list[dict]) -> str:
    blocks = []
    for label, member in zip(LABELS, candidates):
        blocks.append(
            f"{label}.\n"
            f"Blixen passage: {member['blixen_text']}\n"
            f"Context: {member['blixen_context']}\n"
            f"Bible verse ({member['reference']}): {member['bible_text']}")
    return "\n\n".join(blocks)


def build_messages(tup: dict, human_name: str | None = None) -> list[dict]:
    """The prompt for one tuple that contains four pairs of texts.

    The fixed expert few-shot example is always shown. With `human_name`
    ("Alexander", "Jens", or "neutral"), positive and negative pairs are added
    after it: Alexander/Jens contribute pairs the other annotator disagreed
    with, while neutral contributes pairs both annotators agreed on as a
    control for the effect of adding examples at all.
    """
    if human_name is not None and human_name not in CANDIDATES:
        raise ValueError(f"unknown human_name {human_name!r}; choose from "
                         f"{', '.join(CANDIDATES)}")

    if human_name is not None:
        examples = (
            "Here are examples of positive pairs, where an expert judged that "
            "the Blixen passage and the Bible verse have an intertextual relationship:\n\n"
            f"{_format_candidates(CANDIDATES[human_name]['positive'])}\n\n"
            "Here are examples of negative pairs, where an expert judged that "
            "the Blixen passage and the Bible verse do NOT have an intertextual relationship:\n\n"
            f"{_format_candidates(CANDIDATES[human_name]['negative'])}\n\n"
        )
        examples += (
        "Here is an example of the best-worst scaling task, annotated by an expert:\n\n"
        f"{_format_candidates(FEW_SHOT)}\n\n"
        "Expert answer: "
        + json.dumps(FEW_SHOT_ANSWER, ensure_ascii=False) + "\n\n"
    )
    else:
        examples = (
            "Here is an example of the best-worst scaling task, annotated by an expert:\n\n"
            f"{_format_candidates(FEW_SHOT)}\n\n"
            "Expert answer: "
            + json.dumps(FEW_SHOT_ANSWER, ensure_ascii=False) + "\n\n"
        )
    user = (
        examples
        + "Now judge the four candidate pairs below in the same way:\n\n"
        f"{_format_candidates(tup['members'])}\n\n"
        'Answer with JSON only: {"best": "<1|2|3|4>", "worst": "<1|2|3|4>", '
        '"best_reason": "one short sentence", "worst_reason": "one short sentence"}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


class MuninBackend:
    """The local munin model, loaded on the GPU through huggingface transformers.

    Generations are returned in the same OpenAI-style shape as the API
    backends, so the parsing and saving code below is shared.
    """

    def __init__(self, model_name: str = MUNIN_MODEL, max_new_tokens: int = MAX_NEW_TOKENS):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        print(f"loading {model_name} on GPU ...", flush=True)
        self.tokenizer, self.model = self._load(model_name)

    @staticmethod
    def _load(model_name: str):
        import torch  # imported lazily: toy mode must not require torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU available - run munin on a GPU node")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.bfloat16, trust_remote_code=True)
        except (ValueError, RuntimeError, torch.OutOfMemoryError):
            print("bfloat16 failed, falling back to float16", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float16, trust_remote_code=True)
        model.to("cuda")
        return tokenizer, model

    def query(self, messages: list[dict]) -> dict:
        import torch
        torch.manual_seed(0)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        output = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        content = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                        skip_special_tokens=True)
        return {"choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]),
                          "completion_tokens": int(output.shape[1] - inputs["input_ids"].shape[1])}}


def query_deepseek(messages: list[dict], model: str, api_key: str, timeout: int) -> dict:
    """POST the chat request to the DeepSeek API; retries on network errors and 429s.

    Thread-safe: called concurrently from worker threads (requests.Session
    is safe for this simple usage, and no shared state is mutated here).
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "stream": False,
    }
    last_error: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            response = _DEEPSEEK_SESSION.post(DEEPSEEK_URL, headers=headers,
                                             json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            time.sleep(float(retry_after) if retry_after else 2 ** attempt)
            continue
        if response.status_code in (401, 402, 403):
            raise RuntimeError(
                f"DeepSeek authentication failed (HTTP {response.status_code}); "
                "check DEEPSEEK_API_KEY")
        if response.status_code != 200:
            last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
            time.sleep(2 ** attempt)
            continue
        return response.json()
    raise RuntimeError(f"DeepSeek request failed after {RETRIES} attempts: {last_error}")


def _split_system(messages: list[dict]) -> tuple[str, list[dict]]:
    """Anthropic takes the system prompt top-level, not as a message."""
    system = "\n\n".join(
        message["content"] for message in messages
        if message.get("role") == "system"
        and isinstance(message.get("content"), str))
    chat = [message for message in messages if message.get("role") != "system"]
    return system, chat


def query_anthropic(messages: list[dict], model: str, client,
                    max_tokens: int = ANTHROPIC_MAX_TOKENS) -> dict:
    """Call the Anthropic Messages API, in the shape the rest of the code expects.

    The text blocks are folded into `choices[0].message.content`, and the whole
    API response is kept under `raw` for the record. Claude Fable 5.2 always
    thinks, so no `thinking`, `temperature` or other sampling parameters are
    sent. For models that support it, server-side refusal fallback is requested
    by default; the SDK retries connection errors, 429s and 5xx (`max_retries`).

    Thread-safe: the shared `anthropic.Anthropic` client is safe for concurrent
    requests, and no state is mutated here.
    """
    import anthropic

    system, chat = _split_system(messages)
    request = {"model": model, "max_tokens": max_tokens, "messages": chat}
    if system:
        request["system"] = system
    try:
        if model.startswith(ANTHROPIC_FALLBACK_MODELS):
            response = client.beta.messages.create(
                betas=[ANTHROPIC_FALLBACK_BETA], fallbacks="default", **request)
        else:
            response = client.messages.create(**request)
    except anthropic.AuthenticationError as exc:
        raise RuntimeError(
            "Anthropic authentication failed; set ANTHROPIC_API_KEY (or run "
            "`ant auth login`)") from exc
    except anthropic.PermissionDeniedError as exc:
        raise RuntimeError(
            f"Anthropic denied access to {model}: {exc.message}") from exc
    except anthropic.NotFoundError as exc:
        raise RuntimeError(
            f"Anthropic model {model!r} not found: {exc.message}") from exc
    except anthropic.BadRequestError as exc:
        raise RuntimeError(f"Anthropic rejected the request: {exc.message}") from exc
    except anthropic.APIStatusError as exc:
        raise RuntimeError(
            f"Anthropic request failed (HTTP {exc.status_code}): {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Anthropic connection failed: {exc}") from exc

    text = "".join(block.text for block in response.content
                   if getattr(block, "type", "") == "text")
    usage = response.usage
    result = {
        "choices": [{"message": {"content": text}}],
        "usage": {
            "prompt_tokens": getattr(usage, "input_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "output_tokens", 0) or 0,
            "cache_creation_input_tokens":
                getattr(usage, "cache_creation_input_tokens", 0) or 0,
            "cache_read_input_tokens":
                getattr(usage, "cache_read_input_tokens", 0) or 0,
        },
        "model": getattr(response, "model", model),
        "stop_reason": getattr(response, "stop_reason", None),
        "raw": response.to_dict(),
    }
    details = getattr(response, "stop_details", None)
    if details is not None:
        result["stop_details"] = (
            details.to_dict() if hasattr(details, "to_dict") else details)
    return result


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)


def _json_objects(text: str) -> list[str]:
    """Each outermost balanced `{...}` object in `text`, in order. Handles
    duplicated JSON objects and prose around or between them."""
    objects, depth, start = [], 0, -1
    in_string = escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                objects.append(text[start:index + 1])
    return objects


def parse_answer(content: str) -> dict:
    """Extract BEST/WORST from the model's answer, robust to prose and fences.

    Munin is a reasoning model and can leak `<think>` traces (which may
    contain braces), repeat the JSON object, or add prose around it. The
    parser strips thinking traces, then tries the whole text, then each
    balanced JSON object separately, then a regex scan of the raw text.
    """
    text = content.strip()
    text = _THINK_BLOCK.sub(" ", text)
    text = _THINK_TAG.sub(" ", text)
    text = re.sub(r"```(?:json)?\s*\n?(.*?)\n?\s*```", r"\1", text,
                  flags=re.DOTALL)

    parsed_objects: list[dict] = []
    for candidate in (text, *_json_objects(text)):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and parsed not in parsed_objects:
                parsed_objects.append(parsed)
        except json.JSONDecodeError:
            continue

    data: dict = {}
    for parsed in parsed_objects:
        if any(key.lower() in ("best", "worst") for key in parsed):
            data = parsed
            break
    if not data and parsed_objects:
        data = parsed_objects[0]

    picks = {key.lower(): str(value).strip().upper()
             for key, value in data.items()
             if key.lower() in ("best", "worst") and str(value).strip().upper() in CHOICES}
    for match in _LABEL_PAIR.finditer(text):
        picks.setdefault(match.group(1).lower(), match.group(2).upper())

    best, worst = picks.get("best", ""), picks.get("worst", "")
    status = "ok" if best in CHOICES and worst in CHOICES and best != worst else "unparseable"
    reasons = {key.lower(): value for key, value in data.items()
               if isinstance(value, str) and key.lower().endswith("_reason")}
    return {"status": status, "best": best, "worst": worst,
            "best_reason": reasons.get("best_reason", ""),
            "worst_reason": reasons.get("worst_reason", "")}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_raw_answer(raw_dir: Path, tuple_id: str, model: str,
                     messages: list[dict], response: dict) -> Path:
    """Save the prompt sent and the complete response for one tuple."""
    path = raw_dir / f"{tuple_id}.json"
    path.write_text(json.dumps({
        "tuple_id": tuple_id,
        "model": model,
        "timestamp": _utc_now(),
        "messages": messages,
        "response": response,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_parsed_answer(parsed_dir: Path, tup: dict, model: str,
                        response: dict) -> tuple[Path, dict]:
    """Extract the annotation from the response and save it.

    Returns the written path and the parsed answer, so callers can report
    the BEST/WORST picks without parsing twice.
    """
    message = response["choices"][0].get("message", {})
    content = message.get("content") or ""
    if isinstance(content, list):
        content = " ".join(str(part) for part in content)
    answer = parse_answer(content)

    labels = {label: member for label, member in zip(LABELS, tup["members"])}
    gold_best, gold_worst = _gold_picks(tup["members"])
    parsed = {
        "tuple_id": tup["tuple_id"],
        "model": model,
        "timestamp": _utc_now(),
        "status": answer["status"],
        "best": answer["best"],
        "worst": answer["worst"],
        "best_pair_id": labels.get(answer["best"], {}).get("pair_id", ""),
        "worst_pair_id": labels.get(answer["worst"], {}).get("pair_id", ""),
        "best_reference": labels.get(answer["best"], {}).get("reference", ""),
        "worst_reference": labels.get(answer["worst"], {}).get("reference", ""),
        "best_reason": answer["best_reason"],
        "worst_reason": answer["worst_reason"],
        "gold_best": gold_best,
        "gold_worst": gold_worst,
        "candidates": {
            label: {"pair_id": member["pair_id"],
                    "relation": member.get("relation", ""),
                    "reference": member["reference"],
                    "bible_url": member.get("bible_url", ""),
                    "blixen_text": member["blixen_text"],
                    "blixen_context": member.get("blixen_context", ""),
                    "bible_text": member["bible_text"]}
            for label, member in labels.items()},
        "usage": response.get("usage", {}),
    }
    path = parsed_dir / f"{tup['tuple_id']}.json"
    path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    return path, answer


def write_aggregate(parsed_dir: Path, out_dir: Path) -> Path:
    """Rebuild the combined CSV from every parsed file."""
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(parsed_dir.glob("*.json"))]
    fieldnames = ["tuple_id", "status", "best", "worst", "best_pair_id",
                  "worst_pair_id", "best_reference", "worst_reference",
                  "best_reason", "worst_reason", "gold_best", "gold_worst",
                  "model", "timestamp"]
    path = out_dir / "bws_tuples_annotator.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_annotated_csv(tuples: list[dict], parsed_dir: Path, out_path: Path) -> Path:
    """Rewrite the input CSV with the LLM picks filled into the BEST/WORST columns."""
    parsed = {}
    for path in sorted(parsed_dir.glob("*.json")):
        answer = json.loads(path.read_text(encoding="utf-8"))
        parsed[answer["tuple_id"]] = answer

    fieldnames = list(tuples[0]["members"][0].keys())
    rows = []
    for tup in tuples:
        answer = parsed.get(tup["tuple_id"], {})
        for member in tup["members"]:
            row = dict(member)
            if answer.get("status") == "ok":
                row["BEST"] = "x" if member["position"] == answer["best"] else ""
                row["WORST"] = "x" if member["position"] == answer["worst"] else ""
            rows.append(row)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def model_folder(model: str, human_name: str | None = None) -> str:
    """The per-model output folder; an alignment run gets an annotator suffix.

    Standard runs keep `<model-slug>/`; an alignment run writes to
    `<model-slug>-<annotator>/`, so the two prompt variants never share a
    folder inside the same round.
    """
    slug = model_slug(model)
    return f"{slug}-{human_name.lower()}" if human_name else slug


def run_toy(tuples: list[dict], out_dir: Path, backends: Sequence[str], count: int,
            human_name: str | None = None) -> None:
    """Save and print the first `count` prompts without loading any model."""
    try:                       # Danish text on a cp1252/gbk console would crash
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    prompt_dir = out_dir / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for tup in tuples[:count]:
        messages = build_messages(tup, human_name)
        path = prompt_dir / f"{tup['tuple_id']}.json"
        path.write_text(json.dumps({
            "tuple_id": tup["tuple_id"],
            "backends": list(backends),
            "human_name": human_name,
            "messages": messages,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n{'-' * 78}\n{tup['tuple_id']} -> {path}\n{'-' * 78}")
        for message in messages:
            print(f"[{message['role']}]\n{message['content']}\n")
    print(f"saved {len(tuples[:count])} prompts to {prompt_dir} "
          "- no models loaded, no API calls were made")


def reparse_raws(tuples: list[dict], model: str, out_dir: Path,
                 human_name: str | None = None) -> None:
    """Re-derive the parsed answers from the saved raw responses, without
    querying any model. Useful after improving parse_answer: unparseable
    answers that were saved can be recovered for free."""
    work_dir = out_dir / model_folder(model, human_name)
    raw_dir = work_dir / "raw"
    parsed_dir = work_dir / "parsed"
    if not raw_dir.exists():
        print(f"[reparse] no raw answers for {model} under {work_dir}")
        return
    parsed_dir.mkdir(parents=True, exist_ok=True)

    by_id = {tup["tuple_id"]: tup for tup in tuples}
    rederived = skipped = 0
    for path in sorted(raw_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        tup = by_id.get(raw.get("tuple_id"))
        if tup is None:
            skipped += 1
            continue
        write_parsed_answer(parsed_dir, tup, model, raw["response"])
        rederived += 1

    n_ok = sum(json.loads(path.read_text(encoding="utf-8")).get("status") == "ok"
               for path in parsed_dir.glob("*.json"))
    print(f"[reparse] {model}: re-derived {rederived} parsed answers "
          f"({skipped} raw files not in the input CSV); {n_ok} of them now ok")
    write_aggregate(parsed_dir, work_dir)
    write_annotated_csv(tuples, parsed_dir, work_dir / "bws_tuples_annotated.csv")


def run_llm_bws(input_path: Path | None = None,
                out_dir: Path | None = None,
                backends: Sequence[str] = BACKENDS,
                munin_model: str = MUNIN_MODEL,
                deepseek_model: str = DEEPSEEK_MODEL,
                anthropic_model: str = ANTHROPIC_MODEL,
                anthropic_base_url: str = ANTHROPIC_BASE_URL,
                limit: int = 0, toy: int | None = None,
                overwrite: bool = False, timeout: int = 300,
                max_new_tokens: int = MAX_NEW_TOKENS,
                anthropic_max_tokens: int = ANTHROPIC_MAX_TOKENS,
                reparse: bool = False,
                workers: int = DEFAULT_WORKERS,
                human_name: str | None = None) -> None:
    """Annotate the BWS tuples with an LLM.

    Reads `input_path` (default ANNOTATIONS/bws_tuples.csv, four rows per
    tuple) and asks each backend, once per tuple, which candidate pair has the
    most convincing intertextual relationship (BEST) and which the least
    convincing one (WORST). `backends` is a subset of {"munin", "deepseek",
    "anthropic"}: munin is loaded locally on the GPU, deepseek goes through the
    DeepSeek API (DEEPSEEK_API_KEY), and anthropic goes through the Anthropic
    Messages API (ANTHROPIC_API_KEY, or a credential resolved by the SDK such
    as `ant auth login`).

    The deepseek and anthropic backends send up to `workers` requests
    concurrently; the local munin backend always runs sequentially.

    With `human_name` set ("Alexander", "Jens", or "neutral"), the fixed
    few-shot example is kept and profile-specific pairs (see CANDIDATES) are
    added after it: Alexander/Jens use pairs the other annotator disagreed
    with, while neutral uses pairs both agreed on as a control. The prompt
    variant is saved with every raw answer.

    `out_dir` is the round folder. Every answer is saved immediately under
    `out_dir/<model>/raw/` and `out_dir/<model>/parsed/`, and round.json
    records the input file (path + SHA-256) and the models used; a round
    folder refuses a different input file. An alignment run uses
    `out_dir/<model>-<annotator>/` (lowercase annotator), so standard and
    aligned runs in the same round never share a model folder. Tuples that
    already have a saved response are skipped on rerun unless `overwrite` is
    set, so a crashed run can simply be restarted. A combined CSV plus the
    input CSV with the picks filled into the BEST/WORST columns are rebuilt
    from the parsed files at the end. With `toy=N` the first N prompts are
    instead written to `out_dir/prompts/` and printed, without loading any
    model or calling any API. With `reparse=True` the saved raw answers are
    re-parsed with the current parser and the CSVs rebuilt, again without
    querying any model.
    """
    if input_path is None:
        input_path = ANNOTATIONS / "bws_tuples.csv"
    if out_dir is None:
        raise ValueError("out_dir must be the round folder, e.g. "
                         "LLM_ANNOTATIONS / 'em_round'")
    tuples = load_pool(input_path)
    record_input(out_dir, input_path, tuples)

    unknown = set(backends) - set(BACKENDS)
    if unknown:
        raise ValueError(f"unknown backends {unknown}; choose from {BACKENDS}")
    if human_name is not None and human_name not in CANDIDATES:
        raise ValueError(f"unknown human_name {human_name!r}; choose from "
                         f"{', '.join(CANDIDATES)}")
    models = {"munin": munin_model, "deepseek": deepseek_model,
              "anthropic": anthropic_model}

    if toy:
        run_toy(tuples, out_dir, backends, toy, human_name)
        return

    if reparse:
        print(f"re-parsing saved raw answers for {', '.join(backends)}")
        for backend in backends:
            model = models[backend]
            record_model(out_dir, backend, model,
                         name=model_folder(model, human_name),
                         human_name=human_name)
            reparse_raws(tuples, model, out_dir, human_name)
        return

    print(f"{len(tuples)} tuples to annotate with {', '.join(backends)}")
    for backend in backends:
        model = models[backend]
        if backend == "deepseek" and not os.environ.get("DEEPSEEK_API_KEY"):
            sys.exit("DEEPSEEK_API_KEY is not set - export it before running, "
                     "e.g. $env:DEEPSEEK_API_KEY = \"sk-...\"")
        record_model(out_dir, backend, model,
                     name=model_folder(model, human_name),
                     human_name=human_name)
        _run_backend(tuples, backend, model, out_dir, limit, overwrite,
                     timeout, max_new_tokens, anthropic_max_tokens,
                     anthropic_base_url, workers, human_name=human_name)


def _run_backend(tuples: list[dict], backend: str, model: str, out_dir: Path,
                 limit: int, overwrite: bool, timeout: int,
                 max_new_tokens: int,
                 anthropic_max_tokens: int = ANTHROPIC_MAX_TOKENS,
                 anthropic_base_url: str = ANTHROPIC_BASE_URL,
                 workers: int = 1,
                 human_name: str | None = None) -> None:
    work_dir = out_dir / model_folder(model, human_name)  # HF name or local path
    raw_dir = work_dir / "raw"
    parsed_dir = work_dir / "parsed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parsed_dir.mkdir(parents=True, exist_ok=True)

    pending = [tup for tup in tuples
               if overwrite or not (raw_dir / f"{tup['tuple_id']}.json").exists()]
    saved = len(tuples) - len(pending)
    if limit:
        deferred = max(0, len(pending) - limit)
        pending = pending[:limit]
    else:
        deferred = 0
    alignment = f", human alignment {human_name}" if human_name else ""
    print(f"[{backend}] {len(pending)} of {len(tuples)} tuples to annotate "
          f"(model {model}{alignment}, out {work_dir})", flush=True)
    if not pending:
        aggregate = write_aggregate(parsed_dir, work_dir)
        annotated = write_annotated_csv(tuples, parsed_dir,
                                        work_dir / "bws_tuples_annotated.csv")
        print(f"[{backend}] nothing to annotate; wrote {aggregate}")
        print(f"[{backend}] wrote {annotated}")
        return

    client = None
    if backend == "deepseek":
        api_key = os.environ["DEEPSEEK_API_KEY"]
        def query(messages: list[dict]) -> dict:
            return query_deepseek(messages, model, api_key, timeout)
    elif backend == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"),
                                     base_url=anthropic_base_url,
                                     max_retries=RETRIES, timeout=timeout)
        try:                            # fail once, clearly, not on every tuple
            client.models.retrieve(model)
        except anthropic.AuthenticationError:
            client.close()
            hint = ""
            if (os.environ.get("ANTHROPIC_AUTH_TOKEN")
                    and not os.environ.get("ANTHROPIC_API_KEY")):
                hint = (" ANTHROPIC_AUTH_TOKEN is set; if it belongs to another "
                        "gateway, unset it or set ANTHROPIC_API_KEY.")
            sys.exit("Anthropic authentication failed - set ANTHROPIC_API_KEY "
                     "or run `ant auth login` before --backend anthropic" + hint)
        except anthropic.PermissionDeniedError as exc:
            client.close()
            sys.exit(f"Anthropic denied access to {model}: {exc.message}")
        except anthropic.NotFoundError as exc:
            client.close()
            sys.exit(f"Anthropic model {model!r} is not available: {exc.message}")
        except anthropic.APIStatusError as exc:
            client.close()
            sys.exit(f"Anthropic preflight failed (HTTP {exc.status_code}): "
                     f"{exc.message}")
        except anthropic.APIConnectionError as exc:
            client.close()
            sys.exit(f"Anthropic connection failed during preflight: {exc}")

        def query(messages: list[dict]) -> dict:
            return query_anthropic(messages, model, client, anthropic_max_tokens)
    else:
        munin = MuninBackend(model, max_new_tokens)
        def query(messages: list[dict]) -> dict:
            return munin.query(messages)

    # the local munin model stays sequential; the API backends are parallel
    workers = max(1, workers) if backend in ("deepseek", "anthropic") else 1
    print(f"[{backend}] using {workers} worker(s)", flush=True)

    def annotate(tup: dict) -> tuple[list[dict], dict]:
        messages = build_messages(tup, human_name)
        return messages, query(messages)

    done = failed = 0
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(annotate, tup): tup for tup in pending}
        for number, future in enumerate(as_completed(futures), start=1):
            tup = futures[future]
            try:
                messages, response = future.result()
                # files are written here in the main thread, never in workers
                write_raw_answer(raw_dir, tup["tuple_id"], model, messages, response)
                _, answer = write_parsed_answer(parsed_dir, tup, model, response)

                done += 1
                print(f"[{backend} {number}/{len(pending)}] {tup['tuple_id']}: "
                      f"best={answer['best']} worst={answer['worst']} ({answer['status']})",
                      flush=True)
            except (requests.RequestException, RuntimeError, KeyError, IndexError,
                    json.JSONDecodeError, OSError) as exc:
                failed += 1
                print(f"[{backend} {number}/{len(pending)}] {tup['tuple_id']}: ERROR {exc}",
                      file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted - cancelling queued requests; saved answers are kept, "
              "rerun to resume", file=sys.stderr)
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    finally:
        if client is not None:
            client.close()

    aggregate = write_aggregate(parsed_dir, work_dir)
    annotated = write_annotated_csv(tuples, parsed_dir,
                                    work_dir / "bws_tuples_annotated.csv")
    summary = f"{saved} skipped (already saved)"
    if deferred:
        summary += f", {deferred} left for a later run (--limit)"
    print(f"\n[{backend}] done: {done} annotated, {failed} failed, {summary}")
    print(f"[{backend}] wrote {aggregate}\n[{backend}] wrote {annotated}")