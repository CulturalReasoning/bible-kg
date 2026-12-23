#!/usr/bin/env python
"""Merge the two BWS annotation rounds with the benchmark into one scored dataset

    python -m scripts.build_bws_dataset
    python -m scripts.build_bws_dataset --out PATH

Each output row is one pair with a score. A row holds exactly one Blixen
passage and one Bible verse: a candidate range, a multi-candidate pair and a
benchmark verse span are expanded into one row per verse, with that verse's
text taken from the corpus. A split row's pair id gains a
``__<book><chapter>.<verse>`` suffix so ids stay unique and the fine-tuning
script can still parse the candidate verse.

The score rules are:

* a pair annotated in a BWS round keeps its score (B - W) / n, where B and W
  are the number of BEST and WORST marks and n is the number of tuples the
  pair appeared in (tools.agreement.bw_scores);
* a benchmark pair scores 1;
* a BWS pair that is the same pair as a benchmark row -- same Blixen quote at
  the same location, with the candidate verse inside the benchmark row's verse
  span -- also scores 1. The benchmark row is then not added a second time, so
  the dataset has no duplicate pair under two ids. A benchmark row that spans
  several verses is represented by the BWS pairs for those verses.

After scores are assembled, Blixen passages are compared by a case- and
punctuation-insensitive identity and then by a fixed conservative fuzzy rule.
Every row in a matched group receives the longest original passage variant,
so downstream folds do not contain short and long forms of the same passage.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.agreement import bw_scores, bws_full_counts, read_annotations
from tools.corpus import Corpus
from tools.paths import ROOT

BENCHMARK_PATH = ROOT / "data" / "human_bws" / "benchmark.json"
ROUNDS = {
    "em_round": ROOT / "data" / "human_bws" / "em_round.csv",
    "agent_round": ROOT / "data" / "human_bws" / "agent_round.csv",
}
DEFAULT_OUT = (ROOT / "data" / "datasets" / "benchmark + agent + em"
               / "bws_dataset.csv")

# Fixed, conservative rules for consolidating near-identical Blixen passages.
# There is intentionally no CLI threshold: the built dataset is canonical.
FUZZY_MIN_CHARS = 20
FUZZY_MIN_LENGTH_RATIO = 0.8
FUZZY_THRESHOLD = 0.90

FIELDS = ("pair_id", "source", "bws_round", "relation", "reference",
          "blixen_text", "bible_text", "score", "score_source", "bws_score",
          "best", "worst", "n", "matched_benchmark_id")

#: short names for the BWS round a pair came from
BWS_ROUND = {"em_round": "em", "agent_round": "agent"}

#: "Matthæusevangeliet 27:63-64" -> book name, chapter, first and last verse
REFERENCE = re.compile(r"^(?P<name>.+?)\s+(?P<chapter>\d+):(?P<verse>\d+)"
                       r"(?:-(?P<end>\d+))?$")
#: a pair's candidate verse: book code, chapter.verse, optional verse range
CANDIDATE = re.compile(r"^(?P<book>[a-z0-9]+?)(?P<chapter>\d+)\.(?P<verse>\d+)"
                       r"(?:-(?P<end>\d+))?$")
#: a split annotation id may end with the reference it cites: <base>__<book><ch>.<v>
ANCHOR_REF = re.compile(r"^(?P<base>.+?)__(?P<ref>[a-z0-9]+?\d+\.\d+(?:-\d+)?)$")


def candidate_verses(pair_id: str) -> list[tuple[str, int, int]]:
    """The single Bible verses named by a BWS pair id's candidate part.

    A candidate may be one verse, a range (``matt27.63-64``) or several
    candidates joined with ``+``; each verse is returned separately.
    """
    candidate = pair_id.rsplit("__", 1)[-1]
    verses: list[tuple[str, int, int]] = []
    for part in candidate.split("+"):
        match = CANDIDATE.match(part)
        if match is None:
            raise ValueError(f"cannot parse candidate verse {part!r} "
                             f"in {pair_id}")
        first = int(match["verse"])
        last = int(match["end"] or first)
        verses.extend((match["book"], int(match["chapter"]), verse)
                      for verse in range(first, last + 1))
    return verses


def benchmark_verses(bench: dict) -> list[tuple[str, int, int]]:
    """The single Bible verses in a benchmark row's parsed reference span."""
    return [(bench["book"], bench["chapter"], verse)
            for verse in range(bench["verse"], bench["end"] + 1)]


def single_verse_rows(row: dict, verses: list[tuple[str, int, int]],
                      corpus: Corpus,
                      matched_benchmark_id: str = "") -> list[dict]:
    """One row per verse, using that verse's text from the corpus.

    A pair that already names a single verse keeps its pair id. A pair that
    names several verses is split, and every split row's pair id gains a
    ``__<book><chapter>.<verse>`` suffix.
    """
    expanded = []
    for book, chapter, verse in verses:
        index = corpus.index_of(book, chapter, verse)
        if index is None:
            raise ValueError(f"verse {book} {chapter}:{verse} not in the corpus "
                             f"for {row['pair_id']}")
        item = dict(row)
        if len(verses) > 1:
            item["pair_id"] = f"{row['pair_id']}__{book}{chapter}.{verse}"
        item["reference"] = corpus.reference(index)
        item["bible_text"] = corpus.verses[index].text
        if matched_benchmark_id:
            item["matched_benchmark_id"] = matched_benchmark_id
        expanded.append(item)
    return expanded


def normalize(text: str) -> str:
    """Whitespace/case-insensitive form used to compare the two sources' quotes."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def passage_identity(text: str) -> str:
    """Canonical Blixen identity ignoring case and punctuation differences."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = "".join(
        " " if unicodedata.category(character).startswith(("P", "S"))
        else character
        for character in text
    )
    return re.sub(r"\s+", " ", text).strip()


def _fuzzy_similarity(left: str, right: str) -> float | None:
    shorter_length = min(len(left), len(right))
    longer_length = max(len(left), len(right))
    if shorter_length < FUZZY_MIN_CHARS:
        return None
    if shorter_length / longer_length < FUZZY_MIN_LENGTH_RATIO:
        return None
    similarity = difflib.SequenceMatcher(
        None, left, right, autojunk=False).ratio()
    return similarity if similarity >= FUZZY_THRESHOLD else None


def fuzzy_passage_groups(identities: list[str]) -> dict[str, str]:
    """Complete-link grouping so weak matches cannot form transitive chains."""
    unique = sorted(set(identities), key=lambda text: (-len(text), text))
    clusters: list[list[str]] = []
    assignment: dict[str, str] = {}
    for identity in unique:
        best_cluster = None
        best_score = -1.0
        for cluster_index, cluster in enumerate(clusters):
            scores = [_fuzzy_similarity(identity, member)
                      for member in cluster]
            if all(score is not None for score in scores):
                minimum_score = min(float(score) for score in scores)
                if minimum_score > best_score:
                    best_score = minimum_score
                    best_cluster = cluster_index
        if best_cluster is None:
            clusters.append([identity])
            best_cluster = len(clusters) - 1
        else:
            clusters[best_cluster].append(identity)
        representative = min(clusters[best_cluster])
        for member in clusters[best_cluster]:
            assignment[member] = representative
    return assignment


def consolidate_blixen_passages(rows: list[dict]) -> tuple[list[dict], dict]:
    """Replace every fuzzy-matched shortest passage with its longest variant."""
    raw_by_identity: dict[str, set[str]] = defaultdict(set)
    identity_by_row = []
    for row in rows:
        identity = passage_identity(row.get("blixen_text", ""))
        identity_by_row.append(identity)
        if identity:
            raw_by_identity[identity].add(row.get("blixen_text", ""))

    group_map = fuzzy_passage_groups(list(raw_by_identity))
    identities_by_group: dict[str, set[str]] = defaultdict(set)
    for identity, group in group_map.items():
        identities_by_group[group].add(identity)

    representative_by_group = {}
    for group, identities in identities_by_group.items():
        variants = {
            text for identity in identities for text in raw_by_identity[identity]
        }
        representative_by_group[group] = max(
            variants, key=lambda text: (len(text), text))

    consolidated = []
    replaced_rows = 0
    for row, identity in zip(rows, identity_by_row):
        item = dict(row)
        if identity:
            group = group_map[identity]
            replacement = representative_by_group[group]
            if replacement != item.get("blixen_text", ""):
                replaced_rows += 1
            item["blixen_text"] = replacement
        consolidated.append(item)

    canonical_count = len(raw_by_identity)
    group_count = len(identities_by_group)
    changed_groups = sum(
        len({text for identity in identities
             for text in raw_by_identity[identity]}) > 1
        for identities in identities_by_group.values()
    )
    summary = {
        "blixen_canonical_passages": canonical_count,
        "blixen_final_passages": group_count,
        "blixen_passages_consolidated": canonical_count - group_count,
        "blixen_variant_groups": changed_groups,
        "blixen_rows_replaced": replaced_rows,
    }
    return consolidated, summary


def load_benchmark() -> list[dict]:
    """The benchmark rows with their reference parsed and location base id."""
    rows = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    parsed = []
    for row in rows:
        match = REFERENCE.match(row["bible"])
        if match is None:
            raise ValueError(f"cannot parse reference {row['bible']!r} "
                             f"in benchmark row {row['id']}")
        anchor = ANCHOR_REF.match(row["id"])
        parsed.append({
            "id": row["id"],
            "base": anchor["base"] if anchor else row["id"],
            "book": row["book_name"],
            "chapter": int(match["chapter"]),
            "verse": int(match["verse"]),
            "end": int(match["end"] or match["verse"]),
            "blixen_text": normalize(row["blixen_text"]),
            "row": row,
        })
    return parsed


def load_round(path: Path) -> tuple[dict, dict[str, dict]]:
    """(scores by pair, one representative row per pair) for one BWS sheet."""
    marks, pairs = read_annotations(path)
    scores = bw_scores(bws_full_counts(marks, pairs))

    with path.open(newline="", encoding="utf-8-sig") as fh:
        raw = list(csv.reader(fh))
    header_idx = next(
        (index for index, row in enumerate(raw)
         if row and row[0].strip().lower() == "tuple_id"), None)
    if header_idx is None:
        raise ValueError(f"no tuple_id header row found in {path}")
    header = [cell.strip() for cell in raw[header_idx]]
    first: dict[str, dict] = {}
    for row in raw[header_idx + 1:]:
        if not row or not row[0].strip():
            continue
        record = dict(zip(header, row))
        first.setdefault(record["pair_id"], record)
    return scores, first


def benchmark_matches(pair_id: str, blixen_text: str,
                      by_location: dict) -> list[str]:
    """Benchmark ids that are the same pair as this BWS pair.

    The BWS pair id is ``<anchor>__<candidate verse>``. It matches a benchmark
    row when the anchor's location (the id with any cited-reference suffix
    removed), the book, chapter and verse range agree and the quoted Blixen
    text is identical. Multi-verse candidates (joined with ``+``) are a
    different pair and never match.
    """
    anchor, separator, candidate = pair_id.rpartition("__")
    if not separator:
        return []
    match = CANDIDATE.match(candidate)
    if match is None:
        return []
    anchor_ref = ANCHOR_REF.match(anchor)
    base = anchor_ref["base"] if anchor_ref else anchor
    first = int(match["verse"])
    last = int(match["end"] or first)
    quote = normalize(blixen_text)
    return [
        bench["id"]
        for bench in by_location.get(
            (base, match["book"], int(match["chapter"])), ())
        if bench["blixen_text"] == quote
        and bench["verse"] <= first and last <= bench["end"]
    ]


def build_rows(corpus: Corpus | None = None) -> tuple[list[dict], dict]:
    corpus = corpus or Corpus.load()
    benchmark = load_benchmark()
    by_location = defaultdict(list)
    for bench in benchmark:
        by_location[(bench["base"], bench["book"],
                     bench["chapter"])].append(bench)

    rows: list[dict] = []
    matched_benchmark: set[str] = set()
    source_pairs = {source: 0 for source in ROUNDS}
    overrides = 0
    for source, path in ROUNDS.items():
        scores, first = load_round(path)
        for pair_id in sorted(scores):
            source_pairs[source] += 1
            record = first[pair_id]
            score = scores[pair_id]
            matches = benchmark_matches(pair_id, record["blixen_text"],
                                        by_location)
            if matches:
                matched_benchmark.update(matches)
                overrides += 1
            row = {
                "pair_id": pair_id,
                "source": "benchmark" if matches else source,
                "bws_round": BWS_ROUND[source],
                "relation": record.get("relation", ""),
                "reference": record.get("reference", ""),
                "blixen_text": record.get("blixen_text", ""),
                "bible_text": record.get("bible_text", ""),
                "score": 1.0 if matches else round(score["score"], 6),
                "score_source": "benchmark" if matches else "bws",
                "bws_score": round(score["score"], 6),
                "best": score["best"],
                "worst": score["worst"],
                "n": score["n"],
                "matched_benchmark_id": ";".join(sorted(matches)),
            }
            rows.extend(single_verse_rows(
                row, candidate_verses(pair_id), corpus,
                ";".join(sorted(matches))))

    for bench in benchmark:
        if bench["id"] in matched_benchmark:
            continue
        row = bench["row"]
        base = {
            "pair_id": bench["id"],
            "source": "benchmark",
            "bws_round": "",
            "relation": row.get("relation_type", ""),
            "reference": row.get("bible", ""),
            "blixen_text": row.get("blixen_text", ""),
            "bible_text": row.get("bible_text", ""),
            "score": 1.0,
            "score_source": "benchmark",
            "bws_score": "",
            "best": "",
            "worst": "",
            "n": "",
            "matched_benchmark_id": bench["id"],
        }
        rows.extend(single_verse_rows(base, benchmark_verses(bench), corpus,
                                      bench["id"]))

    rows, blixen_summary = consolidate_blixen_passages(rows)
    order = {"benchmark": 0, "em_round": 1, "agent_round": 2}
    rows.sort(key=lambda row: (order[row["source"]], row["pair_id"]))
    summary = {
        "benchmark_rows": len(benchmark),
        "benchmark_matched": len(matched_benchmark),
        "bws_pairs": source_pairs,
        "bws_benchmark_overrides": overrides,
        "rows": len(rows),
    }
    summary.update(blixen_summary)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output CSV (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    rows, summary = build_rows()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"benchmark rows: {summary['benchmark_rows']}, "
          f"already represented by BWS pairs: {summary['benchmark_matched']}")
    for source, count in summary["bws_pairs"].items():
        print(f"{source} pairs: {count}")
    print(f"BWS pairs rescored to 1 from the benchmark: "
          f"{summary['bws_benchmark_overrides']}")
    print(f"Blixen passages: {summary['blixen_canonical_passages']} canonical "
          f"-> {summary['blixen_final_passages']} final after fuzzy consolidation")
    print(f"Blixen variant groups consolidated: "
          f"{summary['blixen_variant_groups']}; rows replaced: "
          f"{summary['blixen_rows_replaced']}")
    print(f"wrote {summary['rows']} rows to {args.out}")


if __name__ == "__main__":
    main()
