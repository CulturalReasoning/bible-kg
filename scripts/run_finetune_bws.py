#!/usr/bin/env python
"""Fine-tune sentence encoders on bws_dataset with SenSim-style CoSENT.

    python -m scripts.run_finetune_bws
    python -m scripts.run_finetune_bws --models Qwen/Qwen3-Embedding-0.6B
    python -m scripts.run_finetune_bws --folds 5 --seeds 3 --epochs 4
    python -m scripts.run_finetune_bws --threshold 0
    python -m scripts.run_finetune_bws --unsupervised-pretrain
    python -m scripts.run_finetune_bws --supervised-contrastive
    python -m scripts.run_finetune_bws --unsupervised-pretrain \
        --supervised-contrastive --no-cosent

Each dataset row is a prepared (Blixen passage, Bible verse, score) pair. The
data loading, deduplication, grouped-fold and retrieval-evaluation workflow is
unchanged. Training follows SenSim's SBERT setup: the prepared rows form a
Hugging Face Dataset with ``text1``, ``text2`` and continuous ``label`` fields,
and ``SentenceTransformerTrainer`` optimises ``CoSENTLoss`` directly. There is
no custom hybrid loss or binary-label conversion.

For multilingual-E5 checkpoints, prepared Blixen text is prefixed with
``query:`` and Bible text with ``passage:`` during both CT pretraining and
supervised training, matching retrieval evaluation. DFM checkpoints remain
unprefixed.

``--unsupervised-pretrain`` optionally runs SenSim's contrastive-tension stage
first. ``--ct-corpus bible`` uses unique prepared Bible verses only.
``--ct-corpus bible+blixen`` adds all prepared sentences extracted from
``Blixen_pages.json``; it does not add only the supervised BWS query rows.
No labels are used during CT. ``ContrastiveTensionLossInBatchNegatives`` learns
from one encoder copy versus the original using in-batch negatives. The
resulting checkpoints are saved independently under ``--out-dir`` for every
configured seed. Each supervised fold run starts from the pretrained
checkpoint with the matching seed; the pre-pretraining base model remains the
zero-shot baseline.

``--supervised-contrastive`` optionally runs a label-aware contrastive stage
for each fold and seed after CoSENT. With the default ``--threshold 0``,
positive rows have score >= 0 and negative rows have score < 0. Each positive
anchor receives same-passage hard negatives below that threshold, and
the batch also supplies in-batch negatives. A candidate is never treated as a
negative when its verse is already a known positive for the current Blixen
passage; positive sets are unioned across passages and expanded to corpus
duplicates. Evaluation runs after every enabled phase.

``--no-cosent`` skips the CoSENT stage. Combined with
``--unsupervised-pretrain --supervised-contrastive`` it runs CT directly into
supervised contrastive training and evaluates zero-shot, after CT, and after
contrastive.

Rows are deduplicated at load time when they share the same normalised Blixen
text and the same Bible verse(s); location is not part of the identity. A
benchmark row beats a BWS row, two BWS rows keep the higher score, and the
merged row is positive when its score is >= the configured threshold.

All deduplicated rows are split into five folds with StratifiedGroupKFold,
grouped by a punctuation-insensitive canonical identity of the prepared Blixen
passage. Near-identical passages are consolidated upstream by
``build_bws_dataset.py``, which replaces shorter variants with the longest
original text. Every row for a held-out passage is removed from training,
including low-scoring negative rows. The split function and the training loop
both verify that no Blixen passage occurs in both train and test, and that
every passage occurs in exactly one test fold.

Hit@1, Hit@5, Hit@10, Hit@20, Hit@50, and Hit@100 are evaluated only on
held-out pairs with a BWS score >= the configured threshold. For each such
positive pair, the gold
Bible verse(s) must occur within the cutoff for the prepared Blixen passage
over the full verse corpus. The rank follows ``run_finetune.py`` exactly:
one plus the number of corpus verses whose similarity is strictly greater
than the best gold-verse similarity. Spearman and Pearson correlations are computed
between BWS score and model cosine on all held-out pairs, positive and
negative. The original base model is the zero-shot baseline; three supervised
seeds are averaged per fold.

For manual inspection, the evaluation directory stores the top 100 retrieved
verse IDs and references for every held-out passage, plus the rank of every
correct verse for each positive pair. Separate JSON files are written for the
zero-shot baseline and each fine-tuned seed's out-of-fold results.

``data/fold.csv`` is used only as a lookup for benchmark gold verse spans; its
old fold assignment is not used.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import shutil
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import Corpus
from tools.dense import DenseRetriever, prefixes_for
from tools.gold import BANDS
from tools.paths import ARTIFACTS, ROOT, ensure_dir
from tools.text import prepare_document, prepare_query

from datasets import Dataset
from sentence_transformers import (SentenceTransformer,
                                  SentenceTransformerTrainer,
                                  SentenceTransformerTrainingArguments)
try:                    # sentence-transformers >= 6
    from sentence_transformers.sentence_transformer.losses import (
        CoSENTLoss,
        ContrastiveTensionLossInBatchNegatives,
    )
except ImportError:
    from sentence_transformers.losses import (
        CoSENTLoss,
        ContrastiveTensionLossInBatchNegatives,
    )

DEFAULT_DATA = (ROOT / "data" / "datasets" / "benchmark + agent + em"
                / "bws_dataset.csv")
DEFAULT_MODELS = ("Qwen/Qwen3-Embedding-0.6B",
                  "KennethEnevoldsen/dfm-sentence-encoder-large")
DEFAULT_OUT = ARTIFACTS / "finetune_bws"

#: A BWS pair is an evaluation positive at this score or higher.
BWS_POSITIVE_THRESHOLD = 0.0

#: Fixed retrieval cutoffs, ranking depth, and aggregate metrics.
HIT_CUTOFFS = (1, 5, 10, 20, 50, 100)
INSPECTION_TOP_K = max(HIT_CUTOFFS)
HIT_METRICS = tuple(f"Hit@{cutoff}" for cutoff in HIT_CUTOFFS)
BWS_EVAL_METRICS = (*HIT_METRICS, "Spearman", "Pearson")

#: benchmark folds from the previous paper's cross-validation
REPRO_FOLDS = ROOT / "data" / "fold.csv"

#: Candidate locations for the Blixen page corpus. The first existing path wins.
BLIXEN_PAGE_PATHS = (
    ROOT / "data" / "datasets" / "Blixen_pages.json",
    ROOT / "data" / "Blixen_pages.json",
)

#: Split on sentence punctuation followed by a likely sentence start.
BLIXEN_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?…])\s+(?=(?:[«»\"'“”‘’–—-]|\s)*[A-ZÆØÅ])")

@dataclass
class FinetuneConfig:
    data: Path
    models: list[str]
    out_dir: Path
    folds: int = 5
    seeds: int = 3
    seed: int = 42
    threshold: float = 0.0
    cosent: bool = True
    epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    weight_decay: float = 0.01
    lr_scheduler_type: str = "linear"
    loss_scale: float = 20.0
    unsupervised_pretrain: bool = False
    ct_corpus: str = "bible"
    blixen_pages: Path | None = None
    pretrain_epochs: int = 5
    pretrain_batch_size: int = 16
    pretrain_gradient_accumulation_steps: int = 16
    pretrain_learning_rate: float = 2e-5
    pretrain_max_samples: int | None = None
    force_pretrain: bool = False
    supervised_contrastive: bool = False
    contrastive_epochs: int = 3
    contrastive_batch_size: int = 32
    contrastive_gradient_accumulation_steps: int = 1
    contrastive_learning_rate: float = 1e-5
    contrastive_scale: float = 20.0
    max_seq_length: int = 256
    encode_batch_size: int = 64
    steps_per_epoch: int | None = None
    use_ortho: bool = True
    clean_queries: bool = True
    use_amp: bool = True
    device: str | None = None


def config_dict(config: FinetuneConfig) -> dict:
    return {key: (str(value) if isinstance(value, Path) else value)
            for key, value in config.__dict__.items()}


def model_slug(name: str) -> str:
    return Path(name.rstrip("/\\")).name


def run_tag(config: FinetuneConfig) -> str:
    """Suffix keys corresponding to the optional training components."""
    parts = []
    if config.unsupervised_pretrain:
        corpus_tag = config.ct_corpus.replace("+", "_")
        parts.append(f"_pretrain_{corpus_tag}")
    if config.supervised_contrastive:
        parts.append("_contrastive")
    if not config.cosent:
        parts.append("_no_cosent")
    return "".join(parts)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def passage_identity(text: str) -> str:
    """Canonical Blixen identity insensitive to punctuation and minor edits.

    The grouping key ignores case, Unicode compatibility differences,
    punctuation/symbols (including trailing sentence punctuation), and
    repeated whitespace. Punctuation is replaced by a space so ``word-word``
    and ``word word`` have the same identity.
    """
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = "".join(
        " " if unicodedata.category(character).startswith(("P", "S"))
        else character
        for character in text
    )
    return re.sub(r"\s+", " ", text).strip()


#: a candidate verse in a BWS pair id: book code, chapter.verse, optional range
CANDIDATE = re.compile(r"^(?P<book>[a-z0-9]+?)(?P<chapter>\d+)\.(?P<verse>\d+)"
                       r"(?:-(?P<end>\d+))?$")


def load_rows(path: Path, config: FinetuneConfig) -> list[dict]:
    """Dataset rows with prepared texts, group key and benchmark links."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"pair_id", "source", "bws_round", "relation",
                    "blixen_text", "bible_text", "score", "score_source",
                    "matched_benchmark_id"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns {sorted(missing)} in {path}")
        rows = []
        for row in reader:
            score = float(row["score"])
            if not -1.0 <= score <= 1.0:
                raise ValueError(f"score {score} out of [-1, 1] for "
                                 f"{row['pair_id']}")
            benchmark_ids = set(filter(None, row["matched_benchmark_id"].split(";")))
            # An old-format benchmark row has no matched id; its pair id is
            # the benchmark id. A single-verse benchmark row from the current
            # build carries the benchmark id in matched_benchmark_id, even
            # when its pair id has a verse suffix.
            if row["source"] == "benchmark" and not benchmark_ids:
                benchmark_ids.add(row["pair_id"])
            rows.append({
                "pair_id": row["pair_id"],
                "source": row["source"],
                "bws_round": row["bws_round"],
                "relation": row.get("relation", ""),
                "score": score,
                "score_source": row["score_source"],
                "blixen_text": row["blixen_text"],
                "benchmark_ids": benchmark_ids,
                # query/document preparation as in the retrieval pipeline
                "anchor": prepare_query(row["blixen_text"], config.use_ortho,
                                        config.clean_queries),
                "verse": prepare_document(row["bible_text"], config.use_ortho),
                "group": (normalize_text(row["blixen_text"]),
                          normalize_text(row["bible_text"])),
            })
    if len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError(f"duplicate pair_id in {path}")
    return rows


def candidate_verse_indices(pair_id: str, corpus: Corpus) -> frozenset[int]:
    """Corpus indices of the candidate verse(s) in a BWS pair id."""
    candidate = pair_id.rsplit("__", 1)[-1]
    indices: set[int] = set()
    for part in candidate.split("+"):
        match = CANDIDATE.match(part)
        if match is None:
            raise ValueError(f"cannot parse candidate verse {part!r} "
                             f"in {pair_id}")
        first = int(match["verse"])
        last = int(match["end"] or first)
        span = corpus.span(match["book"], int(match["chapter"]), first, last)
        if not span:
            raise ValueError(f"candidate verse not in corpus: {part} "
                             f"({pair_id})")
        indices |= span
    return frozenset(indices)


def row_is_positive(row: dict,
                    threshold: float = BWS_POSITIVE_THRESHOLD) -> bool:
    """Evaluation-positive rule shared by all BWS/benchmark rows."""
    return row["score"] >= threshold


def row_verse_indices(row: dict, corpus: Corpus,
                      gold_by_id: dict) -> frozenset[int]:
    """The Bible verse(s) a row is about, used as the overlap key.

    Location is deliberately not part of the key. A benchmark row whose pair
    id is the benchmark id uses its gold verse span; a single-verse row from a
    split benchmark span uses the verse suffix in its pair id; a BWS row uses
    the candidate verse(s) in its pair id.
    """
    if row["score_source"] == "benchmark":
        if row["source"] == "benchmark":
            benchmark_id = row["pair_id"]
        else:
            benchmark_id = next(iter(sorted(row["benchmark_ids"])), None)
        if benchmark_id in gold_by_id:
            return frozenset(gold_by_id[benchmark_id].gold)
    return candidate_verse_indices(row["pair_id"], corpus)


def row_single_verse_index(row: dict, corpus: Corpus,
                           gold_by_id: dict) -> int:
    """The one corpus index of the row's Bible verse.

    BWS rows (including benchmark overrides) and split benchmark rows carry
    their single verse in the last pair-id segment. A single-verse pure
    benchmark row whose id has no candidate suffix falls back to its GoldSet
    span.
    """
    indices: frozenset[int] = frozenset()
    try:
        indices = candidate_verse_indices(row["pair_id"], corpus)
    except ValueError:
        pass
    if len(indices) != 1:
        indices = row_verse_indices(row, corpus, gold_by_id)
    if len(indices) != 1:
        raise ValueError(f"{row['pair_id']} does not name exactly one "
                         f"Bible verse: {sorted(indices)}")
    return next(iter(indices))


def deduplicate_rows(rows: list[dict], corpus: Corpus,
                     gold_by_id: dict,
                     threshold: float = BWS_POSITIVE_THRESHOLD) -> list[dict]:
    """Collapse rows with the same Blixen text and Bible verse(s).

    * benchmark beats BWS, keeping the benchmark score;
    * between BWS rows, the higher score wins;
    * the merged row is positive if any merged row was positive.
    Location (Blixen story/page/annotation) is not part of the identity.
    """
    groups: dict[tuple[str, frozenset[int]], list[dict]] = defaultdict(list)
    for row in rows:
        key = (normalize_text(row["blixen_text"]),
               row_verse_indices(row, corpus, gold_by_id))
        groups[key].append(row)

    deduplicated = []
    for group in groups.values():
        benchmark_rows = [row for row in group
                          if row["score_source"] == "benchmark"]
        if benchmark_rows:
            chosen = sorted(benchmark_rows,
                            key=lambda row: (row["source"] != "benchmark",
                                             row["pair_id"]))[0]
            positive = True
        else:
            best_score = max(row["score"] for row in group)
            best = [row for row in group if row["score"] == best_score]
            positive_best = [row for row in best
                             if row_is_positive(row, threshold)]
            chosen = sorted(positive_best or best,
                            key=lambda row: row["pair_id"])[0]
            positive = any(row_is_positive(row, threshold) for row in group)
        merged = dict(chosen)
        merged["positive"] = positive
        merged["dedup_count"] = len(group)
        deduplicated.append(merged)
    deduplicated.sort(key=lambda row: row["pair_id"])
    return deduplicated


def passage_key(text: str, config: FinetuneConfig) -> str:
    """The prepared Blixen passage used to group folds.

    This is the exact string the encoder receives as a query, so two rows with
    the same key are indistinguishable to the model.
    """
    return prepare_query(text, config.use_ortho, config.clean_queries)


def verify_no_passage_leakage(folds: list[dict]) -> dict:
    """Verify that canonical Blixen passages are disjoint across each split."""
    if not folds:
        raise ValueError("cannot verify an empty fold list")
    all_passages = set()
    seen_test_passages = set()
    seen_test_pairs = set()
    for fold in folds:
        train_passages = {passage_identity(row["anchor"])
                          for row in fold["train_rows"]}
        test_passages = {passage_identity(row["anchor"])
                         for row in fold["test_rows"]}
        if train_passages != set(fold["train_passages"]):
            raise RuntimeError(
                f"fold {fold['fold']}: stored train-passage set is stale")
        if test_passages != set(fold["test_passages"]):
            raise RuntimeError(
                f"fold {fold['fold']}: stored test-passage set is stale")
        leaked = train_passages & test_passages
        if leaked:
            raise RuntimeError(
                f"fold {fold['fold']}: {len(leaked)} Blixen passages appear "
                "in both train and test")
        repeated_test = seen_test_passages & test_passages
        if repeated_test:
            raise RuntimeError(
                f"fold {fold['fold']}: {len(repeated_test)} Blixen passages "
                "appear in more than one test fold")
        test_pair_ids = {row["pair_id"] for row in fold["test_rows"]}
        repeated_pairs = seen_test_pairs & test_pair_ids
        if repeated_pairs:
            raise RuntimeError(
                f"fold {fold['fold']}: {len(repeated_pairs)} pairs appear in "
                "more than one test fold")
        seen_test_pairs.update(test_pair_ids)
        seen_test_passages.update(test_passages)
        all_passages.update(train_passages)
        all_passages.update(test_passages)
    if seen_test_passages != all_passages:
        missing = all_passages - seen_test_passages
        raise RuntimeError(
            f"{len(missing)} Blixen passages never appear in a test fold")
    return {
        "group_column": "punctuation-insensitive normalized prepared Blixen passage",
        "n_passages": len(all_passages),
        "n_folds": len(folds),
        "n_train_test_overlaps": 0,
        "n_test_pair_overlaps": 0,
        "all_passages_in_exactly_one_test_fold": True,
    }


def split_rows_by_passage(rows: list[dict],
                          config: FinetuneConfig) -> tuple[list[dict], dict]:
    """Stratified group five-fold split over all scored BWS rows.

    Every prepared Blixen passage is one group. All pairs for a passage are in
    exactly one test fold, and every row of that passage is removed from the
    corresponding training set, including low-scoring negative pairs.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    if config.folds < 2:
        raise ValueError("passage-grouped cross-validation needs at least 2 folds")
    passages = [passage_identity(row["anchor"]) for row in rows]
    unique_passages = list(dict.fromkeys(passages))
    if len(unique_passages) < config.folds:
        raise ValueError(
            f"only {len(unique_passages)} Blixen passages are available for "
            f"{config.folds} folds")
    passage_ids = {passage: index for index, passage in enumerate(unique_passages)}
    groups = [passage_ids[passage] for passage in passages]
    labels = [int(row["score"] >= config.threshold) for row in rows]
    splitter = StratifiedGroupKFold(n_splits=config.folds, shuffle=True,
                                    random_state=config.seed)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(
            splitter.split(np.zeros(len(rows)), labels, groups)):
        train_rows = [rows[int(index)] for index in train_idx]
        test_rows = [rows[int(index)] for index in test_idx]
        train_passages = {passage_identity(row["anchor"])
                          for row in train_rows}
        test_passages = {passage_identity(row["anchor"])
                         for row in test_rows}
        folds.append({
            "fold": fold,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "train_passages": train_passages,
            "test_passages": test_passages,
        })
    leakage = verify_no_passage_leakage(folds)
    return folds, leakage


@dataclass(frozen=True)
class ReproReference:
    """A benchmark reference from the previous paper's fold file.

    ``gold`` and ``band`` come from ``data/fold.csv``. ``sibling_gold`` groups
    the references that share a commentary entry, like ``GoldSet.Reference``,
    so the hybrid objective can mask benchmark siblings without loading the
    annotations folder.
    """
    id: str
    annotation_id: str
    fold: int
    text: str
    gold: frozenset[int]
    band: str
    sibling_gold: frozenset[int]
    resource: str = "benchmark"


def load_repro_references(path: Path = REPRO_FOLDS) -> list[ReproReference]:
    """Read the previous paper's benchmark folds from ``data/fold.csv``.

    The file holds one row per benchmark reference: its id, commentary entry
    (``annotation_id``), fold, relation band, Blixen text and gold verse
    indices (``;``-separated corpus indices). It is self-contained, so no
    annotations folder is needed.
    """
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        required = {"id", "annotation_id", "fold", "band", "blixen_text",
                    "gold_verse_indices"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns {sorted(missing)} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"no references in {path}")

    gold_by_annotation: dict[str, set[int]] = defaultdict(set)
    parsed = []
    for row in rows:
        gold = frozenset(int(index) for index in
                         row["gold_verse_indices"].split(";") if index.strip())
        if not gold:
            raise ValueError(f"no gold verse for {row['id']} in {path}")
        band = row["band"]
        if band not in BANDS:
            raise ValueError(f"unknown band {band!r} for {row['id']}")
        annotation_id = row["annotation_id"] or row["id"]
        gold_by_annotation[annotation_id].update(gold)
        parsed.append((row, gold, band, annotation_id))

    references = [
        ReproReference(
            id=row["id"], annotation_id=annotation_id,
            fold=int(row["fold"]), text=row["blixen_text"], gold=gold,
            band=band, sibling_gold=frozenset(gold_by_annotation[annotation_id]),
        )
        for row, gold, band, annotation_id in parsed
    ]
    if len({reference.id for reference in references}) != len(references):
        raise ValueError(f"duplicate reference id in {path}")
    return sorted(references, key=lambda reference: reference.id)


def split_repro_folds(references: list[ReproReference],
                      config: FinetuneConfig) -> list[dict]:
    """The fold assignment from ``data/fold.csv``, one entry per fold.

    The held-out passages are the prepared Blixen texts of the fold's
    references. Every dataset row with one of those passages is dropped from
    training, negative and positive rows alike.
    """
    grouped: dict[int, list[ReproReference]] = defaultdict(list)
    for reference in references:
        grouped[reference.fold].append(reference)
    if not grouped:
        raise ValueError("no folds in the repro reference file")

    folds = []
    for fold in sorted(grouped):
        test = sorted(grouped[fold], key=lambda reference: reference.id)
        folds.append({
            "fold": fold,
            "test": test,
            "test_ids": {reference.id for reference in test},
            "test_benchmark_ids": {reference.id for reference in test},
            "test_passages": {passage_key(reference.text, config)
                              for reference in test},
        })
    return folds


def _safe_correlation(function, labels: np.ndarray,
                      predictions: np.ndarray) -> tuple[float, float]:
    if (len(labels) < 2 or np.ptp(labels) == 0
            or np.ptp(predictions) == 0):
        return float("nan"), float("nan")
    result = function(labels, predictions)
    return float(result[0]), float(result[1])


def metrics_from_bws_records(
        records: list[dict],
        threshold: float = BWS_POSITIVE_THRESHOLD) -> dict:
    """Fixed Hit@ cutoffs on BWS positives plus correlations on all pairs."""
    from scipy.stats import pearsonr, spearmanr

    labels = np.asarray([record["score"] for record in records], dtype=float)
    predictions = np.asarray([record["cosine"] for record in records],
                             dtype=float)
    positive = [record for record in records if record["positive"]]
    spearman, spearman_p = _safe_correlation(spearmanr, labels, predictions)
    pearson, pearson_p = _safe_correlation(pearsonr, labels, predictions)
    result = {
        "hit_cutoffs": list(HIT_CUTOFFS),
        "top_retrieved": INSPECTION_TOP_K,
        "positive_threshold": threshold,
        "n_pairs": len(records),
        "n_positive_pairs": len(positive),
        "hit_counts": {},
        "Spearman": spearman,
        "spearman_pvalue": spearman_p,
        "Pearson": pearson,
        "pearson_pvalue": pearson_p,
    }
    for cutoff in HIT_CUTOFFS:
        hits = sum(
            record["best_gold_rank"] is not None
            and record["best_gold_rank"] <= cutoff
            for record in positive
        )
        result["hit_counts"][str(cutoff)] = hits
        result[f"Hit@{cutoff}"] = (
            hits / len(positive) if positive else float("nan"))
    return result


def evaluate_bws_rows(retriever: DenseRetriever, test_rows: list[dict],
                      corpus_embeddings: np.ndarray, corpus: Corpus,
                      gold_by_id: dict,
                      threshold: float = BWS_POSITIVE_THRESHOLD
                      ) -> tuple[list[dict], dict, list[dict]]:
    """Evaluate pair correlations and retrieval ranks for held-out rows."""
    if not test_rows:
        raise ValueError("cannot evaluate an empty test fold")

    rows_by_anchor: dict[str, list[dict]] = defaultdict(list)
    for row in test_rows:
        rows_by_anchor[row["anchor"]].append(row)
    anchors = list(rows_by_anchor)
    verses = list(dict.fromkeys(row["verse"] for row in test_rows))
    anchor_embeddings = retriever.encode(
        [retriever.query_prefix + text for text in anchors])
    verse_embeddings = retriever.encode(
        [retriever.doc_prefix + text for text in verses])
    anchor_index = {text: index for index, text in enumerate(anchors)}
    verse_index = {text: index for index, text in enumerate(verses)}

    rankings = {}
    for anchor, index in anchor_index.items():
        similarities = anchor_embeddings[index] @ corpus_embeddings.T
        ordered = np.argsort(-similarities, kind="stable")
        rankings[anchor] = (ordered[:INSPECTION_TOP_K], similarities)

    records = []
    record_by_pair_id = {}
    for row in test_rows:
        anchor_vector = anchor_embeddings[anchor_index[row["anchor"]]]
        verse_vector = verse_embeddings[verse_index[row["verse"]]]
        cosine = float(anchor_vector @ verse_vector)
        positive = row["score"] >= threshold
        correct_verses = []
        best_gold_rank = None
        if positive:
            gold = row_verse_indices(row, corpus, gold_by_id)
            similarities = rankings[row["anchor"]][1]
            correct_verses = [
                {
                    "verse_id": int(verse_id),
                    "reference": corpus.reference(verse_id),
                    # Match tools.dense.DenseRetriever.ranks: tied verses do
                    # not count as being ranked above the gold verse.
                    "rank": int(
                        1 + np.count_nonzero(
                            similarities > similarities[verse_id])),
                }
                for verse_id in sorted(gold)
            ]
            if correct_verses:
                best_gold_rank = min(item["rank"] for item in correct_verses)
        record = {
            "pair_id": row["pair_id"],
            "score": float(row["score"]),
            "cosine": cosine,
            "positive": bool(positive),
            "best_gold_rank": best_gold_rank,
            "correct_verses": correct_verses,
        }
        records.append(record)
        record_by_pair_id[row["pair_id"]] = record

    passages = []
    for anchor in anchors:
        anchor_rows = rows_by_anchor[anchor]
        top_ids, _ = rankings[anchor]
        positive_pairs = []
        for row in sorted(anchor_rows, key=lambda item: item["pair_id"]):
            record = record_by_pair_id[row["pair_id"]]
            if record["positive"]:
                positive_pairs.append({
                    "pair_id": record["pair_id"],
                    "score": record["score"],
                    "correct_verses": record["correct_verses"],
                    "best_correct_rank": record["best_gold_rank"],
                })
        blixen_text = max(
            (row["blixen_text"] for row in anchor_rows),
            key=lambda text: (len(text), text))
        passages.append({
            "passage_id": passage_identity(anchor),
            "blixen_text": blixen_text,
            "n_test_pairs": len(anchor_rows),
            "top_100_verse_ids": [int(value) for value in top_ids],
            "top_100_references": [corpus.reference(int(value))
                                   for value in top_ids],
            "positive_pairs": positive_pairs,
        })
    return records, metrics_from_bws_records(records, threshold), passages


def evaluate_tuned_model(model: SentenceTransformer, model_name: str,
                         documents: list[str], test_rows: list[dict],
                         corpus: Corpus, gold_by_id: dict,
                         config: FinetuneConfig
                         ) -> tuple[list[dict], dict, list[dict]]:
    retriever = DenseRetriever.from_model(
        model, model_name, use_ortho=config.use_ortho,
        clean_queries=config.clean_queries,
        batch_size=config.encode_batch_size)
    corpus_embeddings = retriever.encode(
        [retriever.doc_prefix + document for document in documents])
    return evaluate_bws_rows(
        retriever, test_rows, corpus_embeddings, corpus, gold_by_id,
        threshold=config.threshold)


def amp_enabled(config: FinetuneConfig) -> bool:
    return config.use_amp and bool(config.device) and config.device.startswith("cuda")


def precision_args(config: FinetuneConfig) -> dict[str, bool]:
    """Select bf16/fp16 the same way as SenSim's get_float_args()."""
    if not amp_enabled(config):
        return {"bf16": False, "fp16": False}
    if torch.cuda.is_bf16_supported():
        return {"bf16": True, "fp16": False}
    return {"bf16": False, "fp16": True}


def cast_for_amp(model: SentenceTransformer,
                 config: FinetuneConfig) -> SentenceTransformer:
    """fp16 AMP needs fp32 master weights; Qwen3 checkpoints are bf16."""
    if (precision_args(config)["fp16"]
            and next(model.parameters()).dtype == torch.bfloat16):
        model.float()
        print("  fp16 AMP with a bf16 checkpoint: model cast to float32")
    return model


def build_training_dataset(train_rows: list[dict],
                           model_name: str = "") -> Dataset:
    """Build the three-column Dataset consumed by SentenceTransformerTrainer."""
    query_prefix, document_prefix = prefixes_for(model_name)
    return Dataset.from_dict({
        "text1": [query_prefix + row["anchor"] for row in train_rows],
        "text2": [document_prefix + row["verse"] for row in train_rows],
        "label": [float(row["score"]) for row in train_rows],
    })


def build_contrastive_dataset(train_rows: list[dict], corpus: Corpus,
                              gold_by_id: dict,
                              model_name: str,
                              threshold: float) -> Dataset:
    """Build positive anchors plus same-passage hard negatives.

    Known positive verses are unioned by passage and expanded to corpus
    duplicates. A row with score < threshold is attached as a hard negative
    only when none of its verse indices is already positive for that passage.
    """
    query_prefix, document_prefix = prefixes_for(model_name)
    positive_by_passage: dict[str, set[int]] = defaultdict(set)
    positive_rows: dict[str, list[dict]] = defaultdict(list)
    negative_rows: dict[str, list[dict]] = defaultdict(list)
    for row in train_rows:
        passage = passage_identity(row["anchor"])
        if row["score"] >= threshold:
            positive_rows[passage].append(row)
            positive_by_passage[passage].update(
                row_verse_indices(row, corpus, gold_by_id))
        elif row["score"] < threshold:
            negative_rows[passage].append(row)
    known_by_passage = {
        passage: corpus.duplicates_of(verses)
        for passage, verses in positive_by_passage.items()
    }

    anchors = []
    positives = []
    hard_negatives = []
    hard_negative_valid = []
    known_positive_ids = []
    positive_verse_ids = []
    hard_negative_verse_ids = []
    for passage, rows in positive_rows.items():
        known = known_by_passage[passage]
        candidates = {}
        for row in negative_rows.get(passage, []):
            verse_ids = row_verse_indices(row, corpus, gold_by_id)
            if verse_ids & known:
                continue
            candidates.setdefault(frozenset(verse_ids), row)
        for positive in rows:
            base = {
                "anchor_text": query_prefix + positive["anchor"],
                "positive_text": document_prefix + positive["verse"],
                "known_positive_ids": json.dumps(sorted(known)),
                "positive_verse_ids": json.dumps(sorted(
                    row_verse_indices(positive, corpus, gold_by_id))),
            }
            if not candidates:
                anchors.append(base["anchor_text"])
                positives.append(base["positive_text"])
                hard_negatives.append("")
                hard_negative_valid.append(0)
                known_positive_ids.append(base["known_positive_ids"])
                positive_verse_ids.append(base["positive_verse_ids"])
                hard_negative_verse_ids.append("[]")
                continue
            for negative in candidates.values():
                anchors.append(base["anchor_text"])
                positives.append(base["positive_text"])
                hard_negatives.append(document_prefix + negative["verse"])
                hard_negative_valid.append(1)
                known_positive_ids.append(base["known_positive_ids"])
                positive_verse_ids.append(base["positive_verse_ids"])
                hard_negative_verse_ids.append(json.dumps(sorted(
                    row_verse_indices(negative, corpus, gold_by_id))))
    return Dataset.from_dict({
        "anchor_text": anchors,
        "positive_text": positives,
        "hard_negative_text": hard_negatives,
        "hard_negative_valid": hard_negative_valid,
        "known_positive_ids": known_positive_ids,
        "positive_verse_ids": positive_verse_ids,
        "hard_negative_verse_ids": hard_negative_verse_ids,
    })


class MaskedContrastiveBatchCollator:
    """Tokenize positive candidates and same-passage hard negatives."""

    valid_label_columns = []

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _tokenize(self, texts: list[str]) -> dict:
        return self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt")

    def __call__(self, features: list[dict]) -> dict:
        anchor = self._tokenize(
            [feature["anchor_text"] for feature in features])
        positive = self._tokenize(
            [feature["positive_text"] for feature in features])
        hard_negative = self._tokenize(
            [feature["hard_negative_text"] or " " for feature in features])
        batch = {}
        for key, value in anchor.items():
            batch[f"anchor_{key}"] = value
        for key, value in positive.items():
            batch[f"positive_{key}"] = value
        for key, value in hard_negative.items():
            batch[f"hard_negative_{key}"] = value

        known_sets = [
            set(json.loads(feature["known_positive_ids"]))
            for feature in features
        ]
        positive_sets = [
            set(json.loads(feature["positive_verse_ids"]))
            for feature in features
        ]
        hard_negative_sets = [
            set(json.loads(feature["hard_negative_verse_ids"]))
            for feature in features
        ]
        candidates = positive_sets + hard_negative_sets
        positive_mask = torch.tensor(
            [
                [bool(known & candidate) for candidate in candidates]
                for known in known_sets
            ],
            dtype=torch.bool,
        )
        hard_valid = [bool(value) for value in
                      (feature["hard_negative_valid"] for feature in features)]
        candidate_valid = torch.tensor(
            [[True] * len(features) + hard_valid for _ in features],
            dtype=torch.bool,
        )
        batch["positive_candidate_mask"] = positive_mask
        batch["candidate_valid"] = candidate_valid
        return batch


def _masked_contrastive_loss(anchor_embeddings: torch.Tensor,
                             candidate_embeddings: torch.Tensor,
                             positive_mask: torch.Tensor,
                             candidate_valid: torch.Tensor,
                             scale: float) -> torch.Tensor:
    """Multi-positive InfoNCE over in-batch and same-passage negatives."""
    anchor = F.normalize(anchor_embeddings.float(), dim=1)
    candidates = F.normalize(candidate_embeddings.float(), dim=1)
    scores = scale * (anchor @ candidates.T)
    scores = scores.masked_fill(~candidate_valid, float("-inf"))
    has_positive = positive_mask.any(dim=1)
    has_negative = (candidate_valid & ~positive_mask).any(dim=1)
    eligible = has_positive & has_negative
    if not bool(eligible.any()):
        return scores.sum() * 0.0
    positive_scores = scores.masked_fill(~positive_mask, float("-inf"))
    log_denominator = torch.logsumexp(scores, dim=1)
    log_positive = torch.logsumexp(positive_scores, dim=1)
    return (log_denominator - log_positive)[eligible].mean()


class MaskedContrastiveLossModule(torch.nn.Module):
    """Attach the encoder to the loss for SentenceTransformers optimizers.

    SentenceTransformerTrainer builds its optimizer parameter groups from the
    loss module. Standard losses contain ``model`` as a child module; keeping
    the same structure ensures all embedding parameters are optimized.
    """

    def __init__(self, model: SentenceTransformer, scale: float):
        super().__init__()
        self.model = model
        self.scale = scale

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "MaskedContrastiveTrainer.compute_loss performs the forward pass")


class MaskedContrastiveTrainer(SentenceTransformerTrainer):
    """SentenceTransformer trainer using the masked in-batch objective."""

    def __init__(self, *args, contrastive_scale: float = 20.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.contrastive_scale = contrastive_scale

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        anchor_features = {
            key[len("anchor_"):]: value
            for key, value in inputs.items() if key.startswith("anchor_")
        }
        positive_features = {
            key[len("positive_"):]: value
            for key, value in inputs.items() if key.startswith("positive_")
        }
        hard_negative_features = {
            key[len("hard_negative_"):]: value
            for key, value in inputs.items()
            if key.startswith("hard_negative_")
        }
        anchor_embeddings = model(anchor_features)["sentence_embedding"]
        positive_embeddings = model(positive_features)["sentence_embedding"]
        hard_negative_embeddings = model(
            hard_negative_features)["sentence_embedding"]
        candidate_embeddings = torch.cat(
            [positive_embeddings, hard_negative_embeddings], dim=0)
        loss = _masked_contrastive_loss(
            anchor_embeddings,
            candidate_embeddings,
            inputs["positive_candidate_mask"],
            inputs["candidate_valid"],
            self.contrastive_scale,
        )
        if return_outputs:
            return loss, {}
        return loss


def train_contrastive_model(model_name: str, train_rows: list[dict],
                            corpus: Corpus, gold_by_id: dict,
                            config: FinetuneConfig, seed: int, fold: int,
                            loss_log: dict[str, float] | None = None,
                            prefix_model_name: str | None = None,
                            base_model: SentenceTransformer | None = None
                            ) -> tuple[SentenceTransformer, dict]:
    """Run supervised contrastive training before or after CoSENT."""
    identity = prefix_model_name or model_name
    dataset = build_contrastive_dataset(train_rows, corpus, gold_by_id,
                                        identity, config.threshold)
    if len(dataset) < 2:
        raise ValueError("contrastive training needs at least two examples")
    model = (base_model if base_model is not None
             else SentenceTransformer(model_name, device=config.device))
    model.max_seq_length = config.max_seq_length
    if base_model is None:
        model = cast_for_amp(model, config)
    trainer_dir = ensure_dir(
        config.out_dir / "trainer_contrastive" / model_slug(identity)
        / f"fold_{fold}_seed_{seed}")
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=config.contrastive_epochs,
        learning_rate=config.contrastive_learning_rate,
        warmup_steps=config.warmup_ratio,
        per_device_train_batch_size=config.contrastive_batch_size,
        gradient_accumulation_steps=(
            config.contrastive_gradient_accumulation_steps),
        weight_decay=config.weight_decay,
        lr_scheduler_type="linear",
        eval_strategy="no",
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_drop_last=len(dataset) >= config.contrastive_batch_size,
        dataloader_num_workers=0,
        seed=seed,
        data_seed=seed,
        **precision_args(config),
    )
    trainer = MaskedContrastiveTrainer(
        model=model,
        train_dataset=dataset,
        loss=MaskedContrastiveLossModule(model, config.contrastive_scale),
        data_collator=MaskedContrastiveBatchCollator(
            model.tokenizer, model.max_seq_length),
        args=training_args,
        contrastive_scale=config.contrastive_scale,
    )
    trainer.train()
    optimizer_parameters = sum(
        len(group["params"]) for group in trainer.optimizer.param_groups)
    if optimizer_parameters == 0:
        raise RuntimeError(
            "supervised contrastive optimizer contains no model parameters")
    _collect_epoch_losses(
        trainer, loss_log, f"contrastive fold {fold} seed {seed}")
    metadata = {
        "n_examples": len(dataset),
        "n_hard_negative_examples": sum(
            dataset["hard_negative_valid"]),
        "optimizer_parameters": optimizer_parameters,
    }
    return trainer.model, metadata


def resolve_blixen_pages(path: Path | None) -> Path:
    """Resolve the Blixen page corpus from an explicit or default path."""
    if path is not None:
        if path.exists():
            return path
        raise FileNotFoundError(f"Blixen pages file not found: {path}")
    for candidate in BLIXEN_PAGE_PATHS:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Blixen_pages.json not found; pass --blixen-pages PATH")


def load_blixen_sentences(path: Path, config: FinetuneConfig) -> list[str]:
    """Extract, prepare, and deduplicate sentences from Blixen pages."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        entries = list(payload.values())
    else:
        entries = list(payload)

    sentences = []
    seen = set()
    for entry in entries:
        page_text = entry.get("text", "") if isinstance(entry, dict) else str(entry)
        for sentence in BLIXEN_SENTENCE_BOUNDARY.split(page_text):
            sentence = sentence.strip()
            if len(sentence) < 20 or len(sentence.split()) < 3:
                continue
            prepared = prepare_query(
                sentence, config.use_ortho, config.clean_queries)
            if len(prepared) < 20 or len(prepared.split()) < 3:
                continue
            if prepared not in seen:
                seen.add(prepared)
                sentences.append(prepared)
    return sentences


def build_pretraining_texts(documents: list[str], blixen_sentences: list[str],
                            model_name: str, ct_corpus: str) -> list[str]:
    """Collect unique CT texts without using supervised BWS query rows."""
    query_prefix, document_prefix = prefixes_for(model_name)
    if ct_corpus == "bible":
        inputs = [document_prefix + text for text in documents]
    elif ct_corpus == "bible+blixen":
        inputs = [
            *(document_prefix + text for text in documents),
            *(query_prefix + text for text in blixen_sentences),
        ]
    else:
        raise ValueError(f"unknown CT corpus mode: {ct_corpus!r}")

    texts = []
    seen = set()
    for text in inputs:
        if text and text.strip() and text not in seen:
            seen.add(text)
            texts.append(text)
    return texts


def build_unsupervised_dataset(texts: list[str], config: FinetuneConfig,
                               seed: int) -> Dataset:
    """Build SenSim's unlabeled one-sentence CT dataset."""
    if not texts:
        raise ValueError("no unlabeled texts are available for pretraining")
    if config.pretrain_max_samples is not None:
        limit = min(config.pretrain_max_samples, len(texts))
        if limit < len(texts):
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(texts), size=limit, replace=False)
            texts = [texts[int(index)] for index in indices]
    return Dataset.from_dict({"sentence": texts})


def pretrained_model_path(model_name: str, config: FinetuneConfig,
                          seed: int) -> Path:
    """Stable output location for reuse of one unsupervised checkpoint."""
    query_prefix, _ = prefixes_for(model_name)
    prefix_tag = "_e5-query-passage" if query_prefix else ""
    corpus_tag = config.ct_corpus.replace("+", "_")
    samples = "all" if config.pretrain_max_samples is None else str(
        config.pretrain_max_samples)
    tag = (f"e{config.pretrain_epochs}_bs{config.pretrain_batch_size}"
           f"_ga{config.pretrain_gradient_accumulation_steps}"
           f"_lr{config.pretrain_learning_rate:g}_n{samples}"
           f"_seed{seed}_seq{config.max_seq_length}"
           f"_ct-{corpus_tag}{prefix_tag}")
    return config.out_dir / "pretrained" / f"{model_slug(model_name)}_{tag}"


def _remove_output_directory(path: Path, root: Path) -> None:
    """Remove one generated output directory, never the output root or above."""
    target = path.resolve()
    output_root = root.resolve()
    if target == output_root or output_root not in target.parents:
        raise ValueError(f"refusing to remove directory outside {output_root}: {target}")
    if target.exists():
        shutil.rmtree(target)


def pretrain_model(model_name: str, texts: list[str],
                   config: FinetuneConfig, seed: int) -> tuple[Path, dict]:
    """Optional SenSim-style CT pretraining; returns a reusable checkpoint."""
    checkpoint = pretrained_model_path(model_name, config, seed)
    metadata = {
        "enabled": True,
        "seed": seed,
        "checkpoint": str(checkpoint),
        "loss": "ContrastiveTensionLossInBatchNegatives",
        "n_unique_texts": len(texts),
    }
    if checkpoint.exists() and any(checkpoint.iterdir()) and not config.force_pretrain:
        metadata["reused"] = True
        print(f"reusing unsupervised checkpoint: {checkpoint}")
        return checkpoint, metadata

    dataset = build_unsupervised_dataset(texts, config, seed)
    if len(dataset) < 2:
        raise ValueError("unsupervised pretraining needs at least two unique texts")
    print(f"unsupervised pretraining (seed {seed}): {model_name} on "
          f"{len(dataset)} unique texts for {config.pretrain_epochs} epochs")

    model = SentenceTransformer(model_name, device=config.device)
    model.max_seq_length = config.max_seq_length
    model = cast_for_amp(model, config)
    precision = precision_args(config)
    trainer_dir = ensure_dir(
        config.out_dir / "trainer_pretrain" / model_slug(model_name)
        / f"seed_{seed}")
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=config.pretrain_epochs,
        learning_rate=config.pretrain_learning_rate,
        # Transformers v5: a float is a fraction of the total training steps.
        warmup_steps=config.warmup_ratio,
        per_device_train_batch_size=config.pretrain_batch_size,
        gradient_accumulation_steps=config.pretrain_gradient_accumulation_steps,
        weight_decay=config.weight_decay,
        lr_scheduler_type="linear",
        eval_strategy="no",
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        dataloader_drop_last=len(dataset) >= config.pretrain_batch_size,
        dataloader_num_workers=0,
        seed=seed,
        data_seed=seed,
        **precision,
    )
    loss = ContrastiveTensionLossInBatchNegatives(
        model, scale=config.loss_scale)
    trainer = SentenceTransformerTrainer(
        model=model,
        train_dataset=dataset,
        loss=loss,
        args=training_args,
    )
    loss_log: dict[str, float] = {}
    trainer.train()
    _collect_epoch_losses(trainer, loss_log, "pretrain")

    if checkpoint.exists():
        _remove_output_directory(checkpoint, config.out_dir)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    trainer.model.save(str(checkpoint))
    metadata.update({
        "reused": False,
        "n_used_texts": len(dataset),
        "epoch_loss": loss_log,
    })
    print(f"saved unsupervised checkpoint: {checkpoint}")
    return checkpoint, metadata


def _collect_epoch_losses(trainer: SentenceTransformerTrainer,
                          loss_log: dict[str, float] | None,
                          label: str) -> None:
    """Copy the Trainer's epoch-level loss messages into the existing JSON log."""
    if loss_log is None:
        return
    epoch_losses: dict[str, float] = {}
    for entry in trainer.state.log_history:
        if "loss" not in entry or "epoch" not in entry:
            continue
        epoch = max(1, int(round(float(entry["epoch"]))))
        epoch_losses[f"epoch {epoch}"] = float(entry["loss"])
    for key, value in epoch_losses.items():
        loss_log[key] = value
        print(f"  {label} {key}: train_loss={value:.4f}", flush=True)


def train_model(model_name: str, train_rows: list[dict],
                config: FinetuneConfig, seed: int,
                loss_log: dict[str, float] | None = None,
                loss_label: str = "",
                prefix_model_name: str | None = None,
                base_model: SentenceTransformer | None = None
                ) -> SentenceTransformer:
    """Fine-tune one model with SenSim's Dataset + Trainer + CoSENTLoss path."""
    if not train_rows:
        raise ValueError("cannot train on an empty fold")

    train_dataset = build_training_dataset(
        train_rows, prefix_model_name or model_name)
    model = (base_model if base_model is not None
             else SentenceTransformer(model_name, device=config.device))
    model.max_seq_length = config.max_seq_length
    if base_model is None:
        model = cast_for_amp(model, config)

    precision = precision_args(config)
    trainer_dir = ensure_dir(
        config.out_dir / "trainer" / model_slug(model_name) / f"seed_{seed}")
    max_steps = (-1 if config.steps_per_epoch is None
                 else config.steps_per_epoch * config.epochs)
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=config.epochs,
        max_steps=max_steps,
        learning_rate=config.learning_rate,
        # Transformers v5 accepts a float warmup_steps as a fraction of the
        # total steps; this replaces the deprecated warmup_ratio argument.
        warmup_steps=config.warmup_ratio,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        weight_decay=config.weight_decay,
        lr_scheduler_type=config.lr_scheduler_type,
        eval_strategy="no",
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        dataloader_drop_last=len(train_rows) >= config.batch_size,
        dataloader_num_workers=0,
        seed=seed,
        data_seed=seed,
        **precision,
    )
    loss = CoSENTLoss(model, scale=config.loss_scale)
    trainer = SentenceTransformerTrainer(
        model=model,
        train_dataset=train_dataset,
        loss=loss,
        args=training_args,
    )
    trainer.train()
    _collect_epoch_losses(trainer, loss_log, loss_label)
    return trainer.model


def _free_memory(device: str | None) -> None:
    import torch

    gc.collect()
    if device and device.startswith("cuda"):
        torch.cuda.empty_cache()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                    encoding="utf-8")


def _mean(values: list[float]) -> float:
    return float(np.nanmean(values)) if values else float("nan")


def aggregate_seed_metrics(seed_metrics: list[dict]) -> dict:
    """Mean and standard deviation across supervised seeds for one fold."""
    if not seed_metrics:
        raise ValueError("cannot aggregate an empty list of seed metrics")
    mean = {
        "hit_cutoffs": seed_metrics[0]["hit_cutoffs"],
        "top_retrieved": seed_metrics[0]["top_retrieved"],
        "positive_threshold": seed_metrics[0]["positive_threshold"],
        "n_pairs": seed_metrics[0]["n_pairs"],
        "n_positive_pairs": seed_metrics[0]["n_positive_pairs"],
    }
    std = {
        "n_pairs": seed_metrics[0]["n_pairs"],
        "n_positive_pairs": seed_metrics[0]["n_positive_pairs"],
    }
    for metric in BWS_EVAL_METRICS:
        values = [entry[metric] for entry in seed_metrics]
        mean[metric] = float(np.nanmean(values))
        std[metric] = float(np.nanstd(values))
    return {"mean": mean, "std": std}


def summarize(folds: list[dict], stage: str | None = None) -> dict:
    """Mean and standard deviation across folds of the per-fold seed means."""
    summary = {}
    for metric in BWS_EVAL_METRICS:
        before = [fold["zero_shot"][metric] for fold in folds]
        if stage is None:
            after = [fold["mean_over_seeds"][metric] for fold in folds]
            seed_std = [fold["std_over_seeds"][metric] for fold in folds]
        else:
            after = [fold["stage_mean_over_seeds"][stage][metric]
                     for fold in folds]
            seed_std = [fold["stage_std_over_seeds"][stage][metric]
                        for fold in folds]
        summary[metric] = {
            "zero_shot": _mean(before),
            "finetuned": _mean(after),
            "seed_std": _mean(seed_std),
            "finetuned_std": float(np.nanstd(after)) if after else float("nan"),
        }
    return summary


def simple_report(model_results: dict) -> dict:
    """Compact report for the passage-disjoint BWS evaluation."""
    folds = model_results["folds"]
    pooled = model_results["out_of_fold"]
    return {
        "model": model_results["model"],
        "loss": model_results["loss"],
        "n_folds": len(folds),
        "hit_cutoffs": model_results["hit_cutoffs"],
        "top_retrieved": model_results["top_retrieved"],
        "positive_threshold": model_results["positive_threshold"],
        "mean_over_folds": {
            metric: {
                "zero_shot": model_results["summary"][metric]["zero_shot"],
                "seed_mean": model_results["summary"][metric]["finetuned"],
                "seed_std": model_results["summary"][metric]["seed_std"],
                "fold_std": model_results["summary"][metric]["finetuned_std"],
            }
            for metric in BWS_EVAL_METRICS
        },
        "out_of_fold": {
            "n_pairs": pooled["n_pairs"],
            "n_positive_pairs": pooled["n_positive_pairs"],
            **{
                metric: {
                    "zero_shot": pooled["zero_shot"][metric],
                    "seed_mean": pooled["finetuned"][metric],
                    "seed_std": pooled["finetuned_std"][metric],
                }
                for metric in BWS_EVAL_METRICS
            },
        },
        "stage_summary": {
            stage: {
                metric: {
                    "zero_shot": values[metric]["zero_shot"],
                    "seed_mean": values[metric]["finetuned"],
                    "seed_std": values[metric]["seed_std"],
                    "fold_std": values[metric]["finetuned_std"],
                }
                for metric in BWS_EVAL_METRICS
            }
            for stage, values in model_results["stage_summary"].items()
        },
    }


def print_summary(slug: str, summary: dict) -> None:
    print(f"\n=== {slug} - mean over folds of the seed average ===")
    print("  {:10s} {:>9s} {:>9s} {:>9s} {:>9s}".format(
        "metric", "zero-shot", "seed mean", "seed sd", "fold sd"))
    for metric in BWS_EVAL_METRICS:
        row = summary[metric]
        print(f"  {metric:10s} {row['zero_shot']:9.3f} "
              f"{row['finetuned']:9.3f} {row['seed_std']:9.3f} "
              f"{row['finetuned_std']:9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3,
                        help="independent seeds per fold; also one independent "
                             "pretrained checkpoint per seed when enabled")
    parser.add_argument("--seed", type=int, default=42,
                        help="base seed for folds and training")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="BWS score cutoff: >= threshold is positive and "
                             "< threshold is negative (default: 0)")
    parser.add_argument("--no-cosent", dest="cosent", action="store_false",
                        help="skip CoSENT and use only enabled CT/contrastive "
                             "stages")
    parser.add_argument("--epochs", type=int, default=4,
                        help="CoSENT training epochs per fold and seed")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-scheduler-type", default="linear")
    parser.add_argument("--loss-scale", type=float, default=20.0)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--steps-per-epoch", type=int, default=None,
                        help="cap the batches per epoch (smoke tests)")
    parser.add_argument("--unsupervised-pretrain", action="store_true",
                        help="run optional SenSim-style CT pretraining before "
                             "the supervised folds")
    parser.add_argument("--ct-corpus", choices=["bible", "bible+blixen"],
                        default="bible",
                        help="unlabeled corpus for CT: Bible verses only or "
                             "Bible verses plus sentences from Blixen pages")
    parser.add_argument("--blixen-pages", type=Path, default=None,
                        help="path to Blixen_pages.json; required for "
                             "--ct-corpus bible+blixen if not at a default path")
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--pretrain-batch-size", type=int, default=16)
    parser.add_argument("--pretrain-gradient-accumulation-steps", type=int,
                        default=16)
    parser.add_argument("--pretrain-lr", type=float, default=2e-5)
    parser.add_argument("--pretrain-max-samples", type=int, default=None,
                        help="cap the unique unlabeled texts (smoke tests)")
    parser.add_argument("--force-pretrain", action="store_true",
                        help="regenerate an existing pretrained checkpoint")
    parser.add_argument("--supervised-contrastive", action="store_true",
                        help="run masked in-batch supervised contrastive "
                             "training after CoSENT")
    parser.add_argument("--contrastive-epochs", type=int, default=3)
    parser.add_argument("--contrastive-batch-size", type=int, default=32)
    parser.add_argument("--contrastive-gradient-accumulation-steps",
                        type=int, default=1)
    parser.add_argument("--contrastive-lr", type=float, default=1e-5)
    parser.add_argument("--contrastive-scale", type=float, default=20.0)
    parser.add_argument("--no-ortho", action="store_true",
                        help="skip the Danish aa orthography normalisation")
    parser.add_argument("--no-clean-queries", action="store_true",
                        help="keep dialogue delimiters and attribution")
    parser.add_argument("--no-amp", action="store_true",
                        help="disable bf16/fp16 automatic mixed precision")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    config = FinetuneConfig(
        data=args.data, models=args.models, out_dir=args.out_dir,
        folds=args.folds, seeds=args.seeds, seed=args.seed,
        threshold=args.threshold,
        cosent=args.cosent,
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, warmup_ratio=args.warmup_ratio,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        loss_scale=args.loss_scale,
        unsupervised_pretrain=args.unsupervised_pretrain,
        ct_corpus=args.ct_corpus,
        blixen_pages=args.blixen_pages,
        pretrain_epochs=args.pretrain_epochs,
        pretrain_batch_size=args.pretrain_batch_size,
        pretrain_gradient_accumulation_steps=(
            args.pretrain_gradient_accumulation_steps),
        pretrain_learning_rate=args.pretrain_lr,
        pretrain_max_samples=args.pretrain_max_samples,
        force_pretrain=args.force_pretrain,
        supervised_contrastive=args.supervised_contrastive,
        contrastive_epochs=args.contrastive_epochs,
        contrastive_batch_size=args.contrastive_batch_size,
        contrastive_gradient_accumulation_steps=(
            args.contrastive_gradient_accumulation_steps),
        contrastive_learning_rate=args.contrastive_lr,
        contrastive_scale=args.contrastive_scale,
        max_seq_length=args.max_seq_length,
        encode_batch_size=args.encode_batch_size,
        steps_per_epoch=args.steps_per_epoch,
        use_ortho=not args.no_ortho,
        clean_queries=not args.no_clean_queries,
        use_amp=not args.no_amp,
        device=args.device,
    )
    if config.folds < 2:
        parser.error("--folds must be at least 2")
    if config.seeds < 1:
        parser.error("--seeds must be at least 1")
    if not -1.0 <= config.threshold <= 1.0:
        parser.error("--threshold must be in [-1, 1]")
    if not config.cosent and not (config.unsupervised_pretrain
                                  or config.supervised_contrastive):
        parser.error("--no-cosent requires --unsupervised-pretrain or "
                     "--supervised-contrastive")
    if config.epochs < 1:
        parser.error("--epochs must be at least 1")
    if config.batch_size < 2:
        parser.error("--batch-size must be at least 2 for CoSENT")
    if config.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be at least 1")
    if not 0.0 <= config.warmup_ratio < 1.0:
        parser.error("--warmup-ratio must be in [0, 1)")
    if config.loss_scale <= 0:
        parser.error("--loss-scale must be positive")
    if config.steps_per_epoch is not None and config.steps_per_epoch < 1:
        parser.error("--steps-per-epoch must be at least 1")
    if config.unsupervised_pretrain:
        if config.pretrain_epochs < 1:
            parser.error("--pretrain-epochs must be at least 1")
        if config.pretrain_batch_size < 2:
            parser.error("--pretrain-batch-size must be at least 2 for CT")
        if config.pretrain_gradient_accumulation_steps < 1:
            parser.error(
                "--pretrain-gradient-accumulation-steps must be at least 1")
        if config.pretrain_learning_rate <= 0:
            parser.error("--pretrain-lr must be positive")
        if (config.pretrain_max_samples is not None
                and config.pretrain_max_samples < 2):
            parser.error("--pretrain-max-samples must be at least 2")
    if config.supervised_contrastive:
        if config.contrastive_epochs < 1:
            parser.error("--contrastive-epochs must be at least 1")
        if config.contrastive_batch_size < 2:
            parser.error("--contrastive-batch-size must be at least 2")
        if config.contrastive_gradient_accumulation_steps < 1:
            parser.error(
                "--contrastive-gradient-accumulation-steps must be at least 1")
        if config.contrastive_learning_rate <= 0:
            parser.error("--contrastive-lr must be positive")
        if config.contrastive_scale <= 0:
            parser.error("--contrastive-scale must be positive")
    if config.device is None:
        config.device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = Corpus.load()
    documents = [prepare_document(text, config.use_ortho)
                 for text in corpus.documents]
    blixen_sentences = []
    if config.unsupervised_pretrain and config.ct_corpus == "bible+blixen":
        blixen_path = resolve_blixen_pages(config.blixen_pages)
        blixen_sentences = load_blixen_sentences(blixen_path, config)
    # data/fold.csv is now used only as a gold-verse lookup for benchmark rows;
    # its old fold assignments are deliberately not used for this protocol.
    gold_references = load_repro_references()
    gold_by_id = {reference.id: reference for reference in gold_references}

    raw_rows = load_rows(config.data, config)
    rows = deduplicate_rows(raw_rows, corpus, gold_by_id,
                           threshold=config.threshold)
    folds, leakage = split_rows_by_passage(rows, config)
    positive_rows = [row for row in rows
                     if row["score"] >= config.threshold]
    out_dir = ensure_dir(config.out_dir)

    print(f"{len(raw_rows)} raw rows -> {len(rows)} after deduplication; "
          f"{len(positive_rows)} positive pairs at score >= "
          f"{config.threshold}; {leakage['n_passages']} Blixen passages; "
          f"{config.folds}-fold grouped split")
    print(f"passage leakage: {leakage['n_train_test_overlaps']} train/test "
          "overlaps; all passages assigned to exactly one test fold")
    if config.unsupervised_pretrain:
        print(f"unsupervised pretraining: on, CT, "
              f"corpus={config.ct_corpus}, {config.pretrain_epochs} "
              "epochs per seed")
        if config.ct_corpus == "bible+blixen":
            print(f"Blixen source: {blixen_path}; "
                  f"{len(blixen_sentences)} unique prepared sentences")
    else:
        print("unsupervised pretraining: off")
    if config.supervised_contrastive:
        print(f"supervised contrastive: on, {config.contrastive_epochs} "
              "epochs per fold and seed")
    else:
        print("supervised contrastive: off")
    print(f"CoSENT: {'on' if config.cosent else 'off'}")
    print("test rows per fold: "
          + ", ".join(str(len(fold["test_rows"])) for fold in folds))
    print("test positives per fold: "
          + ", ".join(str(sum(row["score"] >= config.threshold
                              for row in fold["test_rows"]))
                      for fold in folds))
    print("test passages per fold: "
          + ", ".join(str(len(fold["test_passages"])) for fold in folds))
    print(f"models: {', '.join(config.models)}")

    fold_summaries = []
    for fold in folds:
        test_rows = fold["test_rows"]
        fold_summaries.append({
            "fold": fold["fold"],
            "n_train_rows": len(fold["train_rows"]),
            "n_test_rows": len(test_rows),
            "n_train_passages": len(fold["train_passages"]),
            "n_test_passages": len(fold["test_passages"]),
            "n_test_positive_pairs": sum(
                row["score"] >= config.threshold for row in test_rows),
        })
    results = {
        "config": config_dict(config),
        "n_raw_rows": len(raw_rows),
        "n_rows": len(rows),
        "n_distinct_text_pairs": len({row["group"] for row in rows}),
        "n_positive_pairs": len(positive_rows),
        "n_passages": leakage["n_passages"],
        "evaluation": {
            "positive_threshold": config.threshold,
            "hit_cutoffs": list(HIT_CUTOFFS),
            "top_retrieved": INSPECTION_TOP_K,
            "hit_rate": "for each held-out positive pair, fraction whose gold "
                        "Bible verse reaches each rank cutoff for its Blixen "
                        "passage",
            "correlation_rows": "all held-out pairs, positive and negative",
        },
        "passage_disjointness": leakage,
        "loss": "cosent" if config.cosent else "masked_contrastive",
        "training_backend": "SentenceTransformerTrainer",
        "cosent": config.cosent,
        "unsupervised_pretrain": config.unsupervised_pretrain,
        "ct_corpus": config.ct_corpus,
        "n_blixen_sentences": len(blixen_sentences),
        "supervised_contrastive": config.supervised_contrastive,
        "folds": fold_summaries,
        "models": {},
    }
    checkpoint = out_dir / "checkpoint.json"
    write_json(checkpoint, results)
    simple_results = {"config": config_dict(config), "models": {}}
    inspection_dir = ensure_dir(out_dir / "evaluation")

    for model_name in config.models:
        slug = model_slug(model_name)
        tag = run_tag(config)
        run_key = f"{slug}{tag}"
        print(f"\n--- {model_name} (CoSENTLoss) ---")
        model_checkpoint = out_dir / f"checkpoint_{slug}{tag}.json"

        # Zero-shot baseline: original checkpoint, evaluated on the same
        # passage-disjoint test rows as every fine-tuned seed.
        base = DenseRetriever(
            model_name, use_ortho=config.use_ortho,
            clean_queries=config.clean_queries, device=config.device,
            batch_size=config.encode_batch_size)
        base.model.max_seq_length = config.max_seq_length
        base_corpus = base.encode(
            [base.doc_prefix + document for document in documents])
        zero_by_fold = {}
        zero_records = []
        zero_passages = []
        for fold in folds:
            records, metrics, passages = evaluate_bws_rows(
                base, fold["test_rows"], base_corpus, corpus, gold_by_id,
                threshold=config.threshold)
            zero_by_fold[fold["fold"]] = metrics
            zero_records.extend(records)
            for passage in passages:
                passage["fold"] = fold["fold"]
            zero_passages.extend(passages)
        del base
        _free_memory(config.device)

        stage_names = []
        if config.unsupervised_pretrain:
            stage_names.append("after_ct")
        if config.cosent:
            stage_names.append("after_cosent")
        if config.supervised_contrastive:
            stage_names.append("after_contrastive")
        final_stage = stage_names[-1]

        inspection_files = {
            "zero_shot": None,
            "stages": {stage: {} for stage in stage_names},
        }
        zero_inspection_path = inspection_dir / f"{run_key}_zero_shot.json"
        write_json(zero_inspection_path, {
            "model": model_name,
            "condition": "zero_shot",
            "hit_cutoffs": list(HIT_CUTOFFS),
            "top_retrieved": INSPECTION_TOP_K,
            "passages": zero_passages,
        })
        inspection_files["zero_shot"] = str(zero_inspection_path)

        pretraining_texts = (build_pretraining_texts(
            documents, blixen_sentences, model_name, config.ct_corpus)
            if config.unsupervised_pretrain else [])
        pretraining = {
            "enabled": config.unsupervised_pretrain,
            "ct_corpus": config.ct_corpus,
            "n_seeds": config.seeds if config.unsupervised_pretrain else 0,
            "n_unique_texts": len(pretraining_texts),
            "n_bible_texts": len(documents),
            "n_blixen_sentences": len(blixen_sentences),
            "seeds": [],
        }
        pretrained_by_seed = {}
        if config.unsupervised_pretrain:
            for offset in range(config.seeds):
                seed = config.seed + offset
                checkpoint_path, metadata = pretrain_model(
                    model_name, pretraining_texts, config, seed)
                pretrained_by_seed[seed] = str(checkpoint_path)
                pretraining["seeds"].append(metadata)
                _free_memory(config.device)

        model_results = {
            "model": model_name,
            "loss": "cosent" if config.cosent else "masked_contrastive",
            "training_backend": "SentenceTransformerTrainer",
            "cosent": config.cosent,
            "pretraining": pretraining,
            "supervised_contrastive": {
                "enabled": config.supervised_contrastive,
                "epochs": config.contrastive_epochs,
                "batch_size": config.contrastive_batch_size,
                "learning_rate": config.contrastive_learning_rate,
                "scale": config.contrastive_scale,
            },
            "final_stage": final_stage,
            "stages": stage_names,
            "hit_cutoffs": list(HIT_CUTOFFS),
            "top_retrieved": INSPECTION_TOP_K,
            "positive_threshold": config.threshold,
            "passage_disjointness": leakage,
            "inspection_files": inspection_files,
            "config": config_dict(config),
            "folds": [],
        }
        out_of_fold_by_stage = {
            stage: {offset: [] for offset in range(config.seeds)}
            for stage in stage_names
        }
        out_of_fold_passages_by_stage = {
            stage: {offset: [] for offset in range(config.seeds)}
            for stage in stage_names
        }
        for fold_info in folds:
            fold = fold_info["fold"]
            train_rows = fold_info["train_rows"]
            test_rows = fold_info["test_rows"]
            train_passages = {passage_identity(row["anchor"])
                              for row in train_rows}
            test_passages = {passage_identity(row["anchor"])
                             for row in test_rows}
            if train_passages & test_passages:
                raise RuntimeError(
                    f"fold {fold}: Blixen passage leakage detected before training")
            if not train_rows:
                raise RuntimeError(f"fold {fold} has no training rows")
            if not test_rows:
                raise RuntimeError(f"fold {fold} has no test rows")

            zero_metrics = zero_by_fold[fold]
            seed_results = []
            seed_loss_logs = []
            for offset in range(config.seeds):
                seed = config.seed + offset
                supervised_base = pretrained_by_seed.get(seed, model_name)
                stage_metrics = {}
                ct_model = None
                if config.unsupervised_pretrain:
                    ct_model = SentenceTransformer(
                        supervised_base, device=config.device)
                    ct_model.max_seq_length = config.max_seq_length
                    ct_model = cast_for_amp(ct_model, config)
                    records, metrics, passages = evaluate_tuned_model(
                        ct_model, model_name, documents, test_rows, corpus,
                        gold_by_id, config)
                    stage_metrics["after_ct"] = metrics
                    out_of_fold_by_stage["after_ct"][offset].extend(records)
                    for passage in passages:
                        passage["fold"] = fold
                        passage["seed"] = seed
                        passage["stage"] = "after_ct"
                    out_of_fold_passages_by_stage["after_ct"][offset].extend(
                        passages)

                contrastive_log: dict[str, float] = {}
                contrastive_metadata = {"enabled": False}
                loss_log: dict[str, float] = {}
                model = ct_model
                if config.cosent:
                    model = train_model(
                        supervised_base, train_rows, config, seed,
                        loss_log=loss_log,
                        loss_label=f"fold {fold} seed {seed}",
                        prefix_model_name=model_name,
                        base_model=ct_model)
                    seed_loss_logs.append(loss_log)
                    records, metrics, passages = evaluate_tuned_model(
                        model, model_name, documents, test_rows, corpus,
                        gold_by_id, config)
                    stage_metrics["after_cosent"] = metrics
                    out_of_fold_by_stage["after_cosent"][offset].extend(records)
                    for passage in passages:
                        passage["fold"] = fold
                        passage["seed"] = seed
                        passage["stage"] = "after_cosent"
                    out_of_fold_passages_by_stage[
                        "after_cosent"][offset].extend(passages)
                elif model is None:
                    model = SentenceTransformer(
                        supervised_base, device=config.device)
                    model.max_seq_length = config.max_seq_length
                    model = cast_for_amp(model, config)

                final_model = model
                if config.supervised_contrastive:
                    final_model, contrastive_info = train_contrastive_model(
                        supervised_base, train_rows, corpus, gold_by_id, config,
                        seed, fold, loss_log=contrastive_log,
                        prefix_model_name=model_name, base_model=model)
                    contrastive_metadata = {
                        "enabled": True,
                        "epoch_loss": contrastive_log,
                        **contrastive_info,
                    }
                    records, metrics, passages = evaluate_tuned_model(
                        final_model, model_name, documents, test_rows, corpus,
                        gold_by_id, config)
                    stage_metrics["after_contrastive"] = metrics
                    out_of_fold_by_stage["after_contrastive"][offset].extend(
                        records)
                    for passage in passages:
                        passage["fold"] = fold
                        passage["seed"] = seed
                        passage["stage"] = "after_contrastive"
                    out_of_fold_passages_by_stage[
                        "after_contrastive"][offset].extend(passages)

                seed_results.append({
                    "seed": seed,
                    "contrastive": contrastive_metadata,
                    "stages": stage_metrics,
                    "finetuned": stage_metrics[final_stage],
                    "train_loss": loss_log,
                })
                del final_model, model
                if ct_model is not None:
                    del ct_model
                _free_memory(config.device)

            loss_keys = list(seed_loss_logs[0]) if seed_loss_logs else []
            stage_aggregates = {
                stage: aggregate_seed_metrics([
                    entry["stages"][stage] for entry in seed_results
                ])
                for stage in stage_names
            }
            aggregate = aggregate_seed_metrics(
                [entry["finetuned"] for entry in seed_results])
            model_results["folds"].append({
                "fold": fold,
                "n_train_rows": len(train_rows),
                "n_test_rows": len(test_rows),
                "n_test_passages": len(fold_info["test_passages"]),
                "n_test_positive_pairs": sum(
                    row["score"] >= config.threshold
                    for row in test_rows),
                "zero_shot": zero_metrics,
                "seeds": seed_results,
                "stage_mean_over_seeds": {
                    stage: values["mean"]
                    for stage, values in stage_aggregates.items()
                },
                "stage_std_over_seeds": {
                    stage: values["std"]
                    for stage, values in stage_aggregates.items()
                },
                "mean_over_seeds": aggregate["mean"],
                "std_over_seeds": aggregate["std"],
                "train_loss": {
                    "mean_over_seeds": {
                        key: float(np.nanmean([
                            log[key] for log in seed_loss_logs if key in log]))
                        for key in loss_keys
                    },
                    "std_over_seeds": {
                        key: float(np.nanstd([
                            log[key] for log in seed_loss_logs if key in log]))
                        for key in loss_keys
                    },
                },
            })
            results["models"][run_key] = model_results
            write_json(checkpoint, results)
            write_json(model_checkpoint, model_results)

            hit_path = [
                f"zero-shot {zero_metrics['Hit@10']:.3f}",
                *(f"{stage} {stage_aggregates[stage]['mean']['Hit@10']:.3f}"
                  for stage in stage_names),
            ]
            print(f"fold {fold}: {len(test_rows)} test pairs, "
                  f"{len(fold_info['test_passages'])} passages | Hit@10: "
                  + " -> ".join(hit_path))

        summary = summarize(model_results["folds"])
        stage_summaries = {
            stage: summarize(model_results["folds"], stage=stage)
            for stage in stage_names
        }
        model_results["summary"] = summary
        model_results["stage_summary"] = stage_summaries
        zero_pooled = metrics_from_bws_records(
            zero_records, threshold=config.threshold)
        stage_out_of_fold = {}
        for stage in stage_names:
            per_seed_oof = {}
            for offset in range(config.seeds):
                seed = config.seed + offset
                per_seed_oof[str(seed)] = metrics_from_bws_records(
                    out_of_fold_by_stage[stage][offset],
                    threshold=config.threshold)
                stage_inspection_path = (
                    inspection_dir
                    / f"{run_key}_seed{seed}_{stage}.json")
                write_json(stage_inspection_path, {
                    "model": model_name,
                    "condition": stage,
                    "seed": seed,
                    "hit_cutoffs": list(HIT_CUTOFFS),
                    "top_retrieved": INSPECTION_TOP_K,
                    "passages": out_of_fold_passages_by_stage[stage][offset],
                })
                inspection_files["stages"][stage][str(seed)] = str(
                    stage_inspection_path)
            oof_values = {
                metric: [per_seed_oof[seed][metric] for seed in per_seed_oof]
                for metric in BWS_EVAL_METRICS
            }
            stage_out_of_fold[stage] = {
                "n_pairs": zero_pooled["n_pairs"],
                "n_positive_pairs": zero_pooled["n_positive_pairs"],
                "zero_shot": zero_pooled,
                "finetuned": {
                    metric: _mean(oof_values[metric])
                    for metric in BWS_EVAL_METRICS
                },
                "finetuned_std": {
                    metric: float(np.nanstd(oof_values[metric]))
                    for metric in BWS_EVAL_METRICS
                },
                "per_seed": per_seed_oof,
            }
        model_results["stage_out_of_fold"] = stage_out_of_fold
        model_results["out_of_fold"] = stage_out_of_fold[final_stage]
        results["models"][run_key] = model_results
        write_json(out_dir / "results.json", results)
        write_json(out_dir / f"results_{slug}{tag}.json", model_results)
        simple_results["models"][run_key] = simple_report(model_results)
        write_json(out_dir / "reports_simple.json", simple_results)
        for stage in stage_names:
            print_summary(f"{slug} [{stage}]", stage_summaries[stage])
            pooled = stage_out_of_fold[stage]
            print(f"  pooled out-of-fold {stage} "
                  f"({pooled['n_pairs']} pairs, "
                  f"{pooled['n_positive_pairs']} positives): "
                  + ", ".join(
                      f"{metric} {pooled['zero_shot'][metric]:.3f} -> "
                      f"{pooled['finetuned'][metric]:.3f} "
                      f"+/- {pooled['finetuned_std'][metric]:.3f}"
                      for metric in BWS_EVAL_METRICS))

    write_json(out_dir / "results.json", results)
    write_json(out_dir / "reports_simple.json", simple_results)
    print(f"\nwrote {out_dir / 'results.json'}")
    print(f"wrote {out_dir / 'reports_simple.json'}")


if __name__ == "__main__":
    main()
