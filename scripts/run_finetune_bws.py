#!/usr/bin/env python
"""Fine-tune sentence encoders on bws_dataset with CoSENTLoss, five-fold

    python -m scripts.run_finetune_bws
    python -m scripts.run_finetune_bws --models Qwen/Qwen3-Embedding-0.6B
    python -m scripts.run_finetune_bws --folds 5 --seeds 3 --epochs 4
    python -m scripts.run_finetune_bws --loss hybrid --contrast-weight 1.0
    python -m scripts.run_finetune_bws --loss two_stage
        --stage1-epochs 4 --stage2-epochs 2 --contrast-weight 1.0
    python -m scripts.run_finetune_bws --repro
    python -m scripts.run_finetune_bws --annotations ../data-annotations_

Each dataset row is a (Blixen passage, Bible verse, score) pair. Three training
objectives are available:

* ``--loss cosent`` (default): CoSENTLoss on the scored rows, ordering pairs
  by their BWS/benchmark score.
* ``--loss hybrid``: CoSENTLoss plus an ungraded in-batch contrastive term.
  Positive rows are the anchors; other passages' verses in the same batch are
  negatives. Verses that are known positives, benchmark siblings, corpus
  duplicates or already-annotated pairs for that passage are masked out.
  ``--contrast-weight`` sets the weight of the contrastive term.
* ``--loss two_stage``: stage 1 trains with CoSENT for ``--stage1-epochs``;
  stage 2 starts from that model and trains with the hybrid objective for
  ``--stage2-epochs``. ``--stage2-lr`` optionally overrides the stage-2
  learning rate. Stage 2 uses the seed offset ``STAGE2_SEED_OFFSET`` so its
  data order differs from stage 1.

See ``docs/finetune_bws_losses.md`` for the loss formulas and masking rules.

Evaluation uses only the manually annotated positive pairs:

* every benchmark pair (always score 1);
* agent-round pairs with score >= 0.665;
* em-round pairs with score >= 0.75.

Rows are deduplicated at load time when they share the same normalised Blixen
text and the same Bible verse(s); location is not part of the identity. A
benchmark row beats a BWS row, two BWS rows keep the higher score, and the
merged row is positive if any duplicate was positive under its own resource
threshold.

These positive pairs are split into five folds with StratifiedGroupKFold,
grouped by the prepared Blixen passage (the same text the encoder sees) and
stratified by resource (benchmark / agent / em). All positive pairs sharing a
passage are therefore held out together. The model trains on the remaining BWS
dataset rows, excluding the held-out positive pairs and any row linked to a
held-out benchmark reference. Negative BWS rows that share a held-out passage
are kept in training as hard negatives. It is evaluated only on the held-out
positives: the gold verse(s) are retrieved over the full verse corpus and
scored with tools.metrics.METRICS (P@1, R@10, MRR@10, NDCG@10), overall, per
relation band and per resource. Three seeds are trained independently per
fold; the reported fold result is the mean over the seeds, with the seed
standard deviation. Because a passage can carry references from more than one
resource, the per-resource fold counts are as close as the grouping allows,
not exact.

The zero-shot base model is scored on the same held-out positive references.

``--repro`` replaces the fold construction with the benchmark folds in
``data/fold.csv`` from the earlier paper. Each fold is evaluated on its
benchmark references; their gold verse indices and relation bands are read
from that file. Training uses the same dataset, but every row whose prepared
Blixen passage matches a held-out passage is removed, negative rows included,
so no pair of an evaluation passage remains. The annotations folder is not
read in this mode.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.paths as paths
from tools import Corpus, GoldSet
from tools.dense import DenseRetriever
from tools.gold import BANDS
from tools.metrics import METRICS, metrics_from_ranks
from tools.paths import ARTIFACTS, ROOT, ensure_dir
from tools.text import prepare_document, prepare_query

from sentence_transformers import InputExample, SentenceTransformer
try:                    # sentence-transformers >= 6
    from sentence_transformers.sentence_transformer.losses import CoSENTLoss
except ImportError:
    from sentence_transformers.losses import CoSENTLoss
from torch.utils.data import DataLoader

DEFAULT_DATA = (ROOT / "data" / "datasets" / "benchmark + agent + em"
                / "bws_dataset.csv")
DEFAULT_MODELS = ("Qwen/Qwen3-Embedding-0.6B",
                  "KennethEnevoldsen/dfm-sentence-encoder-large")
DEFAULT_OUT = ARTIFACTS / "finetune_bws"

#: benchmark folds from the previous paper's cross-validation
REPRO_FOLDS = ROOT / "data" / "fold.csv"

#: stage 2 gets a different data order from stage 1 while staying deterministic
STAGE2_SEED_OFFSET = 1000


@dataclass
class FinetuneConfig:
    data: Path
    models: list[str]
    out_dir: Path
    annotations: Path | None = None
    repro: bool = False              # use data/fold.csv instead of the grouped split
    folds: int = 5
    seeds: int = 3
    seed: int = 42
    epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 2e-5
    loss: str = "cosent"            # "cosent" | "hybrid" | "two_stage"
    contrast_weight: float = 1.0    # lambda for the contrastive term
    stage1_epochs: int = 4          # CoSENT epochs for loss="two_stage"
    stage2_epochs: int = 2          # hybrid epochs for loss="two_stage"
    stage2_learning_rate: float | None = None   # default: learning_rate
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
    """File-name suffix so the loss variants do not overwrite each other."""
    if config.loss == "cosent":
        tag = ""
    elif config.loss == "hybrid":
        tag = f"_hybrid_w{config.contrast_weight:g}"
    else:
        tag = (f"_two_stage_s{config.stage1_epochs}+{config.stage2_epochs}"
               f"_w{config.contrast_weight:g}")
        if (config.stage2_learning_rate is not None
                and config.stage2_learning_rate != config.learning_rate):
            tag += f"_s2lr{config.stage2_learning_rate:g}"
    return tag + ("_repro" if config.repro else "")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


#: a candidate verse in a BWS pair id: book code, chapter.verse, optional range
CANDIDATE = re.compile(r"^(?P<book>[a-z0-9]+?)(?P<chapter>\d+)\.(?P<verse>\d+)"
                       r"(?:-(?P<end>\d+))?$")


@dataclass(frozen=True)
class PositiveReference:
    """A gold evaluation pair: a Blixen query and its known Bible verse(s)."""
    id: str
    text: str
    gold: frozenset[int]
    band: str
    resource: str          # benchmark | em | agent



def resolve_annotations(path: Path | None) -> Path:
    """The folder with split-annotations.json, falling back to data-annotations_."""
    if path is not None:
        return path
    if (paths.ANNOTATIONS / paths.SPLIT_ANNOTATIONS).exists():
        return paths.ANNOTATIONS
    fallback = paths.ROOT.parent / "data-annotations_"
    if (fallback / paths.SPLIT_ANNOTATIONS).exists():
        return fallback
    raise FileNotFoundError(
        f"{paths.SPLIT_ANNOTATIONS} not found in {paths.ANNOTATIONS}; "
        "pass --annotations with the folder that holds it")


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


def row_is_positive(row: dict) -> bool:
    """The per-resource positive rule, before deduplication."""
    if row["score_source"] == "benchmark":
        return True
    if row["source"] == "agent_round":
        return row["score"] >= 0.665
    if row["source"] == "em_round":
        return row["score"] >= 0.75
    return False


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
                     gold_by_id: dict) -> list[dict]:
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
            positive_best = [row for row in best if row_is_positive(row)]
            chosen = sorted(positive_best or best,
                            key=lambda row: row["pair_id"])[0]
            positive = any(row_is_positive(row) for row in group)
        merged = dict(chosen)
        merged["positive"] = positive
        merged["dedup_count"] = len(group)
        deduplicated.append(merged)
    deduplicated.sort(key=lambda row: row["pair_id"])
    return deduplicated


def build_positive_references(rows: list[dict], gold_by_id: dict,
                              corpus: Corpus) -> list[PositiveReference]:
    """Positive references after deduplication.

    Benchmark rows use the GoldSet verse span and band and are emitted once
    per benchmark id: when a benchmark span is split into single-verse training
    rows, only the first split row contributes the reference. BWS positives
    use the candidate verse(s) and their relation label.
    """
    references = []
    seen_benchmark: set[str] = set()
    for row in rows:
        if not row["positive"]:
            continue
        if row["score_source"] == "benchmark":
            benchmark_id = next(iter(sorted(row["benchmark_ids"])), None)
            if benchmark_id is None:
                benchmark_id = row["pair_id"]
            reference = gold_by_id.get(benchmark_id)
            if reference is None:
                raise ValueError(f"benchmark reference {benchmark_id!r} "
                                 f"not found for {row['pair_id']}")
            if reference.id in seen_benchmark:
                continue
            seen_benchmark.add(reference.id)
            references.append(PositiveReference(
                id=reference.id, text=row["blixen_text"],
                gold=frozenset(reference.gold), band=reference.band,
                resource="benchmark"))
        else:
            band = row["relation"] if row["relation"] in BANDS else "allusion"
            references.append(PositiveReference(
                id=row["pair_id"], text=row["blixen_text"],
                gold=candidate_verse_indices(row["pair_id"], corpus),
                band=band, resource=row["bws_round"] or row["source"]))
    return references


def passage_key(text: str, config: FinetuneConfig) -> str:
    """The prepared Blixen passage used to group folds.

    This is the exact string the encoder receives as a query, so two rows with
    the same key are indistinguishable to the model.
    """
    return prepare_query(text, config.use_ortho, config.clean_queries)


def split_positive_folds(references: list[PositiveReference],
                         config: FinetuneConfig) -> list[dict]:
    """Five folds grouped by Blixen passage, stratified by resource.

    Every reference sharing a prepared passage stays in the same fold. A
    passage can carry references from more than one resource, so the
    per-resource counts are as close as the grouping allows, not exact.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    passages = [passage_key(reference.text, config)
                for reference in references]
    labels = [reference.resource for reference in references]
    # StratifiedGroupKFold mis-reads string groups; use one integer per
    # passage.
    group_ids = {passage: index for index, passage
                 in enumerate(dict.fromkeys(passages))}
    groups = [group_ids[passage] for passage in passages]
    splitter = StratifiedGroupKFold(n_splits=config.folds, shuffle=True,
                                    random_state=config.seed)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(
            splitter.split(np.zeros(len(references)), labels, groups)):
        test = [references[i] for i in test_idx]
        test_passages = {passages[i] for i in test_idx}
        train_passages = {passages[i] for i in train_idx}
        leaked = test_passages & train_passages
        if leaked:
            raise RuntimeError(f"fold {fold}: {len(leaked)} Blixen passages "
                               "appear in both train and test")
        folds.append({
            "fold": fold,
            "test": test,
            "test_ids": {reference.id for reference in test},
            "test_benchmark_ids": {
                reference.id for reference in test
                if reference.resource == "benchmark"},
            "test_passages": test_passages,
        })
    return folds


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


@dataclass
class HybridMetadata:
    """Per-row metadata for the in-batch contrastive masks."""
    row_index_by_id: dict[int, int]
    anchor_id_by_row: list[int]
    verse_index_by_row: list[int]
    positive_by_row: list[bool]
    blocked_by_anchor: list[set[int]]


def build_hybrid_metadata(rows: list[dict],
                          references: list[PositiveReference],
                          gold_by_id: dict, corpus: Corpus,
                          config: FinetuneConfig) -> HybridMetadata:
    """Per-row anchor/verse metadata and the blocked verse set per passage.

    A verse is blocked for an anchor when it is:
    * a known positive of any reference with that anchor, including benchmark
      ``sibling_gold``;
    * the verse of any dataset row with that anchor (a known graded pair);
    * a corpus duplicate of any of the above.
    Those pairs are already handled by CoSENT, or are true positives; using
    them as ungraded contrastive negatives would contradict the labels.
    """
    row_index_by_id = {id(row): index for index, row in enumerate(rows)}
    anchor_keys = [row["anchor"] for row in rows]
    anchor_order = list(dict.fromkeys(anchor_keys))
    anchor_ids = {key: index for index, key in enumerate(anchor_order)}
    anchor_id_by_row = [anchor_ids[key] for key in anchor_keys]

    verse_index_by_row = [
        row_single_verse_index(row, corpus, gold_by_id) for row in rows
    ]

    positive_by_row = [bool(row["positive"]) for row in rows]
    known_by_anchor: dict[str, set[int]] = defaultdict(set)
    positive_by_anchor: dict[str, set[int]] = defaultdict(set)
    for row, index in zip(rows, verse_index_by_row):
        known_by_anchor[row["anchor"]].add(index)
        if row["positive"]:
            positive_by_anchor[row["anchor"]].add(index)

    for reference in references:
        key = passage_key(reference.text, config)
        positive_by_anchor[key].update(reference.gold)
        known_by_anchor[key].update(reference.gold)
        if reference.resource == "benchmark":
            benchmark = gold_by_id.get(reference.id)
            if benchmark is not None:
                positive_by_anchor[key].update(benchmark.sibling_gold)
                known_by_anchor[key].update(benchmark.sibling_gold)

    blocked_by_anchor: list[set[int]] = []
    for key in anchor_order:
        blocked = set(positive_by_anchor.get(key, ()))
        blocked |= set(known_by_anchor.get(key, ()))
        if blocked:
            blocked = corpus.duplicates_of(blocked)
        blocked_by_anchor.append(blocked)

    return HybridMetadata(
        row_index_by_id=row_index_by_id,
        anchor_id_by_row=anchor_id_by_row,
        verse_index_by_row=verse_index_by_row,
        positive_by_row=positive_by_row,
        blocked_by_anchor=blocked_by_anchor,
    )


def evaluate_ranks(references: list, ranks: list[int]) -> dict:
    """Retrieval metrics overall, per relation band and per resource."""
    result = {
        "overall": {**metrics_from_ranks(ranks), "n": len(ranks)},
        "bands": {},
        "resources": {},
    }
    for band in BANDS:
        selected = [ranks[i] for i, reference in enumerate(references)
                    if reference.band == band]
        result["bands"][band] = {**metrics_from_ranks(selected),
                                 "n": len(selected)}
    for resource in sorted({reference.resource for reference in references}):
        selected = [ranks[i] for i, reference in enumerate(references)
                    if reference.resource == resource]
        result["resources"][resource] = {**metrics_from_ranks(selected),
                                         "n": len(selected)}
    return result


def amp_enabled(config: FinetuneConfig) -> bool:
    return config.use_amp and bool(config.device) and config.device.startswith("cuda")


def cast_for_amp(model: SentenceTransformer,
                 config: FinetuneConfig) -> SentenceTransformer:
    """fp16 AMP needs fp32 master weights; Qwen3 checkpoints are bf16."""
    import torch

    if (amp_enabled(config)
            and next(model.parameters()).dtype == torch.bfloat16):
        model.float()
        print("  AMP with a bf16 checkpoint: model cast to float32")
    return model


class EpochLossTracker:
    """Average the training loss over each epoch and print it once per epoch."""

    def __init__(self, batches_per_epoch: int, label: str,
                 loss_log: dict[str, float] | None = None,
                 prefix: str = ""):
        self.batches_per_epoch = max(1, batches_per_epoch)
        self.label = label
        self.loss_log = loss_log if loss_log is not None else {}
        self.prefix = prefix
        self.epoch = 0
        self.total = 0.0
        self.count = 0

    def add(self, loss: torch.Tensor) -> None:
        self.total = self.total + loss.detach()
        self.count += 1
        if self.count >= self.batches_per_epoch:
            self._record()

    def _record(self, partial: bool = False) -> None:
        self.epoch += 1
        mean = float(self.total / self.count)
        key = f"{self.prefix}epoch {self.epoch}"
        self.loss_log[key] = mean
        suffix = " (partial epoch)" if partial else ""
        print(f"  {self.label} {key}: train_loss={mean:.4f}{suffix}",
              flush=True)
        self.total = 0.0
        self.count = 0

    def finish(self) -> None:
        if self.count:
            self._record(partial=True)


class _TrackedCoSENTLoss(CoSENTLoss):
    """CoSENTLoss that reports each batch loss to an EpochLossTracker."""

    def __init__(self, model: SentenceTransformer,
                 tracker: EpochLossTracker):
        super().__init__(model)
        self.tracker = tracker

    def compute_loss_from_embeddings(self, embeddings, labels):
        loss = super().compute_loss_from_embeddings(embeddings, labels)
        self.tracker.add(loss)
        return loss


class HybridLoss:
    """Ungraded in-batch contrastive term computed on the CoSENT batch.

    Positive rows are the anchors. The other passages' verses in the batch are
    negatives, except verses that are known positives/graded pairs/duplicates
    for that anchor.
    """

    def __init__(self, metadata: HybridMetadata, scale: float = 20.0):
        self.metadata = metadata
        self.scale = scale
        self.anchor_id = torch.tensor(metadata.anchor_id_by_row,
                                      dtype=torch.long)
        self.verse_index = torch.tensor(metadata.verse_index_by_row,
                                        dtype=torch.long)
        self.positive = torch.tensor(metadata.positive_by_row,
                                     dtype=torch.bool)

    def __call__(self, anchor_embeddings: torch.Tensor,
                 verse_embeddings: torch.Tensor,
                 row_index: torch.Tensor) -> torch.Tensor:
        device = anchor_embeddings.device
        cpu_index = row_index.detach().cpu()
        anchor_ids = self.anchor_id[cpu_index].to(device)
        verse_indices = self.verse_index[cpu_index].tolist()
        positive = self.positive[cpu_index].to(device)
        anchor_id_list = anchor_ids.tolist()

        blocked_rows = []
        for anchor_id in anchor_id_list:
            blocked = self.metadata.blocked_by_anchor[anchor_id]
            blocked_rows.append([index in blocked
                                 for index in verse_indices])
        blocked = torch.tensor(blocked_rows, dtype=torch.bool, device=device)

        same_anchor = anchor_ids[:, None] == anchor_ids[None, :]
        valid = positive[:, None] & ~same_anchor & ~blocked
        valid.fill_diagonal_(False)

        anchor = F.normalize(anchor_embeddings.float(), dim=1)
        verse = F.normalize(verse_embeddings.float(), dim=1)
        scores = self.scale * (anchor @ verse.T)
        diagonal = scores.diagonal()

        masked = scores.masked_fill(~valid, float("-inf"))
        log_denominator = torch.logsumexp(
            torch.cat([diagonal.unsqueeze(1), masked], dim=1), dim=1)
        eligible = positive & valid.any(dim=1)
        if not bool(eligible.any()):
            return scores.sum() * 0.0
        losses = log_denominator - diagonal
        return (losses * eligible).sum() / eligible.sum()


class HybridCollator:
    """Tokenize the anchor/verse columns and keep the row index."""

    valid_label_columns = ("label",)

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features: list[dict]) -> dict:
        anchor = self.tokenizer(
            [feature["anchor"] for feature in features],
            padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt")
        verse = self.tokenizer(
            [feature["verse"] for feature in features],
            padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt")
        batch = {}
        for key, value in anchor.items():
            batch[f"anchor_{key}"] = value
        for key, value in verse.items():
            batch[f"verse_{key}"] = value
        batch["label"] = torch.tensor(
            [feature["label"] for feature in features], dtype=torch.float)
        batch["row_index"] = torch.tensor(
            [feature["row_index"] for feature in features], dtype=torch.long)
        return batch


def train_hybrid_model(model_name: str, train_rows: list[dict],
                       config: FinetuneConfig, seed: int,
                       hybrid_metadata: HybridMetadata,
                       base_model: SentenceTransformer | None = None,
                       loss_log: dict[str, float] | None = None,
                       loss_label: str = "", loss_prefix: str = "",
                       ) -> SentenceTransformer:
    """CoSENT on the scored rows plus an in-batch contrastive term.

    The batch, optimizer, scheduler and epochs mirror ``train_model``'s
    ``model.fit`` path. The only difference is the added contrastive term.
    ``base_model`` lets the two-stage run start from the stage-1 checkpoint.
    """
    from datasets import Dataset
    from sentence_transformers.sentence_transformer.trainer import (
        SentenceTransformerTrainer)
    from sentence_transformers.sentence_transformer.training_args import (
        BatchSamplers, SentenceTransformerTrainingArguments)
    from torch.utils.data import DataLoader

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if base_model is None:
        model = SentenceTransformer(model_name, device=config.device)
    else:
        model = base_model
    model.max_seq_length = config.max_seq_length
    model = cast_for_amp(model, config)

    examples = [{
        "anchor": row["anchor"],
        "verse": row["verse"],
        "label": row["score"],
        "row_index": hybrid_metadata.row_index_by_id[id(row)],
    } for row in train_rows]
    # Materialize the same seeded shuffle that model.fit performs before the
    # Trainer starts; the Trainer then shuffles the dataset with its own seed.
    loader = DataLoader(examples, shuffle=True, batch_size=config.batch_size,
                        collate_fn=list)
    steps = len(loader)
    materialized = [example for batch in loader for example in batch]
    dataset = Dataset.from_dict({
        "anchor": [example["anchor"] for example in materialized],
        "verse": [example["verse"] for example in materialized],
        "label": [example["label"] for example in materialized],
        "row_index": [example["row_index"] for example in materialized],
    })

    steps_per_epoch = len(dataset) // config.batch_size
    max_steps = -1
    if config.steps_per_epoch is not None and config.steps_per_epoch > 0:
        if config.epochs == 1:
            max_steps = config.steps_per_epoch
            num_train_steps = config.steps_per_epoch
        else:
            print("  steps_per_epoch is only applied with --epochs 1; "
                  "training full epochs")
            num_train_steps = steps_per_epoch * config.epochs
    else:
        num_train_steps = steps_per_epoch * config.epochs

    batches_per_epoch = ((len(dataset) + config.batch_size - 1)
                         // config.batch_size)
    if config.steps_per_epoch is not None and config.epochs == 1:
        batches_per_epoch = min(batches_per_epoch, config.steps_per_epoch)
    loss_tracker = EpochLossTracker(batches_per_epoch, loss_label, loss_log,
                                    prefix=loss_prefix)

    warmup_steps = int(0.1 * steps * config.epochs)
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    parameters = list(model.named_parameters())
    optimizer_groups = [
        {"params": [p for n, p in parameters
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in parameters
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optimizer_groups, lr=config.learning_rate)
    scheduler = model._get_scheduler(
        optimizer, scheduler="WarmupLinear", warmup_steps=warmup_steps,
        t_total=num_train_steps)

    args = SentenceTransformerTrainingArguments(
        output_dir=str(ensure_dir(config.out_dir / "trainer")),
        batch_sampler=BatchSamplers.BATCH_SAMPLER,
        per_device_train_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        max_steps=max_steps,
        seed=42,
        fp16=amp_enabled(config),
        max_grad_norm=1.0,
        disable_tqdm=True,
        save_strategy="no",
        eval_strategy="no",
        remove_unused_columns=False,
        report_to=[],
    )

    cosent = CoSENTLoss(model)
    hybrid = HybridLoss(hybrid_metadata, scale=cosent.scale)

    class HybridTrainer(SentenceTransformerTrainer):
        def __init__(self, *args, cosent_loss, hybrid_loss,
                     contrast_weight, loss_tracker, **kwargs):
            super().__init__(*args, **kwargs)
            self.cosent_loss = cosent_loss
            self.hybrid_loss = hybrid_loss
            self.contrast_weight = contrast_weight
            self.loss_tracker = loss_tracker

        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None):
            anchor_features = {key[len("anchor_"):]: value
                               for key, value in inputs.items()
                               if key.startswith("anchor_")}
            verse_features = {key[len("verse_"):]: value
                              for key, value in inputs.items()
                              if key.startswith("verse_")}
            labels = inputs["label"].float()
            row_index = inputs["row_index"].long()
            anchor_embeddings = model(anchor_features)["sentence_embedding"]
            verse_embeddings = model(verse_features)["sentence_embedding"]
            cosent_loss = self.cosent_loss.compute_loss_from_embeddings(
                [anchor_embeddings, verse_embeddings], labels)
            contrast_loss = self.hybrid_loss(
                anchor_embeddings, verse_embeddings, row_index)
            components = {
                "cosent": cosent_loss,
                "contrast": self.contrast_weight * contrast_loss,
            }
            self.track_loss_components(components)
            loss = cosent_loss + self.contrast_weight * contrast_loss
            if self.model.training:
                self.loss_tracker.add(loss)
            if return_outputs:
                return loss, {}
            return loss

    trainer = HybridTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=HybridCollator(model.tokenizer, model.max_seq_length),
        loss=cosent,
        optimizers=(optimizer, scheduler),
        cosent_loss=cosent,
        hybrid_loss=hybrid,
        contrast_weight=config.contrast_weight,
        loss_tracker=loss_tracker,
    )
    trainer.train()
    loss_tracker.finish()
    return model


def train_model(model_name: str, train_rows: list[dict],
                config: FinetuneConfig, seed: int,
                hybrid_metadata: HybridMetadata | None = None,
                loss_log: dict[str, float] | None = None,
                loss_label: str = "", loss_prefix: str = "",
                ) -> SentenceTransformer:
    if config.loss == "two_stage":
        if hybrid_metadata is None:
            raise ValueError("two-stage loss requires HybridMetadata")
        stage1 = replace(config, loss="cosent", epochs=config.stage1_epochs)
        model = train_model(model_name, train_rows, stage1, seed,
                            loss_log=loss_log, loss_label=loss_label,
                            loss_prefix="stage 1 ")
        stage2_learning_rate = (
            config.learning_rate if config.stage2_learning_rate is None
            else config.stage2_learning_rate)
        stage2 = replace(config, loss="hybrid", epochs=config.stage2_epochs,
                         learning_rate=stage2_learning_rate)
        return train_hybrid_model(
            model_name, train_rows, stage2, seed + STAGE2_SEED_OFFSET,
            hybrid_metadata, base_model=model, loss_log=loss_log,
            loss_label=loss_label, loss_prefix="stage 2 ")
    if config.loss == "hybrid":
        if hybrid_metadata is None:
            raise ValueError("hybrid loss requires HybridMetadata")
        return train_hybrid_model(model_name, train_rows, config, seed,
                                  hybrid_metadata, loss_log=loss_log,
                                  loss_label=loss_label,
                                  loss_prefix=loss_prefix)

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SentenceTransformer(model_name, device=config.device)
    model.max_seq_length = config.max_seq_length
    model = cast_for_amp(model, config)
    examples = [InputExample(texts=[row["anchor"], row["verse"]],
                             label=row["score"]) for row in train_rows]
    loader = DataLoader(examples, shuffle=True, batch_size=config.batch_size)

    steps = len(loader)
    batches_per_epoch = len(loader)
    if config.steps_per_epoch is not None:
        steps = min(steps, config.steps_per_epoch)
        if config.epochs == 1:
            batches_per_epoch = min(batches_per_epoch, config.steps_per_epoch)
    loss_tracker = EpochLossTracker(batches_per_epoch, loss_label, loss_log,
                                    prefix=loss_prefix)
    loss = _TrackedCoSENTLoss(model, loss_tracker)
    fit_kwargs = {
        "epochs": config.epochs,
        "optimizer_params": {"lr": config.learning_rate},
        "warmup_steps": int(0.1 * steps * config.epochs),
        "use_amp": amp_enabled(config),
        "show_progress_bar": False,
    }
    if config.steps_per_epoch is not None:
        fit_kwargs["steps_per_epoch"] = config.steps_per_epoch
    model.fit(train_objectives=[(loader, loss)], **fit_kwargs)
    loss_tracker.finish()
    return model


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
    """Mean and std over seeds for overall, per-band and per-resource metrics."""
    mean = {"overall": {"n": seed_metrics[0]["overall"]["n"]},
            "bands": {}, "resources": {}}
    std = {"overall": {"n": seed_metrics[0]["overall"]["n"]},
           "bands": {}, "resources": {}}
    for metric in METRICS:
        values = [entry["overall"][metric] for entry in seed_metrics]
        mean["overall"][metric] = float(np.nanmean(values))
        std["overall"][metric] = float(np.nanstd(values))
    for band in BANDS:
        mean["bands"][band] = {"n": seed_metrics[0]["bands"][band]["n"]}
        std["bands"][band] = {"n": seed_metrics[0]["bands"][band]["n"]}
        for metric in METRICS:
            values = [entry["bands"][band][metric] for entry in seed_metrics]
            mean["bands"][band][metric] = float(np.nanmean(values))
            std["bands"][band][metric] = float(np.nanstd(values))
    for resource in seed_metrics[0]["resources"]:
        mean["resources"][resource] = {
            "n": seed_metrics[0]["resources"][resource]["n"]}
        std["resources"][resource] = {
            "n": seed_metrics[0]["resources"][resource]["n"]}
        for metric in METRICS:
            values = [entry["resources"][resource][metric]
                      for entry in seed_metrics]
            mean["resources"][resource][metric] = float(np.nanmean(values))
            std["resources"][resource][metric] = float(np.nanstd(values))
    return {"mean": mean, "std": std}


def summarize(folds: list[dict]) -> dict:
    """Mean and std across folds of the per-fold seed means."""
    summary = {}
    for metric in METRICS:
        before = [fold["zero_shot"]["overall"][metric] for fold in folds]
        after = [fold["mean_over_seeds"]["overall"][metric] for fold in folds]
        seed_std = [fold["std_over_seeds"]["overall"][metric]
                    for fold in folds]
        summary[metric] = {
            "zero_shot": _mean(before),
            "finetuned": _mean(after),
            "seed_std": _mean(seed_std),
            "finetuned_std": float(np.nanstd(after)) if after else float("nan"),
        }
    return summary


def simple_report(model_results: dict) -> dict:
    """The compact evaluation report written to ``reports_simple.json``.

    It mirrors the console summary: the mean over folds of the per-fold seed
    average, the pooled out-of-fold result, and the fine-tuned means per
    relation band and per resource.
    """
    folds = model_results["folds"]
    pooled = model_results["out_of_fold"]
    bands = {
        band: {
            metric: _mean([fold["mean_over_seeds"]["bands"][band][metric]
                           for fold in folds])
            for metric in METRICS
        }
        for band in BANDS
    }
    resources = {}
    for resource in sorted({resource for fold in folds
                            for resource in fold["mean_over_seeds"]["resources"]}):
        resources[resource] = {
            metric: _mean([
                fold["mean_over_seeds"]["resources"].get(resource, {}).get(
                    metric, float("nan"))
                for fold in folds])
            for metric in METRICS
        }
    return {
        "model": model_results["model"],
        "loss": model_results["loss"],
        "n_folds": len(folds),
        "mean_over_folds": {
            metric: {
                "zero_shot": model_results["summary"][metric]["zero_shot"],
                "seed_mean": model_results["summary"][metric]["finetuned"],
                "seed_std": model_results["summary"][metric]["seed_std"],
                "fold_std": model_results["summary"][metric]["finetuned_std"],
            }
            for metric in METRICS
        },
        "out_of_fold": {
            "n_references": pooled["n_references"],
            **{
                metric: {
                    "zero_shot": pooled["zero_shot"][metric],
                    "seed_mean": pooled["finetuned"][metric],
                    "seed_std": pooled["finetuned_std"][metric],
                }
                for metric in METRICS
            },
        },
        "bands": bands,
        "resources": resources,
    }


def print_summary(slug: str, summary: dict) -> None:
    print(f"\n=== {slug} — mean over folds of the seed average ===")
    print("  {:8s} {:>9s} {:>9s} {:>9s} {:>9s}".format(
        "metric", "zero-shot", "seed mean", "seed sd", "fold sd"))
    for metric in METRICS:
        row = summary[metric]
        print(f"  {metric:8s} {row['zero_shot']:9.3f} "
              f"{row['finetuned']:9.3f} {row['seed_std']:9.3f} "
              f"{row['finetuned_std']:9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--annotations", type=Path, default=None,
                        help="folder with split-annotations.json and "
                             "relation_labeling_jaccard.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repro", action="store_true",
                        help="evaluate the benchmark folds in data/fold.csv "
                             "from the previous paper; training drops every "
                             "row of the held-out passages, negative included")
    parser.add_argument("--seeds", type=int, default=3,
                        help="independent seeds per fold; metrics are averaged "
                             "over them and their std is reported")
    parser.add_argument("--seed", type=int, default=42,
                        help="base seed for the fold split and training")
    parser.add_argument("--epochs", type=int, default=4,
                        help="epochs for the single-stage cosent/hybrid runs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--loss", choices=["cosent", "hybrid", "two_stage"],
                        default="cosent",
                        help="cosent: CoSENTLoss on the scored rows only; "
                             "hybrid: CoSENTLoss plus an ungraded in-batch "
                             "contrastive term; two_stage: CoSENT first, then "
                             "the hybrid objective")
    parser.add_argument("--contrast-weight", type=float, default=1.0,
                        help="weight of the contrastive term")
    parser.add_argument("--stage1-epochs", type=int, default=4,
                        help="CoSENT epochs for --loss two_stage")
    parser.add_argument("--stage2-epochs", type=int, default=2,
                        help="hybrid epochs for --loss two_stage")
    parser.add_argument("--stage2-lr", type=float, default=None,
                        help="stage-2 learning rate for --loss two_stage; "
                             "defaults to --lr")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--steps-per-epoch", type=int, default=None,
                        help="cap the batches per epoch (smoke tests)")
    parser.add_argument("--no-ortho", action="store_true",
                        help="skip the Danish aa orthography normalisation")
    parser.add_argument("--no-clean-queries", action="store_true",
                        help="keep dialogue delimiters and attribution")
    parser.add_argument("--no-amp", action="store_true",
                        help="disable fp16 automatic mixed precision")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    config = FinetuneConfig(
        data=args.data, models=args.models, out_dir=args.out_dir,
        annotations=args.annotations, repro=args.repro, folds=args.folds,
        seeds=args.seeds,
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, loss=args.loss,
        contrast_weight=args.contrast_weight,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage2_learning_rate=args.stage2_lr,
        max_seq_length=args.max_seq_length,
        encode_batch_size=args.encode_batch_size,
        steps_per_epoch=args.steps_per_epoch,
        use_ortho=not args.no_ortho,
        clean_queries=not args.no_clean_queries,
        use_amp=not args.no_amp,
        device=args.device,
    )
    if config.loss == "two_stage" and (config.stage1_epochs < 1
                                       or config.stage2_epochs < 1):
        parser.error("--stage1-epochs and --stage2-epochs must be >= 1")
    if config.device is None:
        import torch
        config.device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = Corpus.load()
    documents = [prepare_document(text, config.use_ortho)
                 for text in corpus.documents]

    if config.repro:
        # data/fold.csv carries the gold spans and bands, so the annotations
        # folder outside the repository is not needed.
        references = load_repro_references()
        gold_by_id = {reference.id: reference for reference in references}
    else:
        paths.ANNOTATIONS = resolve_annotations(config.annotations)
        gold = GoldSet.load(corpus)
        gold_by_id = {reference.id: reference for reference in gold}

    raw_rows = load_rows(config.data, config)
    rows = deduplicate_rows(raw_rows, corpus, gold_by_id)
    if config.repro:
        folds = split_repro_folds(references, config)
        config.folds = len(folds)
    else:
        references = build_positive_references(rows, gold_by_id, corpus)
        folds = split_positive_folds(references, config)
    hybrid_metadata = None
    if config.loss in ("hybrid", "two_stage"):
        hybrid_metadata = build_hybrid_metadata(
            rows, references, gold_by_id, corpus, config)
    out_dir = ensure_dir(config.out_dir)
    resources = Counter(reference.resource for reference in references)
    loss_label = config.loss
    if config.loss == "hybrid":
        loss_label = f"hybrid(lambda={config.contrast_weight:g})"
    elif config.loss == "two_stage":
        loss_label = (f"two_stage(stage1={config.stage1_epochs}, "
                      f"stage2={config.stage2_epochs}, "
                      f"lambda={config.contrast_weight:g})")
    print(f"{len(raw_rows)} raw rows -> {len(rows)} after deduplication; "
          f"{len(references)} positive references "
          f"({', '.join(f'{k}={v}' for k, v in sorted(resources.items()))}); "
          f"{config.folds}-fold, {config.seeds} seeds, loss={loss_label}, "
          f"device={config.device}")
    if config.repro:
        print(f"repro: benchmark folds from {REPRO_FOLDS}; every row of a "
              "held-out passage is dropped from training (negatives too)")
    print("test positives per fold: "
          + ", ".join(str(len(fold["test"])) for fold in folds))
    print("test passages per fold: "
          + ", ".join(str(len(fold["test_passages"])) for fold in folds))
    print(f"models: {', '.join(config.models)}")

    results = {
        "config": config_dict(config),
        "n_raw_rows": len(raw_rows),
        "n_rows": len(rows),
        "n_distinct_text_pairs": len({row["group"] for row in rows}),
        "n_gold_references": len(gold_by_id),
        "n_positive_references": len(references),
        "repro": config.repro,
        "repro_folds": str(REPRO_FOLDS) if config.repro else None,
        "positive_resources": dict(sorted(resources.items())),
        "loss": config.loss,
        "contrast_weight": config.contrast_weight,
        "stage1_epochs": config.stage1_epochs,
        "stage2_epochs": config.stage2_epochs,
        "stage2_learning_rate": config.stage2_learning_rate,
        "stage2_seed_offset": STAGE2_SEED_OFFSET,
        "folds": [{"n_test_references": len(fold["test"]),
                   "n_test_passages": len(fold["test_passages"]),
                   "test_resources": dict(sorted(Counter(
                       reference.resource for reference in fold["test"]).items()))}
                  for fold in folds],
        "models": {},
    }
    checkpoint = out_dir / "checkpoint.json"
    write_json(checkpoint, results)
    simple_results = {"config": config_dict(config), "models": {}}

    for model_name in config.models:
        slug = model_slug(model_name)
        tag = run_tag(config)
        run_key = f"{slug}{tag}"
        print(f"\n--- {model_name} ({config.loss}) ---")
        model_checkpoint = out_dir / f"checkpoint_{slug}{tag}.json"

        # zero-shot ranks for every positive reference
        base = DenseRetriever(model_name, use_ortho=config.use_ortho,
                              clean_queries=config.clean_queries,
                              device=config.device,
                              batch_size=config.encode_batch_size)
        base.model.max_seq_length = config.max_seq_length
        base.corpus_embeddings = base.encode(
            [base.doc_prefix + document for document in documents])
        zero_ranks = {reference.id: rank for reference, rank
                      in zip(references, base.ranks(references))}
        del base
        _free_memory(config.device)

        model_results = {"model": model_name, "loss": config.loss,
                         "contrast_weight": config.contrast_weight,
                         "stage1_epochs": config.stage1_epochs,
                         "stage2_epochs": config.stage2_epochs,
                         "stage2_learning_rate": config.stage2_learning_rate,
                         "stage2_seed_offset": STAGE2_SEED_OFFSET,
                         "repro": config.repro,
                         "repro_folds": (str(REPRO_FOLDS) if config.repro
                                         else None),
                         "config": config_dict(config), "folds": []}
        out_of_fold_by_seed = {offset: {}
                               for offset in range(config.seeds)}
        zero_out_of_fold = {}
        for fold_info in folds:
            fold = fold_info["fold"]
            test_references = fold_info["test"]
            test_ids = fold_info["test_ids"]
            test_benchmark_ids = fold_info["test_benchmark_ids"]
            test_passages = fold_info["test_passages"]
            if config.repro:
                # The previous paper's protocol: no pair of a held-out
                # passage remains in training, positive or negative.
                train_rows = [row for row in rows
                              if row["anchor"] not in test_passages
                              and row["pair_id"] not in test_ids
                              and not (row["benchmark_ids"] & test_benchmark_ids)]
            else:
                # The grouped split keeps every positive pair sharing a
                # passage in the same fold, so the id checks exclude all
                # positive rows tied to a held-out reference. The positive-only
                # anchor check also catches a positive row whose ids are not
                # linked but whose passage matches a test one. Negatives
                # sharing a test passage stay in training on purpose: they are
                # hard negatives for the held-out query.
                train_rows = [row for row in rows
                              if not (row["positive"]
                                      and row["anchor"] in test_passages)
                              and row["pair_id"] not in test_ids
                              and not (row["benchmark_ids"] & test_benchmark_ids)]
            reference_ids = [reference.id for reference in test_references]
            if not test_references:
                raise RuntimeError(f"fold {fold} has no held-out positives")
            if not train_rows:
                raise RuntimeError(f"fold {fold} has no training rows")

            zero_metrics = evaluate_ranks(
                test_references,
                [zero_ranks[ref.id] for ref in test_references])
            seed_results = []
            seed_loss_logs = []
            for offset in range(config.seeds):
                seed = config.seed + offset
                loss_log: dict[str, float] = {}
                model = train_model(model_name, train_rows, config, seed,
                                    hybrid_metadata=hybrid_metadata,
                                    loss_log=loss_log,
                                    loss_label=f"fold {fold} seed {seed}")
                seed_loss_logs.append(loss_log)
                retriever = DenseRetriever.from_model(
                    model, model_name, use_ortho=config.use_ortho,
                    clean_queries=config.clean_queries,
                    batch_size=config.encode_batch_size)
                retriever.corpus_embeddings = retriever.encode(
                    [retriever.doc_prefix + document
                     for document in documents])
                ranks = retriever.ranks(test_references)
                seed_results.append({
                    "seed": seed,
                    "finetuned": evaluate_ranks(test_references, ranks),
                    "train_loss": loss_log,
                })
                for reference_id, rank in zip(reference_ids, ranks):
                    out_of_fold_by_seed[offset].setdefault(reference_id, rank)
                del retriever, model
                _free_memory(config.device)

            loss_keys = list(seed_loss_logs[0]) if seed_loss_logs else []
            if loss_keys:
                print(f"fold {fold} train loss per epoch "
                      f"(mean over {len(seed_loss_logs)} seeds):")
                for key in loss_keys:
                    values = [log[key] for log in seed_loss_logs if key in log]
                    print(f"  {key}: {np.nanmean(values):.4f} "
                          f"± {np.nanstd(values):.4f}")

            aggregate = aggregate_seed_metrics(
                [entry["finetuned"] for entry in seed_results])
            for reference_id in reference_ids:
                zero_out_of_fold.setdefault(reference_id,
                                            zero_ranks[reference_id])
            model_results["folds"].append({
                "fold": fold,
                "n_train_pairs": len(train_rows),
                "n_test_references": len(test_references),
                "n_test_passages": len(test_passages),
                "test_resources": dict(sorted(Counter(
                    reference.resource
                    for reference in test_references).items())),
                "reference_ids": reference_ids,
                "zero_shot": zero_metrics,
                "seeds": seed_results,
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

            before = zero_metrics["overall"]["R@10"]
            after = aggregate["mean"]["overall"]["R@10"]
            print(f"fold {fold}: {len(test_references)} held-out positives | "
                  f"R@10 {before:.3f} -> {after:.3f} "
                  f"(seed sd {aggregate['std']['overall']['R@10']:.3f})")

        summary = summarize(model_results["folds"])
        model_results["summary"] = summary
        per_seed_oof = {}
        for offset in range(config.seeds):
            seed = config.seed + offset
            per_seed_oof[str(seed)] = metrics_from_ranks(
                list(out_of_fold_by_seed[offset].values()))
        oof_values = {metric: [per_seed_oof[seed][metric]
                               for seed in per_seed_oof]
                      for metric in METRICS}
        model_results["out_of_fold_ranks"] = {
            str(config.seed + offset): ranks
            for offset, ranks in out_of_fold_by_seed.items()}
        model_results["zero_shot_out_of_fold_ranks"] = zero_out_of_fold
        model_results["out_of_fold"] = {
            "zero_shot": metrics_from_ranks(list(zero_out_of_fold.values())),
            "finetuned": {metric: _mean(oof_values[metric])
                          for metric in METRICS},
            "finetuned_std": {metric: float(np.nanstd(oof_values[metric]))
                              for metric in METRICS},
            "per_seed": per_seed_oof,
            "n_references": len(zero_out_of_fold),
        }
        results["models"][run_key] = model_results
        write_json(out_dir / "results.json", results)
        write_json(out_dir / f"results_{slug}{tag}.json", model_results)
        simple_results["models"][run_key] = simple_report(model_results)
        write_json(out_dir / "reports_simple.json", simple_results)
        print_summary(slug, summary)
        pooled = model_results["out_of_fold"]
        print(f"  pooled out-of-fold ({pooled['n_references']} references, "
              f"seed average): "
              + ", ".join(f"{metric} {pooled['zero_shot'][metric]:.3f} -> "
                          f"{pooled['finetuned'][metric]:.3f} "
                          f"± {pooled['finetuned_std'][metric]:.3f}"
                          for metric in METRICS))

        print("  per band (fine-tuned, mean over folds):")
        header = "  {:12s}".format("band") + "".join(f"{m:>10s}"
                                                     for m in METRICS)
        print(header)
        for band in BANDS:
            means = {metric: _mean([fold["mean_over_seeds"]["bands"][band][metric]
                                    for fold in model_results["folds"]])
                     for metric in METRICS}
            print("  {:12s}".format(band)
                  + "".join(f"{means[metric]:10.3f}" for metric in METRICS))

        print("  per resource (fine-tuned, mean over folds):")
        print(header)
        for resource in sorted({reference.resource for reference in references}):
            means = {metric: _mean([
                fold["mean_over_seeds"]["resources"].get(resource, {})
                .get(metric, float("nan"))
                for fold in model_results["folds"]])
                for metric in METRICS}
            print("  {:12s}".format(resource)
                  + "".join(f"{means[metric]:10.3f}" for metric in METRICS))

    write_json(out_dir / "results.json", results)
    write_json(out_dir / "reports_simple.json", simple_results)
    print(f"\nwrote {out_dir / 'results.json'}")
    print(f"wrote {out_dir / 'reports_simple.json'}")


if __name__ == "__main__":
    main()
