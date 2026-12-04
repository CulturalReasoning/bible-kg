#!/usr/bin/env python
"""Fine-tune sentence encoders on bws_dataset with CoSENTLoss, five-fold

    python -m scripts.run_finetune_bws
    python -m scripts.run_finetune_bws --models Qwen/Qwen3-Embedding-0.6B
    python -m scripts.run_finetune_bws --folds 5 --seeds 3 --epochs 4
    python -m scripts.run_finetune_bws --pretrain simcse
    python -m scripts.run_finetune_bws --annotations ../data-annotations_

Each dataset row is a (Blixen passage, Bible verse, score) pair; the encoder is
trained with CoSENTLoss to order pairs by that score. Evaluation uses only the
manually annotated positive pairs:

* every benchmark pair (always score 1);
* agent-round pairs with score >= 0.665;
* em-round pairs with score >= 0.75.

Rows are deduplicated at load time when they share the same normalised Blixen
text and the same Bible verse(s); location is not part of the identity. A
benchmark row beats a BWS row, two BWS rows keep the higher score, and the
merged row is positive if any duplicate was positive under its own resource
threshold.

These positive pairs are split into five random folds with StratifiedKFold,
stratified by resource (benchmark / agent / em). The model trains on the
remaining BWS dataset rows, excluding the held-out positive pairs and any row
linked to a held-out benchmark reference; other rows sharing a Blixen passage
are allowed to remain in training. It is evaluated only on the held-out
positives: the gold verse(s) are retrieved over the full verse corpus and
scored with tools.metrics.METRICS (P@1, R@10, MRR@10, NDCG@10), overall, per
relation band and per resource. Three seeds are trained independently per
fold; the reported fold result is the mean over the seeds, with the seed
standard deviation.

With --pretrain simcse, the encoder first undergoes unsupervised SimCSE domain
adaptation on the Bible verse corpus (the same corpus used for evaluation);
that checkpoint is then shared by all folds. --pretrain none (the default)
trains directly from the pretrained encoder. SimCSE needs dropout to make two
views: --simcse-dropout (default 0.1) sets attention dropout, which matters for
Qwen3-Embedding because its checkpoint ships with attention_dropout=0.0.

The zero-shot base model is scored on the same held-out positive references.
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
    from sentence_transformers.sentence_transformer.losses import (
        CoSENTLoss, MultipleNegativesRankingLoss)
except ImportError:
    from sentence_transformers.losses import (
        CoSENTLoss, MultipleNegativesRankingLoss)
from torch.utils.data import DataLoader

DEFAULT_DATA = (ROOT / "data" / "datasets" / "benchmark + agent + em"
                / "bws_dataset.csv")
DEFAULT_MODELS = ("Qwen/Qwen3-Embedding-0.6B",
                  "KennethEnevoldsen/dfm-sentence-encoder-large")
DEFAULT_OUT = ARTIFACTS / "finetune_bws"


@dataclass
class FinetuneConfig:
    data: Path
    models: list[str]
    out_dir: Path
    annotations: Path | None = None
    folds: int = 5
    seeds: int = 3
    seed: int = 42
    epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 2e-5
    pretrain: str = "none"          # "none" | "simcse"
    pretrain_epochs: int = 1
    simcse_batch: int = 64
    pretrain_learning_rate: float = 3e-5
    simcse_dropout: float = 0.1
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
            if row["source"] == "benchmark":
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
                # identical text pairs must stay in the same fold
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

    Location is deliberately not part of the key. A benchmark row uses its
    gold verse span; a BWS row uses the candidate verse(s) in its pair id.
    """
    if row["score_source"] == "benchmark":
        if row["source"] == "benchmark":
            benchmark_id = row["pair_id"]
        else:
            benchmark_id = next(iter(sorted(row["benchmark_ids"])), None)
        if benchmark_id in gold_by_id:
            return frozenset(gold_by_id[benchmark_id].gold)
    return candidate_verse_indices(row["pair_id"], corpus)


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

    Benchmark rows use the GoldSet verse span and band; BWS positives use the
    candidate verse(s) and their relation label.
    """
    references = []
    for row in rows:
        if not row["positive"]:
            continue
        if row["score_source"] == "benchmark":
            if row["source"] == "benchmark":
                benchmark_id = row["pair_id"]
            else:
                benchmark_id = next(iter(sorted(row["benchmark_ids"])), None)
            reference = gold_by_id.get(benchmark_id)
            if reference is None:
                raise ValueError(f"benchmark reference {benchmark_id!r} "
                                 f"not found for {row['pair_id']}")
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


def split_positive_folds(references: list[PositiveReference],
                         config: FinetuneConfig) -> list[dict]:
    """Five random folds stratified by resource."""
    from sklearn.model_selection import StratifiedKFold

    labels = [reference.resource for reference in references]
    splitter = StratifiedKFold(n_splits=config.folds, shuffle=True,
                               random_state=config.seed)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(
            splitter.split(references, labels)):
        test = [references[i] for i in test_idx]
        folds.append({
            "fold": fold,
            "test": test,
            "test_ids": {reference.id for reference in test},
            "test_benchmark_ids": {
                reference.id for reference in test
                if reference.resource == "benchmark"},
        })
    return folds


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


def domain_pretrain(documents: list[str], model_name: str, slug: str,
                    config: FinetuneConfig) -> Path:
    """SimCSE domain adaptation on the verse corpus, shared by every fold."""
    model = SentenceTransformer(model_name, device=config.device)
    model.max_seq_length = config.max_seq_length
    model = cast_for_amp(model, config)
    if config.simcse_dropout:
        # SimCSE needs two different dropout views. Qwen3-Embedding ships with
        # attention_dropout=0.0, so enable dropout on its attention modules;
        # BERT models have no "attention_dropout" attribute and keep their
        # existing dropout.
        changed = 0
        for module in model.transformers_model.modules():
            if hasattr(module, "attention_dropout"):
                module.attention_dropout = config.simcse_dropout
                changed += 1
        model.transformers_model.config.attention_dropout = config.simcse_dropout
        if changed:
            print(f"  SimCSE: attention dropout set to {config.simcse_dropout}")
    loader = DataLoader(
        [InputExample(texts=[text, text]) for text in documents],
        shuffle=True, batch_size=config.simcse_batch)
    loss = MultipleNegativesRankingLoss(model)
    steps = len(loader) * config.pretrain_epochs
    model.fit([(loader, loss)], epochs=config.pretrain_epochs,
              optimizer_params={"lr": config.pretrain_learning_rate},
              warmup_steps=int(0.1 * steps),
              use_amp=amp_enabled(config),
              show_progress_bar=False)
    path = ensure_dir(config.out_dir / "domain_pretrained" / slug)
    model.save(str(path))
    del model
    _free_memory(config.device)
    print(f"  SimCSE pretraining on {len(documents)} verses -> {path}")
    return path


def train_model(base_checkpoint: str, train_rows: list[dict],
                config: FinetuneConfig, seed: int) -> SentenceTransformer:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SentenceTransformer(base_checkpoint, device=config.device)
    model.max_seq_length = config.max_seq_length
    model = cast_for_amp(model, config)
    loss = CoSENTLoss(model)
    examples = [InputExample(texts=[row["anchor"], row["verse"]],
                             label=row["score"]) for row in train_rows]
    loader = DataLoader(examples, shuffle=True, batch_size=config.batch_size)

    steps = len(loader)
    if config.steps_per_epoch is not None:
        steps = min(steps, config.steps_per_epoch)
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
    parser.add_argument("--seeds", type=int, default=3,
                        help="independent seeds per fold; metrics are averaged "
                             "over them and their std is reported")
    parser.add_argument("--seed", type=int, default=42,
                        help="base seed for the fold split and training")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--pretrain", choices=["none", "simcse"], default="none",
                        help="unsupervised domain pretraining on the verse "
                             "corpus; SimCSE is architecture-agnostic")
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    parser.add_argument("--simcse-batch", type=int, default=64)
    parser.add_argument("--pretrain-lr", type=float, default=3e-5)
    parser.add_argument("--simcse-dropout", type=float, default=0.1,
                        help="attention dropout during SimCSE; Qwen3 ships "
                             "with 0.0 and needs this to give two views")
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
        annotations=args.annotations, folds=args.folds, seeds=args.seeds,
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, pretrain=args.pretrain,
        pretrain_epochs=args.pretrain_epochs, simcse_batch=args.simcse_batch,
        pretrain_learning_rate=args.pretrain_lr,
        simcse_dropout=args.simcse_dropout,
        max_seq_length=args.max_seq_length,
        encode_batch_size=args.encode_batch_size,
        steps_per_epoch=args.steps_per_epoch,
        use_ortho=not args.no_ortho,
        clean_queries=not args.no_clean_queries,
        use_amp=not args.no_amp,
        device=args.device,
    )
    if config.device is None:
        import torch
        config.device = "cuda" if torch.cuda.is_available() else "cpu"

    paths.ANNOTATIONS = resolve_annotations(config.annotations)
    corpus = Corpus.load()
    gold = GoldSet.load(corpus)
    gold_by_id = {reference.id: reference for reference in gold}
    documents = [prepare_document(text, config.use_ortho)
                 for text in corpus.documents]

    raw_rows = load_rows(config.data, config)
    rows = deduplicate_rows(raw_rows, corpus, gold_by_id)
    references = build_positive_references(rows, gold_by_id, corpus)
    folds = split_positive_folds(references, config)
    out_dir = ensure_dir(config.out_dir)
    resources = Counter(reference.resource for reference in references)
    print(f"{len(raw_rows)} raw rows -> {len(rows)} after deduplication; "
          f"{len(references)} positive references "
          f"({', '.join(f'{k}={v}' for k, v in sorted(resources.items()))}); "
          f"{config.folds}-fold, {config.seeds} seeds, "
          f"pretrain={config.pretrain}, device={config.device}")
    print("test positives per fold: "
          + ", ".join(str(len(fold["test"])) for fold in folds))
    print(f"models: {', '.join(config.models)}")

    results = {
        "config": config_dict(config),
        "n_raw_rows": len(raw_rows),
        "n_rows": len(rows),
        "n_distinct_text_pairs": len({row["group"] for row in rows}),
        "n_gold_references": len(gold),
        "n_positive_references": len(references),
        "positive_resources": dict(sorted(resources.items())),
        "folds": [{"n_test_references": len(fold["test"]),
                   "test_resources": dict(sorted(Counter(
                       reference.resource for reference in fold["test"]).items()))}
                  for fold in folds],
        "models": {},
    }
    checkpoint = out_dir / "checkpoint.json"
    write_json(checkpoint, results)

    for model_name in config.models:
        slug = model_slug(model_name)
        print(f"\n--- {model_name} ---")
        model_checkpoint = (out_dir
                            / f"checkpoint_{slug}_{config.pretrain}.json")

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

        base_checkpoint = model_name
        if config.pretrain == "simcse":
            base_checkpoint = str(domain_pretrain(
                documents, model_name, slug, config))

        model_results = {"model": model_name, "pretrain": config.pretrain,
                         "base_checkpoint": base_checkpoint,
                         "config": config_dict(config), "folds": []}
        out_of_fold_by_seed = {offset: {}
                               for offset in range(config.seeds)}
        zero_out_of_fold = {}
        for fold_info in folds:
            fold = fold_info["fold"]
            test_references = fold_info["test"]
            test_ids = fold_info["test_ids"]
            test_benchmark_ids = fold_info["test_benchmark_ids"]
            train_rows = [row for row in rows
                          if row["pair_id"] not in test_ids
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
            for offset in range(config.seeds):
                seed = config.seed + offset
                model = train_model(base_checkpoint, train_rows, config, seed)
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
                })
                for reference_id, rank in zip(reference_ids, ranks):
                    out_of_fold_by_seed[offset].setdefault(reference_id, rank)
                del retriever, model
                _free_memory(config.device)

            aggregate = aggregate_seed_metrics(
                [entry["finetuned"] for entry in seed_results])
            for reference_id in reference_ids:
                zero_out_of_fold.setdefault(reference_id,
                                            zero_ranks[reference_id])
            model_results["folds"].append({
                "fold": fold,
                "n_train_pairs": len(train_rows),
                "n_test_references": len(test_references),
                "test_resources": dict(sorted(Counter(
                    reference.resource
                    for reference in test_references).items())),
                "reference_ids": reference_ids,
                "zero_shot": zero_metrics,
                "seeds": seed_results,
                "mean_over_seeds": aggregate["mean"],
                "std_over_seeds": aggregate["std"],
            })
            results["models"][slug] = model_results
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
        results["models"][slug] = model_results
        write_json(out_dir / "results.json", results)
        write_json(out_dir / f"results_{slug}_{config.pretrain}.json",
                   model_results)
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
    print(f"\nwrote {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
