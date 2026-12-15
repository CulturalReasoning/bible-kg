#!/usr/bin/env python
"""Fine-tune comparably with run_finetune's hard-negative MNRL method on BWS pairs.

All hyperparameters default to the run_finetune values in
``tools.finetune.FinetuneConfig`` (dfm-sentence-encoder-large, epochs 2,
batch size 64, mini-batch 32, lr 2e-5, 3-seed weight soup, 16 hard negatives,
BM25 band (3, 50), dense pool 60, 5 folds, seed 42).

Each deduplicated bws_dataset row with score >= ``--threshold`` is a positive
training pair (benchmark rows score 1.0, so they are included whenever the
threshold is <= 1). Rows below the threshold are not used as training
positives; hard negatives are mined from the corpus exactly as in
``tools.finetune`` (zero-shot dense top-k plus BM25 ranks).

The five folds in ``data/fold.csv`` define the evaluation, so results are
comparable with the earlier paper. For each fold, every positive row whose
prepared Blixen passage is held out by that fold is removed from training.

``reference.sibling_gold`` is the set of all threshold-positive verse indices
for the reference's prepared Blixen passage. NegativeMiner excludes those
verses and their corpus duplicates from mined hard negatives, mirroring the
commentary-entry sibling exclusion of the original ``run_finetune``.

Per fold, ``--seeds`` models are trained with CachedMultipleNegativesRankingLoss
and averaged into a weight soup, as in ``run_finetune``; the soup is evaluated
on the fold's benchmark references from ``data/fold.csv``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_finetune_bws import (
    DEFAULT_DATA, REPRO_FOLDS, deduplicate_rows, load_repro_references,
    load_rows, row_single_verse_index, split_repro_folds,
)
from tools import Corpus
from tools.dense import DenseRetriever
from tools.finetune import (
    FinetuneConfig, NegativeMiner, _by_band, _free_memory, _summarise,
    domain_pretrain, train_soup,
)
from tools.gold import BANDS
from tools.metrics import METRICS, metrics_from_ranks
from tools.paths import ARTIFACTS, ensure_dir
from tools.text import prepare_document


@dataclass(frozen=True)
class BWSReference:
    """A thresholded BWS positive pair in the shape tools.finetune expects.

    ``gold`` is the row's single positive verse. ``sibling_gold`` is every
    verse that is positive (score >= threshold) for the same prepared Blixen
    passage, so NegativeMiner never mines another positive of that query.
    """
    id: str
    passage: str
    text: str
    gold: frozenset[int]
    sibling_gold: frozenset[int]


def build_positive_references(positive_rows: list[dict], corpus: Corpus,
                              gold_by_id: dict):
    """One BWSReference per threshold-positive row, with passage siblings."""
    pairs = []
    for row in positive_rows:
        verse = row_single_verse_index(row, corpus, gold_by_id)
        pairs.append((row, verse))
    positive_by_passage: dict[str, set[int]] = defaultdict(set)
    for row, verse in pairs:
        positive_by_passage[row["anchor"]].add(verse)
    references = [
        BWSReference(
            id=row["pair_id"], passage=row["anchor"],
            text=row["blixen_text"], gold=frozenset({verse}),
            sibling_gold=frozenset(positive_by_passage[row["anchor"]]),
        )
        for row, verse in pairs
    ]
    return references, positive_by_passage


def fold_train_references(positive_rows: list[dict], ref_by_id: dict,
                          fold: dict) -> list[BWSReference]:
    """Training references for a fold: positive rows of kept passages."""
    references = []
    for row in positive_rows:
        if row["anchor"] in fold["test_passages"]:
            continue
        if row["pair_id"] in fold["test_ids"]:
            continue
        if row["benchmark_ids"] & fold["test_benchmark_ids"]:
            continue
        references.append(ref_by_id[row["pair_id"]])
    return references


def cross_validate_bws(corpus: Corpus, folds: list[dict],
                       positive_rows: list[dict],
                       positive_refs: list[BWSReference],
                       config: FinetuneConfig, threshold: float,
                       checkpoint_path: Path | None = None) -> dict:
    documents = [prepare_document(text, config.use_ortho)
                 for text in corpus.documents]
    eval_refs = [reference for fold in folds for reference in fold["test"]]
    ref_by_id = {reference.id: reference for reference in positive_refs}

    # Zero-shot ranks for the evaluation references and the dense negative
    # pool for the training references, both from the base model.
    base = DenseRetriever(config.model, use_ortho=config.use_ortho,
                          clean_queries=config.clean_queries,
                          device=config.device,
                          batch_size=config.encode_batch_size)
    base.encode_corpus(corpus.documents)
    zero_ranks, _ = base.ranks_and_top(eval_refs, k=100)
    zero_shot = {reference.id: rank for reference, rank
                 in zip(eval_refs, zero_ranks)}
    _, dense_tops = base.ranks_and_top(positive_refs, k=config.dense_pool)
    dense_pool = {reference.id: top for reference, top
                  in zip(positive_refs, dense_tops)}
    zero_summary = metrics_from_ranks(zero_ranks)
    print("  zero-shot on evaluation references: "
          + ", ".join(f"{m} {zero_summary[m]:.3f}" for m in METRICS))
    del base
    _free_memory(config.device)

    miner = NegativeMiner(corpus, config, documents)
    base_checkpoint = domain_pretrain(documents, config)

    fold_results = []
    out_of_fold, out_of_fold_top = {}, {}
    for fold_info in folds:
        fold = fold_info["fold"]
        train_refs = fold_train_references(positive_rows, ref_by_id,
                                           fold_info)
        if not train_refs:
            raise RuntimeError(f"fold {fold} has no training positives")
        test_refs = fold_info["test"]

        model = train_soup(base_checkpoint, train_refs, documents, miner,
                           dense_pool, config)
        retriever = DenseRetriever.from_model(
            model, config.model, use_ortho=config.use_ortho,
            clean_queries=config.clean_queries,
            batch_size=config.encode_batch_size)
        retriever.corpus_embeddings = retriever.encode(
            [retriever.doc_prefix + document for document in documents])
        ranks, tops = retriever.ranks_and_top(test_refs, k=100)
        zero = [zero_shot[reference.id] for reference in test_refs]
        for reference, rank, top in zip(test_refs, ranks, tops):
            out_of_fold[reference.id] = rank
            out_of_fold_top[reference.id] = top
        fold_results.append({
            "fold": fold,
            "n_train_positives": len(train_refs),
            "n_test_references": len(test_refs),
            "reference_ids": [reference.id for reference in test_refs],
            "zero_shot": _by_band(test_refs, zero),
            "finetuned": _by_band(test_refs, ranks),
            "ranks": {reference.id: rank
                      for reference, rank in zip(test_refs, ranks)},
        })
        before = fold_results[-1]["zero_shot"]["overall"]["R@10"]
        after = fold_results[-1]["finetuned"]["overall"]["R@10"]
        print(f"fold {fold}: {len(train_refs)} train positives, "
              f"{len(test_refs)} test refs | "
              f"R@10 {before:.3f} -> {after:.3f}")
        if checkpoint_path:
            checkpoint_path.write_text(json.dumps({
                "threshold": threshold,
                "folds": fold_results,
                "zero_shot_ranks": zero_shot,
                "out_of_fold_ranks": out_of_fold,
                "out_of_fold_top": out_of_fold_top,
            }, indent=1, ensure_ascii=False), encoding="utf-8")
        del retriever, model
        _free_memory(config.device)

    zero_all = metrics_from_ranks([zero_shot[reference.id]
                                   for reference in eval_refs])
    finetuned_all = metrics_from_ranks([out_of_fold[reference.id]
                                        for reference in eval_refs])
    return {
        "config": asdict(config),
        "threshold": threshold,
        "fold_source": str(REPRO_FOLDS),
        "n_positive_pairs": len(positive_rows),
        "n_positive_passages": len({row["anchor"] for row in positive_rows}),
        "n_gold_references": len(eval_refs),
        "folds": fold_results,
        "summary": _summarise(fold_results),
        "out_of_fold": {
            "n_references": len(eval_refs),
            "zero_shot": zero_all,
            "finetuned": finetuned_all,
        },
        "zero_shot_ranks": zero_shot,
        "out_of_fold_ranks": out_of_fold,
        "out_of_fold_top": out_of_fold_top,
    }


def main() -> None:
    defaults = FinetuneConfig()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="bws_dataset rows with score >= threshold are "
                             "positive training pairs (default: 0.5)")
    parser.add_argument("--model", default=defaults.model)
    parser.add_argument("--seeds", type=int, default=defaults.n_seeds,
                        help="models averaged into the weight soup per fold")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--pretrain", choices=["none", "tsdae", "simcse"],
                        default=defaults.pretrain,
                        help="unsupervised domain adaptation before the "
                             "supervised step")
    parser.add_argument("--no-ortho", action="store_true",
                        help="skip the aa->å normalisation (ablation only)")
    parser.add_argument("--no-clean-queries", action="store_true",
                        help="keep dialogue delimiters and attribution in "
                             "queries")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path,
                        default=ARTIFACTS / "finetune_comparable")
    args = parser.parse_args()

    config = FinetuneConfig(
        model=args.model, n_seeds=args.seeds, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.lr,
        pretrain=args.pretrain, use_ortho=not args.no_ortho,
        clean_queries=not args.no_clean_queries, device=args.device,
    )
    if config.device is None:
        import torch
        config.device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = Corpus.load()
    eval_references = load_repro_references()
    gold_by_id = {reference.id: reference for reference in eval_references}
    folds = split_repro_folds(eval_references, config)
    config.folds = len(folds)

    raw_rows = load_rows(args.data, config)
    rows = deduplicate_rows(raw_rows, corpus, gold_by_id)
    positive_rows = [row for row in rows if row["score"] >= args.threshold]
    if not positive_rows:
        parser.error(f"no rows with score >= {args.threshold}")
    positive_refs, _ = build_positive_references(
        positive_rows, corpus, gold_by_id)

    out_dir = ensure_dir(args.out_dir)
    print(config.describe(), "\n")
    print(f"{len(raw_rows)} raw rows -> {len(rows)} after deduplication; "
          f"threshold >= {args.threshold}: {len(positive_rows)} positive "
          f"pairs across {len({row['anchor'] for row in positive_rows})} "
          f"passages; evaluation: {len(folds)} folds from {REPRO_FOLDS}")

    results = cross_validate_bws(
        corpus, folds, positive_rows, positive_refs, config, args.threshold,
        checkpoint_path=out_dir / "cv_checkpoint.json")

    print("\n=== cross-validated ===")
    for metric in METRICS:
        row = results["summary"][metric]
        print(f"  {metric:8s} {row['zero_shot']:.3f} -> "
              f"{row['finetuned']:.3f} ± {row['finetuned_std']:.3f}  "
              f"(Δ {row['finetuned'] - row['zero_shot']:+.3f})")

    print("\n=== fine-tuned (mean over folds) ===")
    header = "  {:12s}".format("band") + "".join(f"{m:>10s}"
                                                 for m in METRICS)
    print(header)
    for band in BANDS:
        means = {metric: float(np.nanmean([
            fold["finetuned"][band][metric]
            for fold in results["folds"]]))
            for metric in METRICS}
        print("  {:12s}".format(band)
              + "".join(f"{means[metric]:10.3f}" for metric in METRICS))

    pooled = results["out_of_fold"]
    print(f"\npooled out-of-fold ({pooled['n_references']} references): "
          + ", ".join(f"{m} {pooled['zero_shot'][m]:.3f} -> "
                      f"{pooled['finetuned'][m]:.3f}" for m in METRICS))

    path = out_dir / "results.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False),
                    encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
