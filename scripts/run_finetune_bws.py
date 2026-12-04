#!/usr/bin/env python
"""Fine-tune sentence encoders on bws_dataset with CoSENTLoss, five-fold

    python -m scripts.run_finetune_bws
    python -m scripts.run_finetune_bws --models Qwen/Qwen3-Embedding-0.6B
    python -m scripts.run_finetune_bws --folds 5 --seeds 3 --epochs 4
    python -m scripts.run_finetune_bws --pretrain simcse
    python -m scripts.run_finetune_bws --annotations ../data-annotations_

Each dataset row is a (Blixen passage, Bible verse, score) pair; the encoder is
trained with CoSENTLoss to order pairs by that score. A five-fold split is made
with StratifiedGroupKFold, grouping by the exact text pair (normalised Blixen
text + Bible text), so a repeated pair is never in both train and test; the
stratification balances negative / zero / positive pairs across folds. Three
seeds are trained independently per fold; each seed is evaluated on the
held-out fold and the reported fold result is the mean over the seeds (with
the seed standard deviation).

With --pretrain simcse, the encoder first undergoes unsupervised SimCSE domain
adaptation on the Bible verse corpus (the same corpus used for evaluation);
that checkpoint is then shared by all folds. --pretrain none (the default)
trains directly from the pretrained encoder. SimCSE needs dropout to make two
views: --simcse-dropout (default 0.1) sets attention dropout, which matters for
Qwen3-Embedding because its checkpoint ships with attention_dropout=0.0.

Evaluation follows run_finetune.py: for each held-out fold, the gold
references represented by the fold's test rows are retrieved over the full
verse corpus and scored with tools.metrics.METRICS (P@1, R@10, MRR@10,
NDCG@10), overall and per relation band. The zero-shot base model is scored on
the same references.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import re
import sys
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
        required = {"pair_id", "source", "blixen_text", "bible_text", "score",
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
                "score": score,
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


def split_folds(rows: list[dict],
                config: FinetuneConfig) -> list[tuple[list, list]]:
    """Five stratified folds that never split a repeated pair."""
    from sklearn.model_selection import StratifiedGroupKFold

    labels = ["negative" if row["score"] < 0 else
              "zero" if row["score"] == 0 else "positive" for row in rows]
    # StratifiedGroupKFold mis-reads tuple groups; use one integer per group
    group_ids = {group: index for index, group
                 in enumerate(dict.fromkeys(row["group"] for row in rows))}
    groups = [group_ids[row["group"]] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=config.folds, shuffle=True,
                                    random_state=config.seed)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(
            splitter.split(rows, labels, groups)):
        train = [rows[i] for i in train_idx]
        test = [rows[i] for i in test_idx]
        leaked = ({row["group"] for row in train}
                  & {row["group"] for row in test})
        if leaked:
            raise RuntimeError(f"fold {fold}: {len(leaked)} repeated text pairs "
                               "appear in both train and test")
        folds.append((train, test))
    return folds


def evaluate_ranks(references: list, ranks: list[int]) -> dict:
    """Retrieval metrics overall and per relation band (tools.metrics)."""
    result = {
        "overall": {**metrics_from_ranks(ranks), "n": len(ranks)},
        "bands": {},
    }
    for band in BANDS:
        selected = [ranks[i] for i, reference in enumerate(references)
                    if reference.band == band]
        result["bands"][band] = {**metrics_from_ranks(selected),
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
    """Mean and std over seeds for every overall and per-band metric."""
    mean = {"overall": {"n": seed_metrics[0]["overall"]["n"]}, "bands": {}}
    std = {"overall": {"n": seed_metrics[0]["overall"]["n"]}, "bands": {}}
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

    rows = load_rows(config.data, config)
    folds = split_folds(rows, config)
    out_dir = ensure_dir(config.out_dir)
    print(f"{len(rows)} pairs, {len({r['group'] for r in rows})} distinct text "
          f"pairs, {len(gold)} gold references, {config.folds}-fold, "
          f"{config.seeds} seeds, pretrain={config.pretrain}, "
          f"device={config.device}")
    print("fold sizes: " + ", ".join(str(len(test)) for _, test in folds))
    print(f"models: {', '.join(config.models)}")

    results = {
        "config": config_dict(config),
        "n_rows": len(rows),
        "n_distinct_text_pairs": len({row["group"] for row in rows}),
        "n_gold_references": len(gold),
        "folds": [{"n_train": len(train), "n_test": len(test)}
                  for train, test in folds],
        "models": {},
    }
    checkpoint = out_dir / "checkpoint.json"
    write_json(checkpoint, results)

    for model_name in config.models:
        slug = model_slug(model_name)
        print(f"\n--- {model_name} ---")
        model_checkpoint = (out_dir
                            / f"checkpoint_{slug}_{config.pretrain}.json")

        # zero-shot ranks for every gold reference
        base = DenseRetriever(model_name, use_ortho=config.use_ortho,
                              clean_queries=config.clean_queries,
                              device=config.device,
                              batch_size=config.encode_batch_size)
        base.model.max_seq_length = config.max_seq_length
        base.corpus_embeddings = base.encode(
            [base.doc_prefix + document for document in documents])
        zero_ranks = {reference.id: rank for reference, rank
                      in zip(gold, base.ranks(list(gold)))}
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
        for fold, (train_rows, test_rows) in enumerate(folds):
            reference_ids = sorted({benchmark_id for row in test_rows
                                    for benchmark_id in row["benchmark_ids"]
                                    if benchmark_id in gold_by_id})
            references = [gold_by_id[reference_id]
                          for reference_id in reference_ids]
            if not references:
                raise RuntimeError(f"fold {fold} has no held-out gold references")

            zero_metrics = evaluate_ranks(
                references, [zero_ranks[ref.id] for ref in references])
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
                ranks = retriever.ranks(references)
                seed_results.append({
                    "seed": seed,
                    "finetuned": evaluate_ranks(references, ranks),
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
                "n_test_pairs": len(test_rows),
                "n_test_references": len(references),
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
            print(f"fold {fold}: {len(references)} held-out references | "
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

    write_json(out_dir / "results.json", results)
    print(f"\nwrote {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
