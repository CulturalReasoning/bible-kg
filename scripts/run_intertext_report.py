#!/usr/bin/env python
"""Regenerate the report for a finished intertextuality run

    python -m scripts.run_intertext_report
    python -m scripts.run_intertext_report --run-id live1
    python -m scripts.run_intertext_report --verify
    python -m scripts.run_intertext_report --coverage
    python -m scripts.run_intertext_report --coverage --min-overlap 0.5
    python -m scripts.run_intertext_report --blixen

Reads the per-task records and re-derives every number, so the report can be re-run
as often as wanted without touching the API or the protocol. Nothing here calls a
model.

--coverage measures how many of the hand-verified benchmark pairs the agent recovered.
Those pairs are `../data-annotations/benchmark.json`, outside the repository, read here
and never in a prompt; --benchmark points somewhere else if it has to. The unit is the
pair, not the row: an annotation citing a run of verses is one pair, one citing verses
that are not continuous is one pair per run. The benchmark is a floor, not the truth:
pairs the agent commits that match no benchmark pair are reported as a count, not as
errors. A pair counts as found when a committed pair cites one of its verses and the
span it commits reaches at least --min-overlap of the passage the annotator recorded --
the default, 0, is any overlap at all. The printed ladder gives the count at each
threshold from any overlap up to an identical span, so what the rule costs is visible
rather than assumed.

--blixen scores the other half of each pair: how much of the passage the annotator
recorded the agent's own Blixen text recovers. The sample is a quote at a page, so the
same words in two stories are two findings; an extraction matches when the annotated
page is among the pages its fragment covers and the texts overlap. Token-level P/R/F1
are reported macro and micro, over the matched samples and over all of them, and an
extraction matching nothing is not counted as a false positive -- the benchmark is a
floor, not the truth. tools/blixen_eval.py holds the rules.

--verify replays each transcript through the gates and compares the result with what
the record stores, and re-hashes both chunks out of the prompt text. It answers a
question no amount of reading the report can: is the stored result the one its own
transcript implies?
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.benchmark import load_benchmark, print_coverage, coverage
from tools.blixen_eval import evaluate as evaluate_blixen, print_blixen
from tools.pair_eval import evaluate as evaluate_pairs, print_pairs
from tools.intertext import (HarnessConfig, enable_utf8_stdout, model_slug,
                             write_json_atomic)
from tools.intertext_report import (aggregate, load_records, print_report,
                                    print_verification, verify_records)
from tools.paths import ANNOTATIONS, DATA


def main() -> None:
    enable_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path,
                        default=DATA / "LLM_annotations" / "intertext",
                        help="where runs are written")
    parser.add_argument("--run-id", default="run1", help="which run to report on")
    parser.add_argument("--model", default="deepseek-flash",
                        help="model whose run directory to read")
    parser.add_argument("--base-url", default=None,
                        help="only needed for a run made against another endpoint")
    parser.add_argument("--verify", action="store_true",
                        help="replay every transcript and compare with the record")
    parser.add_argument("--coverage", action="store_true",
                        help="score the run against the verified benchmark: the Bible "
                             "side of each pair, verse by verse")
    parser.add_argument("--blixen", action="store_true",
                        help="score the Blixen side of each pair against the annotated "
                             "passage, at token level")
    parser.add_argument("--pairs", action="store_true",
                        help="compare the agent's (Blixen text, verse) pairs with the "
                             "benchmark's, and write the deduplicated pairs to csv")
    parser.add_argument("--benchmark", type=Path,
                        default=ANNOTATIONS / "benchmark.json",
                        help="the verified pairs to score against")
    parser.add_argument("--min-overlap", type=float, default=0.0, metavar="SHARE",
                        help="how much of the annotated passage the agent's Blixen "
                             "span must reach to count as found; 0 (the default) means "
                             "any overlap, 1 means the whole passage")
    args = parser.parse_args()
    if not 0.0 <= args.min_overlap <= 1.0:
        parser.error("--min-overlap is a share between 0 and 1")

    config = HarnessConfig(model=args.model)
    if args.base_url:
        config = HarnessConfig(model=args.model, base_url=args.base_url)
    run_dir = args.out_dir / model_slug(config) / args.run_id
    if not run_dir.exists():
        raise SystemExit(f"no run at {run_dir}")

    records = load_records(run_dir)
    if not records:
        raise SystemExit(f"no records in {run_dir / 'tasks'}")

    stats = aggregate(run_dir)
    print_report(stats)
    if args.coverage or args.blixen or args.pairs:
        if not args.benchmark.exists():
            raise SystemExit(
                f"no benchmark at {args.benchmark}.\n"
                f"The verified pairs live outside the repository and are not always "
                f"present; put the file back, or point at it with --benchmark.")
        rows = load_benchmark(args.benchmark)
    if args.coverage:
        result = coverage(records, rows, min_overlap=args.min_overlap)
        print_coverage(result)
        _write_coverage_csv(result, run_dir / "coverage.csv")
        write_json_atomic(run_dir / "coverage.json",
                          {k: v for k, v in result.items() if k != "pairs"})
        print(f"\nwrote {run_dir / 'coverage.json'}  (the summary, without the "
              f"per-pair table)")
    if args.blixen:
        result = evaluate_blixen(records, rows)
        print_blixen(result)
        _write_blixen_csv(result, run_dir / "blixen_eval.csv")
        write_json_atomic(run_dir / "blixen_eval.json",
                          {k: v for k, v in result.items() if k != "samples"})
        print(f"\nwrote {run_dir / 'blixen_eval.csv'} and blixen_eval.json")
    if args.pairs:
        result = evaluate_pairs(records, rows)
        print_pairs(result)
        _write_pairs_csv(result, run_dir / "extracted_pairs.csv")
        write_json_atomic(run_dir / "pair_eval.json",
                          {k: v for k, v in result.items() if k != "extracted"})
        print(f"\nwrote {run_dir / 'extracted_pairs.csv'} and pair_eval.json")
    if args.verify:
        result = verify_records(records)
        print_verification(result)
        sys.exit(0 if result["ok"] else 1)


def _write_blixen_csv(result: dict, path: Path) -> Path:
    """One row per benchmark sample, so the misses can be read one by one."""
    import csv

    from tools.blixen_eval import REPORT_COLUMNS

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["samples"])
    print(f"\nwrote {path}")
    return path


def _write_pairs_csv(result: dict, path: Path) -> Path:
    """The deduplicated extracted pairs, one row each."""
    import csv

    from tools.pair_eval import REPORT_COLUMNS

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["extracted"])
    print(f"\nwrote {path}")
    return path


def _write_coverage_csv(result: dict, path: Path) -> Path:
    """One row per benchmark pair, so the misses can be read one by one."""
    import csv

    fieldnames = ["key", "prefix", "story", "book", "page", "reference", "relation",
                  "status", "best_cover", "exact", "n_citing_pairs", "quote_located",
                  "n_rows"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["pairs"])
    print(f"\nwrote {path}")
    return path


if __name__ == "__main__":
    main()
