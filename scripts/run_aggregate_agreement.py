#!/usr/bin/env python
"""Aggregated (pair-level) agreement between the human and the LLM annotators

    python -m scripts.run_aggregate_agreement
    python -m scripts.run_aggregate_agreement --min-n 3

Where scripts.run_agreement compares the annotators tuple by tuple, this
aggregates each annotator's marks over the whole study first: for every pair,
B = times it was marked BEST, W = times it was marked WORST, n = tuples it was
shown in. Every annotator is then compared with every other - the human with
each LLM, and the LLMs with each other - on the pairs they share: Pearson and
Spearman correlation of the standardised scores (B - W) / n, the mean absolute
score difference, and how much the two top-k rankings overlap.

A tuple with several marks in one column gives each marked pair a full vote
(it is a deliberate multiple choice, not a tie to be split) and still counts
once towards n; the number of such anomalous tuples is reported per annotator.

Defaults to the human sheet in ANNOTATIONS and every LLM annotated CSV under
data/LLM_annotations; override with --human/--llm. The per-pair scores are
written to data/LLM_annotations/agreement/ as
bws_pair_scores_<left>_vs_<right>.csv unless --out-dir says otherwise.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.agreement import run_aggregate_agreement
from tools.paths import ANNOTATIONS, DATA


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--human", type=Path,
                        default=ANNOTATIONS / "bws_tuples_annotator_both.csv",
                        help="the human annotation sheet")
    parser.add_argument("--llm", nargs="*", type=Path, default=None,
                        help="LLM annotated CSVs (default: every "
                             "data/LLM_annotations/*/bws_tuples_annotated.csv)")
    parser.add_argument("--min-n", type=int, default=1,
                        help="only compare pairs shown at least this often "
                             "(default 1: every shared pair)")
    parser.add_argument("--out-dir", type=Path,
                        default=DATA / "LLM_annotations" / "agreement",
                        help="where to write the per-pair score tables")
    parser.add_argument("--top-examples", type=int, default=10,
                        help="how many of the largest disagreements to list "
                             "per comparison (default 10)")
    args = parser.parse_args()

    llm_paths = args.llm
    if llm_paths is None:
        llm_paths = sorted((DATA / "LLM_annotations").glob("*/bws_tuples_annotated.csv"))
    if not llm_paths:
        sys.exit("no LLM annotation files found - pass them with --llm")

    run_aggregate_agreement(args.human, llm_paths, min_n=args.min_n,
                            out_dir=args.out_dir, top_examples=args.top_examples)


if __name__ == "__main__":
    main()
