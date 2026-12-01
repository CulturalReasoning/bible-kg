#!/usr/bin/env python
"""Aggregated (pair-level) agreement between human and/or LLM annotators

    # a round produced by run_llm_bws: discover the model folders
    python -m scripts.run_aggregate_agreement --round agent_round \
        --human "data-annotations/bws_tuples_agentic_queries - agent-shared.csv"

    # an ad-hoc comparison: explicit files, optional NAME= label
    python -m scripts.run_aggregate_agreement --round useegetta \
        --human "Alexander=data-annotations/bws_tuples_agentic_queries - agent-Alexander.csv" \
        --llm "Jens=data-annotations/bws_tuples_agentic_queries - agent-Jens.csv"

A round is one blank BWS file sent out for annotation. Without --llm, the LLM
outputs are read from <out-dir>/<round>/*/bws_tuples_annotated.csv, one folder
per model, and that round folder must exist. With --llm, the given files are
compared instead: the round folder is only the destination for the report and
is created if needed, and a bare path is labelled by its file stem. --human is
required on every run; both --human and --llm accept NAME=PATH to label a file
explicitly. The human sheet is recorded in round.json for provenance. The
per-pair score tables are written to <out-dir>/<round>/agreement/ as
bws_pair_scores_<left>_vs_<right>.csv.

This aggregates each annotator's marks over the whole study first: for every
pair, B = times it was marked BEST, W = times it was marked WORST, n = tuples
it was shown in. Each LLM is then compared with the human on the pairs they
share: Pearson and Spearman correlation of the standardised scores (B - W) / n,
the mean absolute score difference, and how much the two top-k rankings overlap.
LLMs are not compared with each other.

The same comparison is reported twice: once over all shared pairs and once per
bin of the human pair score, [-1.00, -0.50], (-0.50, 0.00], (0.00, 0.50] and
(0.50, 1.00], so agreement can be read separately for pairs the human rated
negative or zero, weakly positive and strongly positive. The overall table is
written to agreement/bws_agreement_overall.csv and each bin table to
agreement/by_human_bin/human_score_<bin>.csv. A line plot of the average
human-minus-LLM difference at each distinct human score, one line per LLM with
a zero reference line, is written to
agreement/bws_score_difference_by_human_score.png.

Pairs shown in a model's prompt are excluded from its comparison: the fixed
few-shot examples (shown to every model) and, when the model folder name ends
in -jens, -alexander or -neutral, that profile's CANDIDATES examples. Any tuple
containing such a pair is dropped from that comparison, and the human scores
are recomputed on the same tuples.

A tuple with several marks in one column gives each marked pair a full vote
(it is a deliberate multiple choice, not a tie to be split) and still counts
once towards n; the number of such anomalous tuples is reported per annotator.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.agreement import (HUMAN_NAME, read_annotations,
                             run_aggregate_agreement)
from tools.paths import LLM_ANNOTATIONS
from tools.prompt_examples import model_prompt_exclusions, read_pair_details
from tools.rounds import record_human, resolve_round_dir


def parse_annotator(value: str) -> tuple[str | None, Path]:
    """Split an optional NAME= prefix from a file path."""
    name, sep, path = value.partition("=")
    if sep and name and path and Path(name).name == name and ":" not in name:
        return name, Path(path)
    return None, Path(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", dest="round_name", required=True,
                        help="round name; reads <out-dir>/<round>/ and writes "
                             "into <out-dir>/<round>/agreement/")
    parser.add_argument("--human", required=True, metavar="[NAME=]CSV",
                        help="the human annotation sheet for this round")
    parser.add_argument("--llm", nargs="*", default=None, metavar="[NAME=]CSV",
                        help="LLM annotated CSVs (default: every "
                             "<out-dir>/<round>/*/bws_tuples_annotated.csv); "
                             "a bare path is labelled by its file stem")
    parser.add_argument("--min-n", type=int, default=1,
                        help="only compare pairs shown at least this often "
                             "(default 1: every shared pair)")
    parser.add_argument("--out-dir", type=Path, default=LLM_ANNOTATIONS,
                        help="base directory containing the round folders "
                             "(default: data/LLM_annotations)")
    parser.add_argument("--top-examples", type=int, default=10,
                        help="how many of the largest disagreements to list "
                             "per comparison (default 10)")
    args = parser.parse_args()

    try:
        round_dir = resolve_round_dir(args.out_dir, args.round_name)
    except ValueError as exc:
        sys.exit(str(exc))

    if args.llm is None:
        if not round_dir.is_dir():
            sys.exit(f"round folder {round_dir} does not exist - run "
                     f"scripts.run_llm_bws --round {args.round_name} first, "
                     "or pass explicit files with --llm")
        entries = [(path.parent.name, path) for path in
                   sorted(round_dir.glob("*/bws_tuples_annotated.csv"))]
        if not entries:
            sys.exit(f"no LLM annotation files found under {round_dir} - "
                     "annotate the round first or pass them with --llm")
    else:
        entries = []
        for value in args.llm:
            name, path = parse_annotator(value)
            entries.append((name or path.stem, path))

    human_name, human_path = parse_annotator(args.human)
    human_name = human_name or HUMAN_NAME

    names = [human_name, *(name for name, _ in entries)]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        sys.exit(f"duplicate annotator names: {', '.join(duplicates)} - "
                 "pass distinct labels with NAME=PATH")

    missing = [str(path) for _, path in entries if not path.is_file()]
    if missing:
        sys.exit("LLM annotation file not found: " + ", ".join(missing))
    if not human_path.is_file():
        sys.exit(f"human annotation sheet not found: {human_path}")

    _, human_pairs = read_annotations(human_path)
    human_details = read_pair_details(human_path)
    exclusions = {}
    for name, _ in entries:
        profile, pair_ids, tuples = model_prompt_exclusions(
            name, human_pairs, human_details)
        exclusions[name] = tuples
        print(f"prompt exclusion {name}: profile={profile or 'none'}, "
              f"{len(pair_ids)} pairs, {len(tuples)} tuples")
        if pair_ids:
            print("  excluded pair ids: " + ", ".join(sorted(pair_ids)))

    record_human(round_dir, human_path, name=human_name)
    try:
        run_aggregate_agreement(human_path, [path for _, path in entries],
                                min_n=args.min_n,
                                out_dir=round_dir / "agreement",
                                top_examples=args.top_examples,
                                human_name=human_name,
                                llm_names=[name for name, _ in entries],
                                exclude_tuples=exclusions)
    except ValueError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
