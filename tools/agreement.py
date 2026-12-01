"""Aggregated (pair-level) inter-annotator agreement for the BWS annotation study

A round has one human annotator and one or more LLM annotators; each marks
BEST and WORST positions in tuples of four pairs. Every annotator's marks are
aggregated over the whole study into one score per pair:

    B = times the pair was marked BEST, W = times it was marked WORST,
    n = tuples the pair was shown in, score = (B - W) / n

Each LLM annotator is compared with the human - never an LLM with another LLM -
on the pairs they share: Pearson and Spearman correlation between their scores,
the mean absolute score difference, and the overlap of their top-k rankings.
Because the comparison is per pair, annotators who saw different tuples can
still be compared.

The comparison is also repeated within bins of the human pair score
(HUMAN_SCORE_BINS), so the report shows whether agreement holds across the
whole score range or only for pairs the human rated at a particular level.

A tuple with several marks in one column gives each marked pair a *full* vote
(it is a deliberate multiple choice, not a tie to be split) and still counts
once towards n; the number of such anomalous tuples is reported per annotator.
"""
from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .paths import DATA

#: Label of the single human annotator; the LLMs are labelled by their model directory
HUMAN_NAME = "human"

#: Ranking cut-offs whose overlap between two annotators is reported
TOP_K = (50, 100, 150, 200, 250)


@dataclass(frozen=True)
class ScoreBin:
    """A human-score interval used for the fine-grained agreement tables.

    `label` is the set notation shown in the report, `slug` the file-name-safe
    version of it. The bounds are compared against the human pair score
    (B - W) / n, rounded to nine decimals to absorb float noise.
    """
    label: str
    slug: str
    low: float
    high: float
    low_inclusive: bool = True
    high_inclusive: bool = True

    def contains(self, score: float) -> bool:
        if math.isnan(score):
            return False
        score = round(score, 9)
        low_ok = score >= self.low if self.low_inclusive else score > self.low
        high_ok = score <= self.high if self.high_inclusive else score < self.high
        return low_ok and high_ok


#: Bins of the human pair score (B - W) / n. Zero is grouped with the negative
#: side of the scale, leaving four non-overlapping bands.
HUMAN_SCORE_BINS = (
    ScoreBin("[-1.00, -0.50]", "neg1.00_to_neg0.50", -1.0, -0.5),
    ScoreBin("(-0.50, 0.00]", "neg0.50_to_zero", -0.5, 0.0, False, True),
    ScoreBin("(0.00, 0.50]", "zero_to_pos0.50", 0.0, 0.5, False, True),
    ScoreBin("(0.50, 1.00]", "pos0.50_to_pos1.00", 0.5, 1.0, False, True),
)


def read_annotations(path: Path) -> tuple[dict[str, dict[str, set[str]]],
                                           dict[tuple[str, str], str]]:
    """Read an annotation CSV into ({tuple_id: {"best": {positions},
    "worst": {positions}}}, {(tuple_id, position): pair_id}).

    The human sheets start with a comment line that has more fields than the
    header, so the header row is located by its first cell instead of assuming
    it is the first line of the file.
    """
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    header_idx = next(
        (i for i, row in enumerate(rows)
         if row and row[0].strip().lower() == "tuple_id"), None)
    if header_idx is None:
        raise ValueError(f"no tuple_id header row found in {path}")
    header = [cell.strip() for cell in rows[header_idx]]

    marks: dict[str, dict[str, set[str]]] = {}
    pairs: dict[tuple[str, str], str] = {}
    for row in rows[header_idx + 1:]:
        if not row or not row[0].strip():
            continue
        record = dict(zip(header, [cell.strip() for cell in row]))
        tuple_id = record.get("tuple_id", "")
        position = record.get("position", "")
        if not tuple_id or not position:
            continue
        entry = marks.setdefault(tuple_id, {"best": set(), "worst": set()})
        pairs[(tuple_id, position)] = record.get("pair_id", "")
        if record.get("BEST", "").lower() == "x":
            entry["best"].add(position)
        if record.get("WORST", "").lower() == "x":
            entry["worst"].add(position)
    return marks, pairs


def short_name(path: Path) -> str:
    """The annotator label for an LLM file: its directory name under LLM_annotations."""
    return path.parent.name


def _annotator_name(name: str) -> str:
    """Validate a label used in report rows and output file names."""
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(
            f"invalid annotator name {name!r}: use a plain name without "
            "path separators")
    return name


# ---- aggregated (pair-level) scores ---------------------------------------
#
# Each annotator's marks are aggregated over the whole study first, so two
# annotators can be compared even when they saw different tuples. For every
# pair:
#
#   B = times the pair was marked BEST,  W = times it was marked WORST,
#   n = tuples the pair was shown in
#
# A tuple with several marks in one column gives each marked pair a *full*
# vote (it is a deliberate multiple choice, not a tie to be split); n counts
# the tuple once, so extra marks never inflate the denominator.

def bws_full_counts(marks: dict[str, dict[str, set[str]]],
                    pairs: dict[tuple[str, str], str]) -> dict[str, dict[str, int]]:
    """B, W and n per pair: full votes, no splitting, n counted per tuple."""
    counts = {pair_id: {"best": 0, "worst": 0, "n": 0}
              for pair_id in set(pairs.values()) if pair_id}
    for pair_id in pairs.values():
        if pair_id:
            counts[pair_id]["n"] += 1
    for tuple_id, entry in marks.items():
        for column in ("best", "worst"):
            for position in entry[column]:
                pair_id = pairs.get((tuple_id, position), "")
                if pair_id:
                    counts[pair_id][column] += 1
    return counts


def bw_scores(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """The standardised best-worst score (B - W) / n, alongside B, W and n.

    (B - W) / n is defined for every pair that was shown at least once, unlike
    the square-root ratio sqrt(B / W), which needs a worst mark on both sides
    of a comparison and so is undefined for most pairs here.
    """
    scores = {}
    for pair_id, entry in counts.items():
        best, worst, n = entry["best"], entry["worst"], entry["n"]
        scores[pair_id] = {"best": best, "worst": worst, "n": n,
                           "score": (best - worst) / n if n else float("nan")}
    return scores


def anomaly_summary(marks: dict[str, dict[str, set[str]]]) -> dict:
    """Tuples that do not carry exactly one BEST and one WORST mark.

    A tuple is counted under every kind it shows, so two BEST marks and no
    WORST mark counts once in `multiple_best` and once in `missing_worst`.
    """
    summary = {"tuples": len(marks), "anomalous": 0, "multiple_best": 0,
               "multiple_worst": 0, "missing_best": 0, "missing_worst": 0,
               "details": []}
    for tuple_id in sorted(marks):
        entry = marks[tuple_id]
        n_best, n_worst = len(entry["best"]), len(entry["worst"])
        if n_best == 1 and n_worst == 1:
            continue
        summary["anomalous"] += 1
        if n_best > 1:
            summary["multiple_best"] += 1
        if n_worst > 1:
            summary["multiple_worst"] += 1
        if n_best == 0:
            summary["missing_best"] += 1
        if n_worst == 0:
            summary["missing_worst"] += 1
        summary["details"].append((tuple_id, n_best, n_worst))
    return summary


def _corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    """Correlation, nan when the sample is too small or one side is constant."""
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rho = pearsonr(x, y)[0] if kind == "pearson" else spearmanr(x, y)[0]
    return float(rho)


def _top_pairs(scores: dict[str, dict[str, float]], shared: list[str], k: int) -> set[str]:
    ranked = sorted(shared, key=lambda pair: (-scores[pair]["score"], pair))
    return set(ranked[:k])


def aggregate_agreement(scores1: dict[str, dict[str, float]],
                        scores2: dict[str, dict[str, float]],
                        min_n: int = 1,
                        top_k: Sequence[int] = TOP_K,
                        pairs: Iterable[str] | None = None) -> dict:
    """Compare two annotators' aggregated per-pair scores (B - W) / n.

    Correlates the scores across the pairs both annotators saw at least
    `min_n` times, and reports how far apart the two rankings are: the MAE of
    the score difference and the overlap of the top-k pairs (best-leaning by
    score). `pairs` optionally restricts the comparison to that set of pair
    ids, which is how the per-bin tables are computed.
    """
    allowed = None if pairs is None else set(pairs)
    shared = sorted(pair for pair in set(scores1) & set(scores2)
                    if scores1[pair]["n"] >= min_n and scores2[pair]["n"] >= min_n
                    and (allowed is None or pair in allowed))
    x = np.array([scores1[pair]["score"] for pair in shared])
    y = np.array([scores2[pair]["score"] for pair in shared])

    result = {
        "n_pairs": len(shared),
        "min_n": min_n,
        "pearson_score": _corr(x, y, "pearson"),
        "spearman_score": _corr(x, y, "spearman"),
        "mae": float(np.mean(np.abs(x - y))) if len(x) else float("nan"),
        "bias": float(np.mean(y - x)) if len(x) else float("nan"),
        "mean_score1": float(np.mean(x)) if len(x) else float("nan"),
        "mean_score2": float(np.mean(y)) if len(y) else float("nan"),
        "top_overlap": {},
    }
    for k in top_k:
        top1 = _top_pairs(scores1, shared, k)
        top2 = _top_pairs(scores2, shared, k)
        result["top_overlap"][k] = len(top1 & top2)
    return result


def pairs_in_bin(scores: dict[str, dict[str, float]],
                 score_bin: ScoreBin) -> set[str]:
    """The pairs whose score falls in `score_bin`."""
    return {pair for pair, entry in scores.items()
            if score_bin.contains(entry["score"])}


def _without_tuples(marks: dict[str, dict[str, set[str]]],
                    pairs: dict[tuple[str, str], str],
                    drop: set[str]) -> tuple[dict[str, dict[str, set[str]]],
                                             dict[tuple[str, str], str]]:
    """An annotator's marks and pair map with the given tuples removed."""
    return ({tuple_id: entry for tuple_id, entry in marks.items()
             if tuple_id not in drop},
            {key: pair_id for key, pair_id in pairs.items()
             if key[0] not in drop})


def _fmt(value: float, width: int = 7, precision: int = 3,
         signed: bool = False) -> str:
    """A fixed-width number, or a right-aligned 'n/a' when it is undefined."""
    if value is None or math.isnan(value):
        return f"{'n/a':>{width}s}"
    flag = "+" if signed else ""
    return f"{value:>{flag}{width}.{precision}f}"


def _csv_value(value: float) -> float | str:
    """A rounded number for a CSV cell, or an empty cell when undefined."""
    if value is None or math.isnan(value):
        return ""
    rounded = round(value, 4)
    return 0.0 if rounded == 0 else rounded


def _comparison_row(left: str, right: str, stats: dict,
                    with_top_k: bool = True) -> dict:
    """The overall or per-bin table row for one annotator comparison."""
    row = {
        "comparison": f"{left} vs {right}",
        "left": left,
        "right": right,
        "pairs": stats["n_pairs"],
        "mean_left": _csv_value(stats["mean_score1"]),
        "mean_right": _csv_value(stats["mean_score2"]),
        "bias": _csv_value(stats["bias"]),
        "mae": _csv_value(stats["mae"]),
        "pearson": _csv_value(stats["pearson_score"]),
        "spearman": _csv_value(stats["spearman_score"]),
    }
    if with_top_k:
        for k in TOP_K:
            row[f"top{k}"] = stats["top_overlap"][k]
    return row


def write_table(rows: list[dict], out_path: Path) -> Path | None:
    """Write a comparison table to CSV; nothing is written for an empty table."""
    if not rows:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


#: Line-plot series colours: the Okabe-Ito palette, validated for categorical
#: use on a light surface. Marker shapes repeat the identity so the series stay
#: distinguishable without colour vision.
PLOT_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
PLOT_MARKERS = ("o", "s", "^", "D", "v", "P")


def plot_human_vs_llm_difference(
        comparison_scores: dict[tuple[str, str],
                                tuple[dict[str, dict[str, float]],
                                      dict[str, dict[str, float]]]],
        human_name: str, out_path: Path,
        min_n: int = 1,
        reference_scores: dict[str, dict[str, float]] | None = None) -> Path | None:
    """Average human-minus-LLM score difference at each human pair score.

    One line per comparison. Each comparison uses its own human scores (after
    any prompt-example tuple exclusion), so the same human-score value can
    contain slightly different pairs per LLM. The human scores are discrete,
    so this joins one point per distinct human score; at each score the y
    value is the mean of (human score - LLM score) over the shared pairs
    there. `reference_scores` supplies the tick-label pair counts (normally
    the full human scores before exclusion). Each LLM gets a fixed colour and
    marker; the plot is skipped when matplotlib is missing or there are more
    series than the validated palette can distinguish.
    """
    comparison_scores = dict(comparison_scores)
    if not comparison_scores:
        return None
    if len(comparison_scores) > len(PLOT_COLORS):
        print(f"more than {len(PLOT_COLORS)} LLMs - skipping the difference plot "
              "(the palette holds six distinguishable series)")
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed - skipping the difference plot")
        return None

    x_values = sorted({round(entry["score"], 9)
                       for human_scores, _ in comparison_scores.values()
                       for entry in human_scores.values()})
    x_positions = {value: index for index, value in enumerate(x_values)}
    reference_scores = reference_scores or {}
    pair_counts = {value: sum(1 for entry in reference_scores.values()
                              if round(entry["score"], 9) == value)
                   for value in x_values}

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for index, ((left, right), (human_scores, llm_scores)) in enumerate(
            comparison_scores.items()):
        points = []
        for human_score in x_values:
            shared = [pair for pair in set(human_scores) & set(llm_scores)
                      if human_scores[pair]["n"] >= min_n
                      and llm_scores[pair]["n"] >= min_n
                      and round(human_scores[pair]["score"], 9) == human_score]
            if not shared:
                continue
            difference = sum(
                human_scores[pair]["score"] - llm_scores[pair]["score"]
                for pair in shared) / len(shared)
            points.append((x_positions[human_score], difference))
        if points:
            xs, ys = zip(*points)
            ax.plot(xs, ys, color=PLOT_COLORS[index],
                    marker=PLOT_MARKERS[index], linewidth=1.8, markersize=6,
                    label=right, zorder=3)

    ax.axhline(0, color="#666666", linestyle="--", linewidth=1.2,
               label="no difference", zorder=2)
    ax.set_xticks(range(len(x_values)))
    ax.set_xticklabels([f"{value:.2f}\nn={pair_counts[value]}"
                        for value in x_values], rotation=45, ha="right",
                       fontsize=8)
    ax.set_xlim(-0.5, len(x_values) - 0.5)
    ax.margins(y=0.12)
    ax.set_ylim(min(0.0, ax.get_ylim()[0]), max(0.0, ax.get_ylim()[1]))
    ax.set_xlabel("human pair score (B - W) / n", color="#191919")
    ax.set_ylabel("mean (human - LLM) score", color="#191919")
    ax.set_title("Average human - LLM score difference by human score",
                 color="#191919", pad=12)
    ax.grid(True, color="#e7e7e7", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors="#666666")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
              framealpha=0.9, edgecolor="#e7e7e7", borderaxespad=0.0)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def score_rows(scores1: dict[str, dict[str, float]],
               scores2: dict[str, dict[str, float]],
               name1: str, name2: str) -> list[dict]:
    """One row per shared pair, with both annotators' B, W, n and score."""
    rows = []
    for pair_id in sorted(set(scores1) & set(scores2)):
        left, right = scores1[pair_id], scores2[pair_id]
        rows.append({
            "pair_id": pair_id,
            f"{name1}_B": left["best"], f"{name1}_W": left["worst"],
            f"{name1}_n": left["n"], f"{name1}_score": round(left["score"], 4),
            f"{name2}_B": right["best"], f"{name2}_W": right["worst"],
            f"{name2}_n": right["n"], f"{name2}_score": round(right["score"], 4),
            "score_diff": round(right["score"] - left["score"], 4),
        })
    return rows


def run_aggregate_agreement(human: Path, llm_paths: Iterable[Path],
                            min_n: int = 1, out_dir: Path | None = None,
                            top_examples: int = 10,
                            human_name: str = HUMAN_NAME,
                            llm_names: Sequence[str] | None = None,
                            exclude_tuples: dict[str, set[str]] | None = None) -> None:
    """Aggregate every annotator's marks per pair and compare each LLM with the human.

    Compares the human with each LLM, never an LLM with another LLM. `human_name`
    and `llm_names` label the annotators in the report and the output file
    names; LLM names default to each file's parent directory (the model
    folder). One per-pair score table is written per comparison to `out_dir`,
    named `bws_pair_scores_<left>_vs_<right>.csv`. The overall comparison table
    is written to `bws_agreement_overall.csv`, one table per bin of the human
    pair score to `by_human_bin/human_score_<slug>.csv`, and a line plot of the
    average human-minus-LLM score difference at each human score to
    `bws_score_difference_by_human_score.png`.

    `exclude_tuples` optionally maps an LLM name to tuple ids dropped from that
    comparison (prompt-example contamination); the human scores are recomputed
    on the same tuples so both sides see the same pair set.
    """
    paths = list(llm_paths)
    names = (list(llm_names) if llm_names is not None
             else [short_name(path) for path in paths])
    if len(names) != len(paths):
        raise ValueError(f"got {len(paths)} LLM files but {len(names)} names")
    human_name = _annotator_name(human_name)
    names = [_annotator_name(name) for name in names]
    all_names = [human_name, *names]
    duplicates = sorted({name for name in all_names if all_names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate annotator names: {', '.join(duplicates)} - "
                         "pass distinct labels with NAME=PATH")
    # only the human is compared: each LLM against the human, never LLM vs LLM
    comparisons = [(human_name, name) for name in names]

    if out_dir is None:
        out_dir = DATA / "LLM_annotations" / "agreement"
    out_dir.mkdir(parents=True, exist_ok=True)

    annotators: dict[str, tuple[dict[str, dict[str, set[str]]],
                                dict[tuple[str, str], str]]] = {
        human_name: read_annotations(human)}
    for name, path in zip(names, paths):
        annotators[name] = read_annotations(path)

    print("mark anomalies (tuples without exactly one BEST and one WORST)")
    print("-" * 78)
    for name, (marks, _) in annotators.items():
        summary = anomaly_summary(marks)
        print(f"{name:22s} {summary['anomalous']:3d} of {summary['tuples']} tuples  "
              f"(multiple BEST {summary['multiple_best']}, multiple WORST "
              f"{summary['multiple_worst']}, missing BEST {summary['missing_best']}, "
              f"missing WORST {summary['missing_worst']})")
        for tuple_id, n_best, n_worst in summary["details"]:
            print(f"{'':22s} {tuple_id}: BEST={n_best} WORST={n_worst}")
    print("multiple marks count fully towards B and W; n counts the tuple once")

    scores = {name: bw_scores(bws_full_counts(marks, pairs))
              for name, (marks, pairs) in annotators.items()}

    excluded = exclude_tuples or {}
    comparison_scores: dict[tuple[str, str],
                           tuple[dict[str, dict[str, float]],
                                 dict[str, dict[str, float]]]] = {}
    for left, right in comparisons:
        drop = excluded.get(right, set())
        if not drop:
            comparison_scores[(left, right)] = (scores[left], scores[right])
            continue
        h_marks, h_pairs = _without_tuples(*annotators[left], drop)
        r_marks, r_pairs = _without_tuples(*annotators[right], drop)
        comparison_scores[(left, right)] = (
            bw_scores(bws_full_counts(h_marks, h_pairs)),
            bw_scores(bws_full_counts(r_marks, r_pairs)))

    shown = [scores[human_name][pair]["n"] for pair in scores[human_name]]
    print(f"\n{len(scores[human_name])} pairs, shown in {min(shown)}-{max(shown)} tuples")
    print("score = (B - W) / n, with B/W the times a pair was marked best/worst and "
          "n the tuples it was shown in")

    print(f"\nagreement of the aggregated pair scores, n >= {min_n}")
    print("-" * 78)
    header = (f"{'comparison':40s} {'pairs':>6s} {'r':>7s} {'rho':>7s} {'MAE':>7s} "
              + " ".join(f"{'top' + str(k):>7s}" for k in TOP_K))
    print(header)
    print("-" * len(header))
    comparison_stats = {}
    for left, right in comparisons:
        left_scores, right_scores = comparison_scores[(left, right)]
        stats = aggregate_agreement(left_scores, right_scores, min_n=min_n)
        comparison_stats[(left, right)] = stats
        label = f"{left} vs {right}"
        if not stats["n_pairs"]:
            print(f"{label:40s} no shared pairs")
            continue
        overlap = stats["top_overlap"]
        print(f"{label:40s} {stats['n_pairs']:>6d} {_fmt(stats['pearson_score'])} "
              f"{_fmt(stats['spearman_score'])} {_fmt(stats['mae'])} "
              + " ".join(f"{overlap[k]:>7d}" for k in TOP_K))
    print("every column is computed on the per-pair score (B - W) / n: r/rho = "
          "Pearson/Spearman between\nthe two annotators' scores, MAE = mean absolute "
          "score difference, top-k = pairs shared by\nboth top-k rankings, the pairs "
          "ranked by score (best-leaning first)")

    overall_rows = [_comparison_row(left, right, stats)
                    for (left, right), stats in comparison_stats.items()]
    overall_path = write_table(overall_rows, out_dir / "bws_agreement_overall.csv")
    if overall_path is not None:
        print(f"wrote {overall_path}")

    plot_path = plot_human_vs_llm_difference(
        comparison_scores, human_name,
        out_dir / "bws_score_difference_by_human_score.png", min_n=min_n,
        reference_scores=scores[human_name])
    if plot_path is not None:
        print(f"wrote {plot_path}")

    print(f"\nagreement of the aggregated pair scores within each human score bin, "
          f"n >= {min_n}")
    print("=" * 78)
    bin_header = (f"{'comparison':40s} {'pairs':>6s} {'mean_left':>10s} "
                  f"{'mean_right':>10s} {'bias':>7s} {'MAE':>7s} {'r':>7s} {'rho':>7s}")
    reference_scores = scores[human_name]
    bin_dir = out_dir / "by_human_bin"
    for score_bin in HUMAN_SCORE_BINS:
        bin_pairs = pairs_in_bin(reference_scores, score_bin)
        print(f"\nhuman score bin {score_bin.label}: {len(bin_pairs)} "
              "full human pairs")
        print("-" * len(bin_header))
        print(bin_header)
        print("-" * len(bin_header))
        bin_rows = []
        for left, right in comparisons:
            left_scores, right_scores = comparison_scores[(left, right)]
            stats = aggregate_agreement(left_scores, right_scores, min_n=min_n,
                                        pairs=bin_pairs)
            if not stats["n_pairs"]:
                continue
            label = f"{left} vs {right}"
            print(f"{label:40s} {stats['n_pairs']:>6d} "
                  f"{_fmt(stats['mean_score1'], 10)} "
                  f"{_fmt(stats['mean_score2'], 10)} "
                  f"{_fmt(stats['bias'], 7, 3, signed=True)} {_fmt(stats['mae'])} "
                  f"{_fmt(stats['pearson_score'])} {_fmt(stats['spearman_score'])}")
            bin_rows.append({"bin": score_bin.label,
                             **_comparison_row(left, right, stats,
                                               with_top_k=False)})
        bin_path = write_table(bin_rows, bin_dir / f"human_score_{score_bin.slug}.csv")
        if bin_path is not None:
            print(f"{'':40s} wrote {bin_path}")
    print("\nwithin a bin, every figure is computed on the per-pair score "
          "(B - W) / n of the pairs\nin that human score bin. Bin headers show "
          "full human pair counts; each row's pairs\nreflect that model's "
          "prompt-example exclusion. r/rho = Pearson/Spearman between the two\n"
          "annotators' scores, bias = mean(right - left), MAE = mean absolute "
          "score difference;\nn/a when a score is constant or the sample is too "
          "small")

    for left, right in comparisons:
        stats = comparison_stats[(left, right)]
        if not stats["n_pairs"]:
            continue
        left_scores, right_scores = comparison_scores[(left, right)]
        rows = score_rows(left_scores, right_scores, left, right)
        out_path = out_dir / f"bws_pair_scores_{left}_vs_{right}.csv"
        write_score_rows(rows, out_path)


def write_score_rows(rows: list[dict], out_path: Path) -> Path:
    """Write the per-pair score table for one annotator pair."""
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path

