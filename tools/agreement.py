"""Aggregated (pair-level) inter-annotator agreement for the BWS annotation study

A round has one human annotator and one or more LLM annotators; each marks
BEST and WORST positions in tuples of four pairs. Every annotator's marks are
aggregated over the whole study into one score per pair:

    B = times the pair was marked BEST, W = times it was marked WORST,
    n = tuples the pair was shown in, score = (B - W) / n

Every annotator is compared with every other - the human with each LLM, and the
LLMs with each other - on the pairs they share: Pearson and Spearman
correlation between their scores, the mean absolute score difference, and the
overlap of their top-k rankings. Because the comparison is per pair, annotators
who saw different tuples can still be compared.

A tuple with several marks in one column gives each marked pair a *full* vote
(it is a deliberate multiple choice, not a tie to be split) and still counts
once towards n; the number of such anomalous tuples is reported per annotator.
"""
from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .paths import DATA

#: Label of the single human annotator; the LLMs are labelled by their model directory
HUMAN_NAME = "human"

#: Ranking cut-offs whose overlap between two annotators is reported
TOP_K = (50, 100, 150, 200, 250)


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
                        top_k: Sequence[int] = TOP_K) -> dict:
    """Compare two annotators' aggregated per-pair scores (B - W) / n.

    Correlates the scores across the pairs both annotators saw at least
    `min_n` times, and reports how far apart the two rankings are: the MAE of
    the score difference and the overlap of the top-k pairs (best-leaning by
    score).
    """
    shared = sorted(pair for pair in set(scores1) & set(scores2)
                    if scores1[pair]["n"] >= min_n and scores2[pair]["n"] >= min_n)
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
                            llm_names: Sequence[str] | None = None) -> None:
    """Aggregate every annotator's marks per pair and compare every pair of them.

    Compares the human with each LLM and the LLMs with each other. `human_name`
    and `llm_names` label the annotators in the report and the output file
    names; LLM names default to each file's parent directory (the model
    folder). One per-pair score table is written per comparison to `out_dir`,
    named `bws_pair_scores_<left>_vs_<right>.csv`.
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
    for left, right in combinations(scores, 2):
        stats = aggregate_agreement(scores[left], scores[right], min_n=min_n)
        label = f"{left} vs {right}"
        if not stats["n_pairs"]:
            print(f"{label:40s} no shared pairs")
            continue
        overlap = stats["top_overlap"]
        print(f"{label:40s} {stats['n_pairs']:>6d} {stats['pearson_score']:>7.3f} "
              f"{stats['spearman_score']:>7.3f} {stats['mae']:>7.3f} "
              + " ".join(f"{overlap[k]:>7d}" for k in TOP_K))
    print("every column is computed on the per-pair score (B - W) / n: r/rho = "
          "Pearson/Spearman between\nthe two annotators' scores, MAE = mean absolute "
          "score difference, top-k = pairs shared by\nboth top-k rankings, the pairs "
          "ranked by score (best-leaning first)")

    for left, right in combinations(scores, 2):
        stats = aggregate_agreement(scores[left], scores[right], min_n=min_n)
        if not stats["n_pairs"]:
            continue
        print(f"\n{left} vs {right}: {stats['n_pairs']} shared pairs, "
              f"r = {stats['pearson_score']:.3f}, rho = {stats['spearman_score']:.3f}, "
              f"MAE = {stats['mae']:.3f}")
        print(f"{'':22s} mean score {left} {stats['mean_score1']:+.3f} vs "
              f"{right} {stats['mean_score2']:+.3f} (bias {stats['bias']:+.3f})")

        rows = score_rows(scores[left], scores[right], left, right)
        if top_examples > 0:
            ranked = sorted(rows, key=lambda row: row["score_diff"])
            for label, block in ((f"{right} below {left}", ranked[:top_examples]),
                                 (f"{right} above {left}", ranked[-top_examples:][::-1])):
                print(f"{'':22s} largest disagreements, {label} "
                      f"({right} score - {left} score)")
                for row in block:
                    print(f"{'':24s} {row['pair_id'][:60]:60s} n={row[f'{left}_n']} "
                          f"{left} {row[f'{left}_B']}/{row[f'{left}_W']} "
                          f"({row[f'{left}_score']:+.2f}) vs {right} "
                          f"{row[f'{right}_B']}/{row[f'{right}_W']} "
                          f"({row[f'{right}_score']:+.2f})")

        out_path = out_dir / f"bws_pair_scores_{left}_vs_{right}.csv"
        write_score_rows(rows, out_path)
        print(f"{'':22s} wrote {out_path}")


def write_score_rows(rows: list[dict], out_path: Path) -> Path:
    """Write the per-pair score table for one annotator pair."""
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path

