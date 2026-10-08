"""Inter-annotator agreement for the BWS annotation study

One human annotator (ANNOTATIONS/bws_tuples_annotator_both.csv) and the LLM
annotators each mark one BEST and one WORST position per tuple of four pairs.
Every annotator is compared with every other: the human with each LLM, and the
LLMs with each other. Agreement is computed per pair of annotators on the
tuples where both made exactly one BEST and one WORST mark:

- Cohen's kappa on the BEST choice and on the WORST choice (4 categories each),
  plus kappa on the combined (best, worst) pair (16 categories), over the
  tuples where both annotators made exactly one BEST and one WORST mark
- the Spearman rank correlation between the two annotators' per-pair
  three-step values: 1 for pairs ranked best, -1 for pairs ranked worst,
  0 for unranked (or tied) pairs

Each pair appears in several tuples (the point of BWS); per annotator we also
count how often a pair was ranked BEST and how often WORST. Each tuple
contributes at most one best vote and one worst vote: if k pairs carry the
mark, each gets 1/k, so a tuple with all four pairs marked worst gives each of
them 0.25 of a worst vote. The score is best - worst.
"""
from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

from .paths import DATA

LABELS = ["1", "2", "3", "4"]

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


def check_single_marks(marks: dict[str, dict[str, set[str]]],
                       name: str) -> list[tuple[str, int, int]]:
    """Tuples where the annotator did not mark exactly one BEST and one WORST."""
    issues = []
    for tuple_id in sorted(marks):
        entry = marks[tuple_id]
        n_best, n_worst = len(entry["best"]), len(entry["worst"])
        if n_best != 1 or n_worst != 1:
            issues.append((tuple_id, n_best, n_worst))
    return issues


def _valid_picks(entry: dict[str, set[str]]) -> tuple[str, str] | None:
    if len(entry["best"]) != 1 or len(entry["worst"]) != 1:
        return None
    best, worst = next(iter(entry["best"])), next(iter(entry["worst"]))
    return (best, worst) if best != worst else None


def pair_agreement(marks1: dict[str, dict[str, set[str]]],
                   pairs1: dict[tuple[str, str], str],
                   marks2: dict[str, dict[str, set[str]]],
                   pairs2: dict[tuple[str, str], str]) -> dict:
    """Cohen's kappa on the per-tuple picks and Spearman on the per-pair three-step values.

    Only the tuples both annotators covered are used, so annotators who saw
    different tuple sets can still be compared (on whatever they share).
    """
    shared_ids = sorted(set(marks1) & set(marks2))

    # kappa: needs exactly one BEST and one WORST per tuple
    best1: list[str] = []
    best2: list[str] = []
    worst1: list[str] = []
    worst2: list[str] = []
    total = partial = disagree = 0
    skipped = 0
    for tuple_id in shared_ids:
        picks1 = _valid_picks(marks1[tuple_id])
        picks2 = _valid_picks(marks2[tuple_id])
        if picks1 is None or picks2 is None:   # e.g. the all-worst Q0002
            skipped += 1
            continue
        best1.append(picks1[0])
        best2.append(picks2[0])
        worst1.append(picks1[1])
        worst2.append(picks2[1])
        same = (picks1[0] == picks2[0]) + (picks1[1] == picks2[1])
        if same == 2:
            total += 1
        elif same == 1:
            partial += 1
        else:
            disagree += 1

    # Spearman over the three-step per-pair values (1 best, -1 worst, 0 unranked)
    counts1 = bws_counts(marks1, pairs1)
    counts2 = bws_counts(marks2, pairs2)
    steps1 = pair_steps(counts1)
    steps2 = pair_steps(counts2)
    shared = sorted(set(steps1) & set(steps2))
    rho, pvalue = spearmanr([steps1[pair] for pair in shared],
                            [steps2[pair] for pair in shared])

    result = {
        "n_shared_tuples": len(shared_ids),
        "n": len(best1),
        "n_skipped": skipped,
        "n_total": total,
        "n_partial": partial,
        "n_disagree": disagree,
        "n_pairs": len(shared),
        "spearman": float(rho),
        "spearman_p": float(pvalue),
    }
    if result["n"]:
        result.update({
            "kappa_best": cohen_kappa_score(best1, best2, labels=LABELS),
            "kappa_worst": cohen_kappa_score(worst1, worst2, labels=LABELS),
            "kappa_pair": cohen_kappa_score(
                [f"{b}:{w}" for b, w in zip(best1, worst1)],
                [f"{b}:{w}" for b, w in zip(best2, worst2)]),
            "agree_best": float(np.mean([a == b for a, b in zip(best1, best2)]) * 100),
            "agree_worst": float(np.mean([a == b for a, b in zip(worst1, worst2)]) * 100),
        })
    return result


def bws_counts(marks: dict[str, dict[str, set[str]]],
               pairs: dict[tuple[str, str], str]) -> dict[str, dict[str, float]]:
    """Times each pair was ranked best / worst, with tied marks split evenly.

    Every pair in the file gets an entry (a pair never marked scores 0/0).
    Each tuple contributes at most one best vote and one worst vote: if k
    pairs carry the mark, each gets 1/k, so an all-worst tuple gives each of
    its four pairs 0.25 of a worst vote.
    """
    counts = {pair_id: {"best": 0.0, "worst": 0.0}
              for pair_id in set(pairs.values()) if pair_id}
    for tuple_id, entry in marks.items():
        for column in ("best", "worst"):
            marked = entry[column]
            if not marked:
                continue
            share = 1.0 / len(marked)
            for position in marked:
                pair_id = pairs.get((tuple_id, position), "")
                if pair_id:
                    counts[pair_id][column] += share
    return counts


def pair_steps(counts: dict[str, dict[str, float]]) -> dict[str, int]:
    """The three-step per-pair value: 1 (more best than worst votes),
    -1 (more worst), 0 (unranked or tied)."""
    steps = {}
    for pair_id, entry in counts.items():
        if entry["best"] > entry["worst"]:
            steps[pair_id] = 1
        elif entry["worst"] > entry["best"]:
            steps[pair_id] = -1
        else:
            steps[pair_id] = 0
    return steps


def short_name(path: Path) -> str:
    """The annotator label for an LLM file: its directory name under LLM_annotations."""
    return path.parent.name


def _fmt(value: float, width: int = 7) -> str:
    """A correlation rounded to three decimals, or a dash when undefined."""
    return f"{value:>{width}.3f}" if np.isfinite(value) else f"{'-':>{width}}"


def run_agreement(human: Path, llm_paths: Iterable[Path]) -> None:
    """Print the multi-mark check and the pairwise agreement table.

    The single human sheet is compared with every LLM, and the LLMs with each
    other, so the table has one row per annotator pair. Annotators who do not
    share tuples (or made no single BEST/WORST pick on the shared ones) still
    get a row: kappa is then undefined and only rho, which is computed over
    the pairs they have in common, can be reported.
    """
    annotators: dict[str, tuple[dict[str, dict[str, set[str]]],
                                dict[tuple[str, str], str]]] = {
        HUMAN_NAME: read_annotations(human)}
    for path in llm_paths:
        annotators[short_name(path)] = read_annotations(path)

    print("multi-mark check (tuples without exactly one BEST and one WORST)")
    print("-" * 72)
    anomalous = False
    for name, (marks, _) in annotators.items():
        for tuple_id, _, _ in check_single_marks(marks, name):
            entry = marks[tuple_id]
            print(f"{name:22s} {tuple_id}: BEST={sorted(entry['best'])} "
                  f"WORST={sorted(entry['worst'])}")
            anomalous = True
    if not anomalous:
        print("none - every annotator made exactly one BEST and one WORST per tuple")

    print("\nagreement on shared tuples")
    print("-" * 84)
    header = (f"{'pair':34s} {'k_best':>7s} {'k_worst':>7s} {'rho':>7s} "
              f"{'tuples':>7s} {'identical':>10s} {'partial':>8s} {'disagree':>9s}")
    print(header)
    print("-" * len(header))
    for left, right in combinations(annotators, 2):
        marks1, pairs1 = annotators[left]
        marks2, pairs2 = annotators[right]
        agreement = pair_agreement(marks1, pairs1, marks2, pairs2)
        label = f"{left} vs {right}"
        print(f"{label:34s} {_fmt(agreement.get('kappa_best', float('nan')))} "
              f"{_fmt(agreement.get('kappa_worst', float('nan')))} "
              f"{_fmt(agreement['spearman'])} "
              f"{agreement['n']:>7d} {agreement['n_total']:>10d} "
              f"{agreement['n_partial']:>8d} {agreement['n_disagree']:>9d}")
    print(f"\ntuples = shared tuples where both annotators made exactly one BEST and "
          "one WORST mark, for that row's annotator pair; of those, identical = both "
          "picks match, partial = exactly one matches, disagree = neither matches "
          f"(identical + partial + disagree = tuples, for each of the "
          f"{len(list(combinations(annotators, 2)))} pairs). rho is Spearman over the "
          "per-pair three-step values, computed on shared pairs even when the two "
          "annotators share no usable tuple (kappa is then '-')")


# ---- aggregated (pair-level) scores ---------------------------------------
#
# The tuple-level analysis above asks how often two annotators make the same
# pick in the same tuple. This second view aggregates each annotator's marks
# over the whole study first, so two annotators can be compared even when they
# saw different tuples. For every pair:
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
                            top_examples: int = 10) -> None:
    """Aggregate every annotator's marks per pair and compare every pair of them.

    Compares the human with each LLM and the LLMs with each other. One
    per-pair score table is written per comparison to `out_dir`, named
    `bws_pair_scores_<left>_vs_<right>.csv`.
    """
    if out_dir is None:
        out_dir = DATA / "LLM_annotations" / "agreement"
    out_dir.mkdir(parents=True, exist_ok=True)

    annotators: dict[str, tuple[dict[str, dict[str, set[str]]],
                                dict[tuple[str, str], str]]] = {
        HUMAN_NAME: read_annotations(human)}
    for path in llm_paths:
        annotators[short_name(path)] = read_annotations(path)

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

    shown = [scores[HUMAN_NAME][pair]["n"] for pair in scores[HUMAN_NAME]]
    print(f"\n{len(scores[HUMAN_NAME])} pairs, shown in {min(shown)}-{max(shown)} tuples")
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

