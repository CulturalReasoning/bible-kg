"""Aggregation and reporting for the intertextuality harness

Reads the per-task records written by `tools.intertext` and re-derives everything the
report shows. Nothing here calls a model, so the analysis can be re-run over frozen
records as often as needed without touching the protocol.

The headline numbers are the paper's: how many positioning calls a task takes, what
share of `add_pair` calls the gates reject and why, how much the agent writes, and how
tasks split across match / no_match / failed. Failure is reported, never folded into
an empty result.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from .chunks import Chunk
from .intertext import GATE_CATEGORIES, HARNESS_VERSION, RELATIONS, _utc_now

RULE = 72

#: columns a later adjudication pass fills in; empty here on purpose
ADJUDICATION_COLUMNS = ("valid", "note")


def load_records(run_dir: Path) -> list[dict]:
    """Every task record in a run directory, newest attempt per task."""
    records = []
    for path in sorted((run_dir / "tasks").glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            print(f"  skipping unreadable record {path.name}")
    return records


def _fmt(value: Any, width: int = 7, digits: int = 3) -> str:
    if value is None:
        return f"{'-':>{width}}"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return f"{'-':>{width}}"
        return f"{value:>{width}.{digits}f}"
    return f"{value:>{width}}"


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def _distribution(values: Sequence[int]) -> dict:
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None, "total": 0}
    return {"mean": round(_mean(values), 2), "median": _median(values),
            "min": min(values), "max": max(values), "total": sum(values)}


def aggregate(run_dir: Path, write: bool = True) -> dict:
    """Compute the run's statistics and (by default) write them beside the records."""
    records = load_records(run_dir)
    if not records:
        return {"run_dir": str(run_dir), "n_tasks": 0, "empty": True}

    outcomes = Counter(record.get("outcome") or "failed" for record in records)
    failures = Counter(record.get("failure_reason") for record in records
                       if record.get("outcome") == "failed")

    lookup_counts = [c.get("position_queries", 0) for c in _counters(records)]
    lookup_calls = [c.get("position_calls", 0) + c.get("position_batch_calls", 0)
                    for c in _counters(records)]
    rejected = [c.get("add_pair_rejected", 0) for c in _counters(records)]
    accepted = [c.get("add_pair_accepted", 0) for c in _counters(records)]
    turns = [len(record.get("turns") or []) for record in records]
    output = [(record.get("usage") or {}).get("completion_tokens", 0)
              for record in records]

    calls = sum(accepted) + sum(rejected)
    by_category = {name: sum(c.get(f"rej_{name}", 0) for c in _counters(records))
                   for name in GATE_CATEGORIES}
    sub = {name: sum(c.get(name, 0) for c in _counters(records))
           for name in ("rej_range", "rej_verse_span", "rej_verbatim_a",
                        "rej_verbatim_b", "rej_too_short")}
    near_miss = {name[len("near_miss_"):]: sum(c.get(name, 0) for c in _counters(records))
                 for name in _counter_names(records, "near_miss_")}
    zero = sum(c.get("position_zero_match", 0) for c in _counters(records))
    queries = sum(lookup_counts)

    committed = [pair for record in records for pair in record.get("committed") or []]
    relations = Counter(pair.get("relation") for pair in committed)
    grounded_both = sum(1 for pair in committed
                        if pair.get("a_grounded_in_tool") and pair.get("b_grounded_in_tool"))

    prompt_total = sum((record.get("usage") or {}).get("prompt_tokens", 0)
                       for record in records)
    cache_hit = sum((record.get("usage") or {}).get("prompt_cache_hit_tokens", 0)
                    for record in records)
    cache_miss = sum((record.get("usage") or {}).get("prompt_cache_miss_tokens", 0)
                     for record in records)

    stats = {
        "run_dir": str(run_dir), "generated_utc": _utc_now(),
        "harness_version": HARNESS_VERSION, "n_tasks": len(records),
        "outcomes": {name: outcomes.get(name, 0)
                     for name in ("match", "no_match", "failed")},
        "failure_reasons": dict(sorted(failures.items())),
        "lookups_per_task": {"queries": _distribution(lookup_counts),
                            "invocations": _distribution(lookup_calls)},
        "lookups": {"queries_total": queries, "zero_match": zero,
                    "zero_match_share": round(zero / queries, 3) if queries else None},
        "gates": {"add_pair_calls": calls, "accepted": sum(accepted),
                  "rejected": sum(rejected),
                  "rejection_rate": round(sum(rejected) / calls, 3) if calls else None,
                  "by_category": by_category, "sub": sub, "near_miss": near_miss},
        "turns": _distribution(turns),
        "output_tokens": _distribution(output),
        "prompt_tokens": {"total": prompt_total, "cache_hit": cache_hit,
                          "cache_miss": cache_miss,
                          "hit_share": (round(cache_hit / (cache_hit + cache_miss), 3)
                                        if (cache_hit + cache_miss) else None)},
        "committed": {"total": len(committed), "per_task": _distribution(
                          [len(record.get("committed") or []) for record in records]),
                      "relations": {name: relations.get(name, 0) for name in RELATIONS},
                      "grounded_in_both_lookups": grounded_both,
                      "rejected_contract": sum(
                          c.get("submit_rejected_contract", 0) for c in _counters(records))},
        "guards": {"stop_guard": sum(c.get("stop_guard_injections", 0)
                                     for c in _counters(records)),
                   "repeat_guard": sum(c.get("repeat_guard_injections", 0)
                                       for c in _counters(records)),
                   "budget_notice": sum(c.get("budget_notice", 0)
                                        for c in _counters(records))},
        "models": sorted({record.get("model_resolved") or record.get("model_requested")
                          for record in records}),
        "rows": _rows(records),
    }
    if write:
        from .intertext import write_json_atomic
        write_json_atomic(run_dir / "run_stats.json", stats)
        write_committed_csv(stats["rows"], run_dir / "committed.csv")
    return stats


def _counters(records: Iterable[dict]) -> list[dict]:
    return [record.get("counters") or {} for record in records]


def _counter_names(records: Iterable[dict], prefix: str) -> list[str]:
    names: set[str] = set()
    for counters in _counters(records):
        names.update(name for name in counters if name.startswith(prefix))
    return sorted(names)


def _rows(records: Iterable[dict]) -> list[dict]:
    """One row per committed pair: the export a later adjudication pass consumes."""
    rows = []
    for record in records:
        for pair in record.get("committed") or []:
            rows.append({
                "task_id": record.get("task_id"), "task": record.get("name"),
                "pair_id": pair.get("pair_id"), "relation": pair.get("relation"),
                "a_start": pair.get("a_start"), "a_end": pair.get("a_end"),
                "a_text": pair.get("a_text"), "a_refs": "; ".join(pair.get("a_refs") or []),
                "b_start": pair.get("b_start"), "b_end": pair.get("b_end"),
                "b_text": pair.get("b_text"), "b_refs": "; ".join(pair.get("b_refs") or []),
                "a_grounded_in_tool": pair.get("a_grounded_in_tool"),
                "b_grounded_in_tool": pair.get("b_grounded_in_tool"),
                "model": record.get("model_resolved") or record.get("model_requested"),
                **{column: "" for column in ADJUDICATION_COLUMNS},
            })
    return rows


def write_committed_csv(rows: Sequence[dict], path: Path) -> Path:
    """The committed pairs as a CSV: both fragments, both spans, both verse refs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["task_id", "task", "pair_id", "relation",
                  "a_start", "a_end", "a_text", "a_refs",
                  "b_start", "b_end", "b_text", "b_refs",
                  "a_grounded_in_tool", "b_grounded_in_tool", "model",
                  *ADJUDICATION_COLUMNS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _chunk_from(meta: dict, text: str) -> Chunk:
    from .chunks import sha256_text
    if sha256_text(text) != meta.get("sha256"):
        raise ValueError(f"{meta.get('id')}: the prompt text does not hash to the "
                         f"sha256 the record claims")
    return Chunk(id=meta["id"], kind=meta["kind"], text=text, starts=(0,),
                 refs=(meta["id"],), builder=meta["builder"], sha256=meta["sha256"],
                 corpus_sha256=meta.get("corpus_sha256"))


def chunks_from_record(record: dict) -> tuple[Chunk, Chunk]:
    """Rebuild both chunks out of the transcript, checked against the record.

    The prompt carries each chunk verbatim, so a record is self-contained: no corpus,
    no spec, no re-run. The stored sha256 is what makes that safe rather than hopeful
    -- if the text recovered from the transcript no longer hashes to what the record
    claims, the record has been edited and every offset in it is suspect.
    """
    from .intertext import TASK_TEXT

    joined = "\n".join(message.get("content") or "" for message in record["messages"]
                       if message.get("role") == "user")
    a_header = joined.index("CHUNK A -- ")
    b_header = joined.index("CHUNK B -- ")
    middle = joined[joined.index("\n\n", a_header) + 2:b_header]
    if TASK_TEXT in middle:                    # the split layout repeats it up front
        middle = middle.split("\n" + TASK_TEXT)[0]
    a_text = middle.rstrip("\n")
    tail = joined[joined.index("\n\n", b_header) + 2:]
    b_text = tail.rsplit("\n\n" + TASK_TEXT, 1)[0]
    return _chunk_from(record["chunk_a"], a_text), _chunk_from(record["chunk_b"], b_text)


def replay_record(record: dict) -> list[dict]:
    """Re-run the recorded tool calls through the gates and return what they commit.

    This is the integrity check the record format exists to make possible: if the
    stored committed set is not what its own transcript implies, one of the two was
    tampered with.
    """
    from .intertext import HarnessConfig, PairStore, dispatch

    config = HarnessConfig(**record["config"])
    store = PairStore(*chunks_from_record(record), config)
    for message in record["messages"]:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            dispatch(call, store)
    return list(store.by_id.values())


def _fingerprint(pairs: Iterable[dict]) -> set:
    return {(p.get("a_start"), p.get("a_end"), p.get("a_text"),
             p.get("b_start"), p.get("b_end"), p.get("b_text")) for p in pairs}


def verify_records(records: Sequence[dict]) -> dict:
    """Check every record: the chunks re-hash, and the transcript implies the result."""
    checked = 0
    chunk_failures: list[str] = []
    replay_failures: list[str] = []
    for record in records:
        checked += 1
        try:
            replay = replay_record(record)
        except Exception as exc:                      # noqa: BLE001 - reported, not raised
            message = f"{record.get('name')}: {type(exc).__name__}: {exc}"
            if isinstance(exc, ValueError):
                chunk_failures.append(message)
            else:
                replay_failures.append(message)
            continue
        if _fingerprint(replay) != _fingerprint(record.get("committed") or []):
            replay_failures.append(
                f"{record.get('name')}: the transcript implies {len(replay)} pair(s) "
                f"with different spans or texts than the {len(record.get('committed') or [])} "
                f"stored")
    return {"checked": checked, "chunk_failures": chunk_failures,
            "replay_failures": replay_failures,
            "ok": not chunk_failures and not replay_failures}


def print_verification(result: dict) -> None:
    print(f"\nrecord verification ({result['checked']} records)")
    print("-" * RULE)
    print(f"  chunks re-hash from the transcript   "
          f"{'all ok' if not result['chunk_failures'] else str(len(result['chunk_failures'])) + ' failed'}")
    print(f"  transcript implies the stored result "
          f"{'all ok' if not result['replay_failures'] else str(len(result['replay_failures'])) + ' failed'}")
    for failure in result["chunk_failures"] + result["replay_failures"]:
        print(f"    {failure}")


def print_report(stats: dict) -> None:
    """The run's statistics, in the house style: lowercase titles and dash rules."""
    print()
    if stats.get("empty") or not stats.get("n_tasks"):
        print("no records yet")
        return

    n = stats["n_tasks"]
    outcomes = stats["outcomes"]
    print(f"tasks by outcome ({n} tasks)")
    print("-" * RULE)
    header = f"{'outcome':22s} {'tasks':>7s} {'share':>9s}"
    print(header)
    print("-" * len(header))
    for name in ("match", "no_match", "failed"):
        count = outcomes.get(name, 0)
        print(f"{name:22s} {count:>7d} {count / n:>9.2f}")
    if stats["failure_reasons"]:
        print("  failed, by reason")
        for reason, count in stats["failure_reasons"].items():
            print(f"    {reason:20s} {count:>5d}")

    lookups = stats["lookups_per_task"]
    print("\npositioning calls per task")
    print("-" * RULE)
    header = (f"{'counted as':22s} {'mean':>7s} {'median':>7s} {'min':>6s} {'max':>6s} "
              f"{'total':>7s}")
    print(header)
    print("-" * len(header))
    for name, dist in (("queries", lookups["queries"]),
                       ("invocations", lookups["invocations"])):
        print(f"{name:22s} {_fmt(dist['mean'])} {_fmt(dist['median'])} "
              f"{_fmt(dist['min'], 6, 0)} {_fmt(dist['max'], 6, 0)} {dist['total']:>7d}")
    zero = stats["lookups"]["zero_match_share"]
    print(f"  {stats['lookups']['zero_match']} lookups found nothing "
          f"({'-' if zero is None else f'{zero:.1%}'} of "
          f"{stats['lookups']['queries_total']})")

    gates = stats["gates"]
    print("\ngate rejections")
    print("-" * RULE)
    header = (f"{'add_pair calls':22s} {'accepted':>9s} {'rejected':>9s} {'rate':>7s}")
    print(header)
    print("-" * len(header))
    rate = gates["rejection_rate"]
    print(f"{gates['add_pair_calls']:22d} {gates['accepted']:>9d} "
          f"{gates['rejected']:>9d} {'-' if rate is None else f'{rate:>7.3f}'}")
    print("  by category")
    for name in GATE_CATEGORIES:
        print(f"    {name:20s} {gates['by_category'][name]:>6d}")
    print("  detail")
    for name, value in list(gates["sub"].items()) + list(gates["near_miss"].items()):
        if value:
            print(f"    {name:28s} {value:>4d}")

    print("\nagent effort")
    print("-" * RULE)
    turns, output = stats["turns"], stats["output_tokens"]
    print(f"{'turns per task':22s} {_fmt(turns['mean'])} {_fmt(turns['median'])} "
          f"{_fmt(turns['min'], 6, 0)} {_fmt(turns['max'], 6, 0)} {turns['total']:>7d}")
    print(f"{'output tokens':22s} {_fmt(output['mean'], 7, 1)} "
          f"{_fmt(output['median'], 7, 1)} {_fmt(output['min'], 6, 0)} "
          f"{_fmt(output['max'], 6, 0)} {output['total']:>7d}")
    prompt = stats["prompt_tokens"]
    if prompt["cache_hit"] or prompt["cache_miss"]:
        share = prompt["hit_share"]
        print(f"  prompt tokens {prompt['total']:,}: "
              f"{prompt['cache_hit']:,} cached / {prompt['cache_miss']:,} new "
              f"({'-' if share is None else f'{share:.1%}'} cache hit)")

    committed = stats["committed"]
    print("\ncommitted pairs")
    print("-" * RULE)
    print(f"{'pairs':22s} {committed['total']:>7d}")
    for name in RELATIONS:
        print(f"  {name:20s} {committed['relations'][name]:>6d}")
    print(f"  {'grounded in both lookups':20s} {committed['grounded_in_both_lookups']:>6d}")
    print(f"  {'submit contract rejects':20s} {committed['rejected_contract']:>6d}")
    guards = stats["guards"]
    print(f"  guards: stop {guards['stop_guard']}, repeat {guards['repeat_guard']}, "
          f"budget {guards['budget_notice']}")

    print(f"\nwrote {Path(stats['run_dir']) / 'run_stats.json'}")
    print(f"wrote {Path(stats['run_dir']) / 'committed.csv'}")
