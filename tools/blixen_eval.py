"""The Blixen side: how well the extracted passages match the annotated ones

The coverage report scores the Bible half of each pair -- did the agent cite the right
verse. This scores the other half: given the passage the annotator recorded, how much
of it did the agent's own Blixen text recover, and how much of the agent's text lies
outside it.

THE SAMPLE

One sample is a benchmark quote **at a page**: the same words in two different stories
are two findings, not one, so `(quote, page)` -- not `quote` alone -- is the unit. The
page is the one in the row id, which is where the annotator found the reuse; the agent's
side is the pages its fragment covers (`b_refs`). A sample is matched when the annotated
page is among them *and* the texts overlap. Agreement at page level rather than by
string distance: both sides carry their own placement, so no heuristic is needed.

Rows that quote the same passage on the same page against different Bible references
("Behemoth og Leviatan" against Job 40 and Job 41) collapse to one sample, because on
the Blixen side they are the same passage; rows that quote it in different stories stay
apart.

THE AGENT'S SIDE

One extraction is (text, pages): the same Blixen text found against three different
Bible books is one extraction, since the book is the A side and not the place. 594
committed pairs collapse to 430 extractions.

A sample can be matched by several extractions, and that is the expected output: for a
long annotated passage the agent commits one pair per verse, each with the part of the
text that reuses it. So the matching extractions are pooled -- a text contained in a
longer matching one is dropped, the rest are summed -- before P/R/F1 are computed.
Taking only the best match would discard exactly the behaviour the protocol asks for.

TOKENS AND THE TWO AVERAGES

Token-level, on lowercased word tokens, as (multi)sets: overlap is the multiset
intersection, precision = overlap / agent tokens, recall = overlap / benchmark tokens.

Micro pools the tokens first, so a 199-token passage weighs 199 times a 3-token one;
macro averages the per-sample ratios, so every annotation weighs the same. Both are
reported: the gap between them is a finding (the agent recovers short annotations
better than long ones), not a defect in either.

Not penalised: an extraction that matches no sample. The benchmark is a floor, not the
truth, so an unmatched extraction is not counted as a false positive -- it never enters
a denominator.
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

RULE = 72

#: `\w` is Unicode-aware in Python 3, so this keeps Danish letters and drops punctuation
TOKEN = re.compile(r"\w+")

REPORT_COLUMNS = ("key", "story", "page", "n_rows", "quote_tokens", "matched",
                  "n_matching", "overlap_tokens", "agent_tokens", "benchmark_tokens",
                  "precision", "recall", "f1")


@dataclass(frozen=True)
class Sample:
    """One benchmark quote at one page, with every row that recorded it."""

    quote: str
    page: int
    story: str
    row_ids: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.story}@{self.page}"


@dataclass(frozen=True)
class Extraction:
    """One distinct thing the agent extracted, and where it found it."""

    text: str
    pages: tuple[int, ...]

    @property
    def key(self) -> tuple[str, tuple[int, ...]]:
        return (self.text, self.pages)


def normalise(text: str) -> str:
    return " ".join((text or "").split())


def tokenise(text: str) -> list[str]:
    return TOKEN.findall((text or "").lower())


def contains(a: str, b: str) -> bool:
    """Does either normalised text contain the other?

    Either direction, because the annotator may quote more than the agent did or less,
    and because a one-word extraction ("Menneskefisker") is a real finding inside a
    longer annotated passage.
    """
    return a in b or b in a


def pages_of(refs: Iterable[str]) -> tuple[int, ...]:
    """The page numbers a pair's `b_refs` name, whatever the reference label is."""
    found = []
    for ref in refs or []:
        tail = str(ref).rsplit(" ", 1)[-1]
        if tail.isdigit():
            found.append(int(tail))
    return tuple(sorted(set(found)))


def benchmark_samples(rows: Sequence, shown: set[str]) -> list[Sample]:
    """The benchmark's samples: one per (quote, page), with shared rows merged."""
    grouped: dict[tuple[str, int], list] = collections.defaultdict(list)
    for row in rows:
        if row.id in shown or not normalise(row.quote):
            continue
        grouped[(normalise(row.quote), row.page)].append(row)
    samples = []
    for (quote, page), group in grouped.items():
        samples.append(Sample(quote=quote, page=page, story=group[0].story,
                              row_ids=tuple(row.id for row in group)))
    return sorted(samples, key=lambda sample: (sample.page, sample.quote))


def agent_extractions(records: Sequence[dict], books: set[str]) -> tuple[list[Extraction], int]:
    """Every distinct extraction, and how many committed pairs produced them."""
    pairs = 0
    found: dict[tuple[str, tuple[int, ...]], Extraction] = {}
    for record in records:
        book = (record.get("chunk_a") or {}).get("id", "")
        if not book.startswith("book:") or book.split(":", 1)[1] not in books:
            continue
        for pair in record.get("committed") or []:
            text = normalise(pair.get("b_text", ""))
            if not text:
                continue
            pairs += 1
            extraction = Extraction(text=text, pages=pages_of(pair.get("b_refs") or []))
            found.setdefault(extraction.key, extraction)
    return sorted(found.values(), key=lambda e: (e.text, e.pages)), pairs


def pool_texts(texts: Sequence[str]) -> collections.Counter:
    """The tokens of several texts, with one contained in another dropped.

    Nested citations of the same region (a 7-token and a 19-token version of the same
    sentence) are one extraction, not two; complementary ones accumulate.
    """
    kept: list[str] = []
    for text in sorted(texts, key=len, reverse=True):
        if not any(contains(text, other) for other in kept):
            kept.append(text)
    tokens: collections.Counter = collections.Counter()
    for text in kept:
        tokens.update(tokenise(text))
    return tokens


def _pool(extractions: Sequence[Extraction]) -> collections.Counter:
    return pool_texts([extraction.text for extraction in extractions])


def token_ratios(pool: collections.Counter, quote: str) -> dict:
    want = collections.Counter(tokenise(quote))
    overlap = sum(min(count, want[token]) for token, count in pool.items())
    agent = sum(pool.values())
    bench = sum(want.values())
    precision = overlap / agent if agent else 0.0
    recall = overlap / bench if bench else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"overlap_tokens": overlap, "agent_tokens": agent,
            "benchmark_tokens": bench, "precision": precision, "recall": recall,
            "f1": f1}


def combine(entries: Sequence[dict]) -> dict:
    """Pool per-sample token counts, then take the ratios once (the micro average)."""
    overlap = sum(entry["overlap_tokens"] for entry in entries)
    agent = sum(entry["agent_tokens"] for entry in entries)
    bench = sum(entry["benchmark_tokens"] for entry in entries)
    precision = overlap / agent if agent else 0.0
    recall = overlap / bench if bench else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"overlap_tokens": overlap, "agent_tokens": agent,
            "benchmark_tokens": bench, "precision": precision, "recall": recall,
            "f1": f1}


def mean(entries: Sequence[dict], field: str) -> float | None:
    """The macro average: each sample equal, whatever its length."""
    values = [entry[field] for entry in entries if entry[field] is not None]
    return sum(values) / len(values) if values else None


def evaluate(records: Sequence[dict], rows: Sequence,
             books: Iterable[str] | None = None) -> dict:
    """Score the agent's Blixen texts against the benchmark, sample by sample."""
    shown: set[str] = set()
    for record in records:
        example = (record.get("config") or {}).get("example") or {}
        if example.get("row_id"):
            shown.add(example["row_id"])

    if books is None:
        books = {(record.get("chunk_a") or {}).get("id", "").split(":", 1)[1]
                 for record in records
                 if (record.get("chunk_a") or {}).get("id", "").startswith("book:")}
    books = set(books)

    everything = list(rows)
    in_scope = [row for row in everything if row.book in books]
    samples = benchmark_samples(in_scope, shown)
    extractions, pairs = agent_extractions(records, books)

    detail = []
    for sample in samples:
        matching = [extraction for extraction in extractions
                    if sample.page in extraction.pages
                    and contains(extraction.text, sample.quote)]
        if matching:
            ratios = token_ratios(_pool(matching), sample.quote)
        else:
            ratios = {"overlap_tokens": 0, "agent_tokens": 0,
                      "benchmark_tokens": len(tokenise(sample.quote)),
                      "precision": None, "recall": 0.0, "f1": None}
        detail.append({"key": sample.key, "story": sample.story, "page": sample.page,
                       "quote_tokens": len(tokenise(sample.quote)),
                       "matched": bool(matching), "n_matching": len(matching),
                       "n_rows": len(sample.row_ids), **ratios})

    matched = [entry for entry in detail if entry["matched"]]

    return {
        "books": sorted(books),
        "n_rows": len(everything),
        "n_rows_in_scope": len(in_scope),
        "n_excluded_rows": len(everything) - len(in_scope) + sum(
            1 for row in in_scope if row.id in shown),
        "n_pairs": pairs,
        "n_extractions": len(extractions),
        "n_samples": len(samples),
        "n_matched": len(matched),
        "matched": {
            "micro": combine(matched),
            "macro": {field: mean(matched, field)
                      for field in ("precision", "recall", "f1")},
        },
        "overall": {
            "micro": combine(detail),
            "macro_recall": mean(detail, "recall"),
            "n_samples": len(detail),
        },
        "samples": detail,
    }


def print_blixen(result: dict) -> None:
    """The Blixen-side report, in the house style."""
    print("\nblixen-side evaluation")
    print("-" * RULE)
    print(f"  books in scope: {', '.join(result['books']) or 'none'}")
    print(f"  benchmark: {result['n_rows_in_scope']} row(s) from those books -> "
          f"{result['n_samples']} sample(s) (quote at a page)")
    print(f"  agent:     {result['n_pairs']} committed pair(s) -> "
          f"{result['n_extractions']} distinct extraction(s) (text at a page)")
    if result["n_excluded_rows"]:
        print(f"  {result['n_excluded_rows']} row(s) outside the run's books or shown as "
              f"the worked example are not scored")
    print(f"\n  matched samples: {result['n_matched']}/{result['n_samples']} "
          f"({result['n_matched'] / result['n_samples']:.3f})")

    matched = result["matched"]
    print(f"\n  over the {result['n_matched']} matched sample(s)")
    print(f"  {'':8s} {'precision':>10s} {'recall':>8s} {'f1':>8s}")
    print(f"  {'macro':8s} {matched['macro']['precision']:>10.3f} "
          f"{matched['macro']['recall']:>8.3f} {matched['macro']['f1']:>8.3f}")
    micro = matched["micro"]
    print(f"  {'micro':8s} {micro['precision']:>10.3f} {micro['recall']:>8.3f} "
          f"{micro['f1']:>8.3f}")
    print(f"  ({micro['overlap_tokens']:,} overlap tokens of "
          f"{micro['agent_tokens']:,} agent and {micro['benchmark_tokens']:,} "
          f"benchmark tokens)")

    overall = result["overall"]
    print(f"\n  over all {result['n_samples']} sample(s) -- unmatched count as recall 0, "
          f"and an unmatched sample has no precision")
    print(f"  {'micro':8s} {overall['micro']['precision']:>10.3f} "
          f"{overall['micro']['recall']:>8.3f} {overall['micro']['f1']:>8.3f}")
    print(f"  {'macro':8s} {'-':>10s} {overall['macro_recall']:>8.3f} {'-':>8s}")
    print(f"  ({overall['micro']['overlap_tokens']:,} overlap tokens of "
          f"{overall['micro']['benchmark_tokens']:,} benchmark tokens)")
