"""Pair-level evaluation: the agent's (Blixen text, verse) pairs against the benchmark's

A pair is one Blixen text at one place against one Bible verse. Before comparing, the
rows in `committed.csv` are put on that footing:

* the same text at the same place against the same verse, committed twice (it can be,
  because the windows overlap and the tasks are hermetic), is one pair;
* a text committed against a continuous run of verses -- which the protocol requires
  the agent to split into one pair per verse -- is collapsed back into one pair, the
  way the benchmark defines it.

The result is one row per pair, written to `extracted_pairs.csv`.

THE TWO MODES

Both require the **annotated page** to be among the pages the agent's fragment covers --
location decides the context, and without it the same words in two stories are
interchangeable -- and both require the two Blixen texts to overlap, one containing the
other after whitespace normalisation, because the annotator may quote more than the
agent or less. They differ only in the verse:

    exact verses      the agent's verse is the benchmark pair's verse
    verse in range    the agent's verse falls inside the benchmark pair's stretch

"Exact" is only possible when the benchmark pair is one verse; 74 of the 151 pairs span
a stretch, which is why the second mode exists.

THE TOKEN MEASURES

For each matched pair the matching extractions are pooled (nested duplicates dropped),
and the token measures are the usual ones: precision = overlap / agent tokens, recall =
overlap / benchmark tokens, F1 from those two. They are reported twice: over the matched
pairs only, and over every benchmark pair, where an unmatched pair contributes its
benchmark tokens to the recall denominator and no agent tokens. Both are given macro
(each pair equal) and micro (tokens pooled first).

An extracted pair matching no benchmark pair is not a false positive -- the benchmark is
a floor, not the truth -- so it is reported as an extra, never as an error.
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

RULE = 72

#: columns of extracted_pairs.csv
REPORT_COLUMNS = ("key", "pages", "book", "chapter", "verses", "relation",
                  "n_committed", "text")

MODES = ("exact verses", "verse in range")


@dataclass(frozen=True)
class ExtractedPair:
    """One pair the agent committed, after collapsing repeats and verse runs."""

    text: str
    pages: tuple[int, ...]
    book: str
    chapter: int
    first: int
    last: int
    relations: tuple[str, ...]
    n_committed: int

    @property
    def key(self) -> str:
        return f"{self.book}.{self.chapter}.{self.first}-{self.last}@{list(self.pages)}"

    @property
    def relation(self) -> str:
        return self.relations[0] if len(self.relations) == 1 else " + ".join(self.relations)


def normalise(text: str) -> str:
    return " ".join((text or "").split())


def contains(a: str, b: str) -> bool:
    """Either direction, so a shorter or a longer citation both count."""
    return a in b or b in a


def _runs(verses: Iterable[int]) -> list[tuple[int, int]]:
    ordered = sorted(set(verses))
    runs: list[tuple[int, int]] = []
    for verse in ordered:
        if runs and verse == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], verse)
        else:
            runs.append((verse, verse))
    return runs


def extracted_pairs(records: Sequence[dict], books: set[str]) -> list[ExtractedPair]:
    """The agent's pairs: repeats merged, continuous verse runs collapsed."""
    from .benchmark import parse_reference
    from .blixen_eval import pages_of

    seen: dict[tuple, dict] = {}
    for record in records:
        book_id = (record.get("chunk_a") or {}).get("id", "")
        if not book_id.startswith("book:") or book_id.split(":", 1)[1] not in books:
            continue
        for pair in record.get("committed") or []:
            refs = pair.get("a_refs") or []
            if len(refs) != 1:
                continue                       # the whole-verse gate makes this impossible
            book, chapter, verse, end = parse_reference(refs[0])
            if end not in (None, verse):
                continue
            key = (normalise(pair.get("b_text", "")),
                   pages_of(pair.get("b_refs") or []), book, chapter, verse)
            entry = seen.setdefault(key, {"count": 0, "relations": set()})
            entry["count"] += 1
            entry["relations"].add(pair.get("relation") or "")

    grouped: dict[tuple, list[tuple[int, set]]] = collections.defaultdict(list)
    for (text, pages, book, chapter, verse), entry in seen.items():
        grouped[(text, pages, book, chapter)].append((verse, entry["relations"]))

    found = []
    for (text, pages, book, chapter), verses in grouped.items():
        relations = tuple(sorted({r for _, rel in verses for r in rel if r}))
        for first, last in _runs(verse for verse, _ in verses):
            found.append(ExtractedPair(
                text=text, pages=pages, book=book, chapter=chapter, first=first,
                last=last, relations=relations, n_committed=sum(1 for _ in verses)))
    return sorted(found, key=lambda p: (p.book, p.chapter, p.first, p.text))


def benchmark_pairs(rows: Sequence, books: set[str]) -> list:
    """The benchmark's pairs, restricted to the books the run covered."""
    from .benchmark import pair_units
    return [unit for unit in pair_units(rows) if unit.book in books]


def _matches(mode: str, extracted: ExtractedPair, unit) -> bool:
    """Is this extracted pair a match for the benchmark pair under `mode`?

    Every mode requires the annotated page, and the two Blixen texts to overlap (one
    containing the other). `in_range` is containment, not overlap and not coverage --
    the agent's whole verse span has to sit inside the benchmark's run of verses, in
    the same book and chapter, so a stretch is satisfied by any one of its verses.
    """
    if unit.page not in extracted.pages:
        return False
    same_chapter = extracted.book == unit.book and extracted.chapter == unit.chapter
    in_range = same_chapter and unit.first <= extracted.first and extracted.last <= unit.last
    if not in_range:
        return False
    if not contains(extracted.text, normalise(unit.quote)):
        return False
    if mode == "exact verses":
        return (extracted.first, extracted.last) == (unit.first, unit.last)
    if mode == "verse in range":
        return True
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")


def evaluate(records: Sequence[dict], rows: Sequence,
             books: Iterable[str] | None = None) -> dict:
    """Compare the agent's pairs with the benchmark's, under each mode."""
    from .blixen_eval import combine, mean, pool_texts, token_ratios, tokenise

    if books is None:
        books = {(record.get("chunk_a") or {}).get("id", "").split(":", 1)[1]
                 for record in records
                 if (record.get("chunk_a") or {}).get("id", "").startswith("book:")}
    books = set(books)

    extracted = extracted_pairs(records, books)
    units = benchmark_pairs(rows, books)
    single = [unit for unit in units if unit.first == unit.last]

    modes = {}
    for mode in MODES:
        detail, matched_extracted = [], set()
        for index, unit in enumerate(units):
            hits = [pair for pair in extracted if _matches(mode, pair, unit)]
            # the pairs themselves, not their keys: a key is (book, chapter, verses,
            # pages) and two different Blixen texts can share all four
            matched_extracted.update(hits)
            if hits:
                ratios = token_ratios(pool_texts([pair.text for pair in hits]), unit.quote)
            else:
                ratios = {"overlap_tokens": 0, "agent_tokens": 0,
                          "benchmark_tokens": len(tokenise(unit.quote)),
                          "precision": None, "recall": 0.0, "f1": None}
            detail.append({"key": f"{unit.book} {unit.chapter}:{unit.first}-{unit.last}"
                                  f"@{unit.page}",
                           "matched": bool(hits), "n_matching": len(hits), **ratios})
        matched = [entry for entry in detail if entry["matched"]]
        modes[mode] = {
            "matched": len(matched),
            "extracted_matched": len(matched_extracted),
            "extras": len(extracted) - len(matched_extracted),
            "over_matches": {
                "micro": combine(matched),
                "macro": {field: mean(matched, field)
                          for field in ("precision", "recall", "f1")},
            },
            "over_all": {
                "micro": combine(detail),
                "macro_recall": mean(detail, "recall"),
            },
            "detail": detail,
        }

    in_scope = sum(
        len(record.get("committed") or []) for record in records
        if (record.get("chunk_a") or {}).get("id", "").startswith("book:")
        and (record.get("chunk_a") or {}).get("id", "").split(":", 1)[1] in books)

    return {
        "books": sorted(books),
        "n_committed": in_scope,
        "n_extracted": len(extracted),
        "n_benchmark_pairs": len(units),
        "n_benchmark_single_verse": len(single),
        "n_benchmark_ranges": len(units) - len(single),
        "modes": modes,
        "extracted": [{
            "key": pair.key, "pages": "; ".join(str(p) for p in pair.pages),
            "book": pair.book, "chapter": pair.chapter,
            "verses": f"{pair.first}" if pair.first == pair.last else
                      f"{pair.first}-{pair.last}",
            "relation": pair.relation, "n_committed": pair.n_committed,
            "text": pair.text,
        } for pair in extracted],
    }


def print_pairs(result: dict) -> None:
    """The pair-level report, in the house style."""
    print("\npair-level evaluation")
    print("-" * RULE)
    print(f"  books in scope: {', '.join(result['books']) or 'none'}")
    print(f"  committed pairs {result['n_committed']} -> {result['n_extracted']} "
          f"extracted pair(s) after removing repeats and collapsing verse runs")
    print(f"  benchmark pairs in scope: {result['n_benchmark_pairs']} "
          f"({result['n_benchmark_single_verse']} single-verse, "
          f"{result['n_benchmark_ranges']} spanning a range)")
    total = result["n_benchmark_pairs"]

    for mode, counts in result["modes"].items():
        print(f"\n  {mode}")
        print(f"    matched {counts['matched']}/{total} "
              f"({counts['matched'] / total if total else 0:.3f}); "
              f"{counts['extras']} extracted pair(s) match no benchmark pair")
        for label, block in (("over the matches", counts["over_matches"]),):
            micro, macro = block["micro"], block["macro"]
            print(f"    {label}:  "
                  f"macro P {macro['precision']:.3f}  R {macro['recall']:.3f}  "
                  f"F1 {macro['f1']:.3f}")
            print(f"    {'':13s}  "
                  f"micro P {micro['precision']:.3f}  R {micro['recall']:.3f}  "
                  f"F1 {micro['f1']:.3f}")
        over = counts["over_all"]["micro"]
        print(f"    over all {total}:  "
              f"micro P {over['precision']:.3f}  R {over['recall']:.3f}  "
              f"F1 {over['f1']:.3f}   "
              f"(macro R {counts['over_all']['macro_recall']:.3f})")
        print(f"      {over['overlap_tokens']:,} overlap tokens of "
              f"{over['agent_tokens']:,} agent and {over['benchmark_tokens']:,} "
              f"benchmark tokens")

    print("\n  extras are extracted pairs matching no benchmark pair. They are not "
          "errors:\n  the benchmark is a floor, not the truth, so they are reported and "
          "not penalised.")
    if result["n_benchmark_ranges"]:
        print(f"\n  {result['n_benchmark_ranges']} benchmark pair(s) span a range and so "
              f"cannot match\n  under 'exact verses': the agent cites one verse per "
              f"pair.")
