"""The two sheets the annotators read

One row per extracted pair: what the agent said, where in the work it said it, and the
Bible verse it claimed. The context column is the sentence before the citation, the
sentence(s) it sits in, and the sentence after -- enough to judge an allusion without
making the sheet a wall of text.

The citation is located by matching its words against the story's text with any
whitespace between them. That matters: a fragment that crosses a page break contains the
blank line the window joins pages with, so a plain `find` on the whitespace-normalised
text misses it (four pairs in this run).

IDENTIFIERS

Sequential, `P0001` upwards, assigned once over the whole set so the second sheet's
fifteen rows can be looked up in the first. The pair's own key is not usable as an
identifier: it is (book, chapter, verses, pages), and 85 of those keys cover more than
one pair because two different Blixen texts can sit against the same verses at the same
place.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .corpus import BOOK_NAMES, Corpus

RULE = 72

REVIEW_COLUMNS = ("pair_id", "blixen_page", "blixen_text", "blixen_context",
                  "bible_verse", "bible_location", "matched")

#: the sheet of queries the benchmark does not already contain
QUERY_COLUMNS = ("id", "location", "blixen_text", "bible_verse", "bible_position")


@dataclass(frozen=True)
class ReviewRow:
    pair_id: str
    story: str
    page: str
    text: str
    context: str
    verse: str
    location: str
    position: int          #: offset in the story, for a stable order
    book: str
    pair_key: tuple = ()   #: identifies the extracted pair; not written to the sheet
    matched: bool = False  #: did it match a benchmark pair under "verse in range"

    def as_dict(self) -> dict:
        return {"pair_id": self.pair_id, "blixen_page": self.page,
                "blixen_text": self.text, "blixen_context": self.context,
                "bible_verse": self.verse, "bible_location": self.location,
                "matched": self.matched}


def _locate(story, pair) -> tuple[int, int] | None:
    """The (start, end) of the citation in the story, at one of the pages it names.

    Matching word by word with `\\s+` between them is what lets a fragment that crosses
    a page break be found: its whitespace-normalised text has one space where the story
    has the blank line joining two pages.
    """
    words = pair.text.split()
    if not words:
        return None
    pattern = re.compile(r"\s+".join(re.escape(word) for word in words))
    for match in pattern.finditer(story.text):
        start, end = match.span()
        for page, lo, hi in story.pages:
            if page in pair.pages and start < hi and end > lo:
                return start, end
    return None


def _context(story, start: int, end: int, spans, before: int = 1, after: int = 1) -> str:
    """The sentence before, the citing sentence(s), the sentence after."""
    first = next(i for i, (s, e) in enumerate(spans) if s <= start < e)
    last = next(i for i, (s, e) in enumerate(spans) if s <= end - 1 < e)
    lo = spans[max(0, first - before)][0]
    hi = spans[min(len(spans) - 1, last + after)][1]
    return " ".join(story.text[lo:hi].split())


def _reference(pair) -> str:
    span = f"{pair.chapter}:{pair.first}"
    if pair.last != pair.first:
        span += f"-{pair.last}"
    return f"{BOOK_NAMES.get(pair.book, pair.book)} {span}"


def _verse_text(corpus: Corpus, pair) -> str:
    verses = []
    for number in range(pair.first, pair.last + 1):
        index = corpus.index_of(pair.book, pair.chapter, number)
        if index is not None:
            verses.append(corpus.verses[index].text)
    return " ".join(verses)


def build_rows(records: Sequence[dict], rows: Sequence, books: set[str],
               corpus: Corpus, pages: dict[int, str],
               matched_keys: set[tuple] | None = None) -> tuple[list[ReviewRow], dict]:
    """One review row per extracted pair, with the context and the match flag attached.

    Rows are ordered for reading: the unmatched ones first, then the matched ones, each
    block in story order. The flag is the "verse in range" verdict -- it is the loosest
    of the two modes, so a pair marked False matched neither.
    """
    from .pair_eval import extracted_pairs
    from .windows import sentences, stories

    matched_keys = matched_keys or set()
    found = stories(pages)
    built = []
    problems = {"unplaced": 0}

    for pair in extracted_pairs(records, books):
        story = next((s for s in found if pair.pages and s.lo <= pair.pages[0] <= s.hi), None)
        if story is None:
            problems["unplaced"] += 1
            continue
        located = _locate(story, pair)
        if located is None:
            problems["unplaced"] += 1
            continue
        start, end = located
        spans = sentences(story.text)
        key = (pair.text, pair.pages, pair.book, pair.chapter, pair.first, pair.last)
        built.append(ReviewRow(
            pair_id="", story=story.slug, page="; ".join(str(p) for p in pair.pages),
            text=" ".join(pair.text.split()),
            context=_context(story, start, end, spans),
            verse=_verse_text(corpus, pair), location=_reference(pair),
            position=start, book=pair.book, pair_key=key, matched=key in matched_keys))

    from dataclasses import replace

    order = {story.slug: i for i, story in enumerate(found)}
    built.sort(key=lambda r: (r.matched, order.get(r.story, 99), r.position, r.book,
                              r.location))
    numbered = [replace(row, pair_id=f"P{i:04d}")
                for i, row in enumerate(built, start=1)]
    problems["rows"] = len(numbered)
    problems["stories"] = sorted({row.story for row in numbered})
    problems["books"] = sorted({row.book for row in numbered})
    return numbered, problems


def select_diverse(rows: Sequence[ReviewRow], count: int = 15) -> list[ReviewRow]:
    """`count` rows covering as many stories and books as possible, greedily.

    Each pick takes the row that adds the most new coverage, stories first, then books,
    then combinations already seen; ties go to the earlier position so the result is
    stable. With 7 stories and 8 books and 15 rows, both can be covered when the pool
    allows it -- and it does.
    """
    remaining = list(rows)
    chosen: list[ReviewRow] = []
    stories, books, combos = set(), set(), set()
    while len(chosen) < count and remaining:
        def gain(row: ReviewRow) -> tuple:
            return (row.story not in stories, row.book not in books,
                    (row.story, row.book) not in combos, -row.position)
        best = max(remaining, key=gain)
        chosen.append(best)
        stories.add(best.story)
        books.add(best.book)
        combos.add((best.story, best.book))
        remaining.remove(best)
    return chosen


def select_batches(rows: Sequence[ReviewRow], count: int = 15,
                   batches: int = 1) -> list[list[ReviewRow]]:
    """Cut the pool into consecutive diverse batches, first batch first.

    Batch 2 is selected from what batch 1 left, so extending the annotation does not
    repeat a row. Computing the earlier batches even when only a later one is wanted is
    what keeps them stable: the same pool always yields the same batches in the same
    order.
    """
    available = list(rows)
    result = []
    for _ in range(batches):
        chosen = select_diverse(available, count)
        result.append(chosen)
        taken = set(chosen)
        available = [row for row in available if row not in taken]
    return result


def unmatched_queries(records: Sequence[dict], rows: Sequence, books: set[str],
                      pair_ids: dict[str, Sequence[str]] | None = None,
                      verses: dict[str, Sequence[tuple[str, str]]] | None = None
                      ) -> list[dict]:
    """Every distinct Blixen text the benchmark does not already contain.

    One row per distinct text, not per pair: the same words extracted at several places
    are one query, and every page it was found on goes in the location column. The id
    column names the extracted pair(s) that produced the text -- several when the same
    words were committed against more than one verse -- so a row can be followed back to
    the sheets and the records. `verses` maps a text to its (reference, verse text)
    entries; several are joined with " | ", in the order the pairs were recorded.
    "Already contained" is string containment -- the extracted text is a substring of a
    benchmark quote or the quote is a substring of it -- with location ignored, since a
    phrase the benchmark records in one story is already covered even if the agent found
    it in another.
    """
    pair_ids = pair_ids or {}
    verses = verses or {}
    from .blixen_eval import contains, normalise, pages_of

    benchmark = {normalise(row.quote) for row in rows if row.book in books and row.quote}
    places: dict[str, set[int]] = {}
    for record in records:
        for pair in record.get("committed") or []:
            text = normalise(pair.get("b_text", ""))
            if not text:
                continue
            places.setdefault(text, set()).update(pages_of(pair.get("b_refs") or []))

    keep = {text: pages for text, pages in places.items()
            if not any(contains(text, quote) for quote in benchmark)}
    ordered = sorted(keep.items(), key=lambda item: (min(item[1]) if item[1] else 0,
                                                     item[0]))
    return [{"id": "; ".join(pair_ids.get(text, ())) or f"Q{index:04d}",
             "location": "; ".join(str(page) for page in sorted(pages)),
             "blixen_text": text,
             "bible_verse": " | ".join(entry[1] for entry in verses.get(text, ())),
             "bible_position": " | ".join(entry[0] for entry in verses.get(text, ()))}
            for index, (text, pages) in enumerate(ordered, start=1)]


def write_queries(queries: Sequence[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(QUERY_COLUMNS))
        writer.writeheader()
        writer.writerows(queries)
    return path


def write_rows(rows: Sequence[ReviewRow], path: Path) -> Path:
    """Write the sheet; utf-8 with a BOM so Excel opens the Danish correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REVIEW_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_dict())
    return path
