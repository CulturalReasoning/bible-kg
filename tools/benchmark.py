"""The manually verified benchmark, and how much of it the agent recovers

Each row is one reference a scholar identified by hand: a passage of the work, and the
Bible verse it takes something from. The agent is set the same page window and the same
book, and this module measures how many of those references it finds.

The file (`../data-annotations/benchmark.json`, outside the repository) holds one object
per reference:

    {"id": "sff_vejeneomkringpisa_19_forlovelsestid",
     "blixen_text": "den hellige Jomfru i deres Forlovelsestid",
     "bible": "Matthæusevangeliet 1:18",
     "bible_text": "Men med Jesu Kristi Fødsel gik det saaledes til. ...",
     "relation_type": "allusion",
     "book_name": "matt"}

Three things about that shape drive the code here:

* **The page is in the id**, not a field: `sff_<story>_<page>_<keyword>[__<ref>]`. So the
  page a passage belongs to is derived, and `validate` can check the quote really is on
  it -- which is the check that catches a passage filed against the wrong page.
* **`bible_text` is the corpus wording**, GT1871 / NT1907, the same text `Corpus` holds.
  It is a check on the reference, not an alternative source: a row whose reference and
  text disagree is a row whose *location* is wrong. Eight rows carry the
  denfriebibel.dk scraper footer ("Status for dette kapitel ..."), which
  `tools.text.ortho` already strips elsewhere, so it is stripped before comparing.
* **`relation_type`** is the annotators' label. Five rows use `reference`, which is not
  one of the three the harness commits with; they are reported, not silently dropped.

**One row is one pair.** A row citing `Jobs Bog 40:10-19` is one pair however many
verses that spans, so a range is *not* unpacked into one pair per verse. Rows filed
separately stay separate even when their verses are adjacent: the annotators keep
`1. Mosebog 2:7` and `1. Mosebog 2:8` apart as a special case. So the file's 189 rows
are **189 pairs**, and everything below counts pairs.

Two things matter about the framing:

**The benchmark is a floor, not the truth.** It was assembled by hand and is not
exhaustive, so a pair the agent commits that matches no benchmark row is not an error
and is not counted as one. What is measured is *coverage* -- the share of benchmark
references the agent recovered -- not precision.

**The benchmark never reaches the model.** Only the page window and the book enter the
prompt; the reference being looked for is used here, after the fact, to score what came
back. Nothing in this module is on the prompt path, and nothing derived from the
annotations is copied into the run directory.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, TypeVar

from .corpus import BOOK_NAMES

RULE = 72

#: "sff_vejeneomkringpisa_19_forlovelsestid" -> story, page, keyword, optional reference
ROW_ID = re.compile(r"^sff_(?P<story>.+?)_(?P<page>\d+)_(?P<keyword>.+?)"
                    r"(?:__(?P<reference>.+))?$")
#: "Matthæusevangeliet 27:63-64" -> name, chapter, first verse, last verse
REFERENCE = re.compile(r"^(?P<name>.+?)\s+(?P<chapter>\d+):(?P<verse>\d+)"
                       r"(?:-(?P<end>\d+))?$")
#: the scraper footer denfriebel.dk leaves on a chapter (see tools/text.py)
BOILERPLATE = re.compile(r"\s*Status for dette kapitel.*$", re.S)

NAME_TO_CODE = {name: code for code, name in BOOK_NAMES.items()}
RELATIONS = ("quotation", "paraphrase", "allusion")


@dataclass(frozen=True)
class GoldRow:
    """One hand-verified reference."""

    id: str
    story: str
    page: int
    book: str
    chapter: int
    verse: int
    end: int | None
    quote: str                 #: the passage of the work
    relation: str              #: the annotators' label
    bible_text: str            #: the verse as the corpus holds it

    @property
    def verses(self) -> range:
        return range(self.verse, (self.end or self.verse) + 1)

    @property
    def prefix(self) -> str:
        """The annotation this row belongs to: the id up to the `__<reference>` part.

        Two rows sharing a prefix are one annotation that cites more than one place.
        Whether that is one pair or several depends on whether the verses are
        continuous, which is what `pair_units` works out.
        """
        return self.id.split("__")[0]

    @property
    def task(self) -> tuple[str, int]:
        return (self.book, self.page)

    @property
    def reference(self) -> str:
        span = f"{self.chapter}:{self.verse}"
        if self.end and self.end != self.verse:
            span += f"-{self.end}"
        return f"{BOOK_NAMES.get(self.book, self.book)} {span}"


def parse_row_id(row_id: str) -> tuple[str, int]:
    """The story slug and page a row id names.

    There is no page field: the id carries it, which is what makes the check in
    `validate` -- is the quoted passage really on that page -- possible at all.
    """
    match = ROW_ID.match(row_id)
    if not match:
        raise ValueError(f"cannot read a story and page out of the row id {row_id!r}")
    return match.group("story"), int(match.group("page"))


def parse_reference(text: str) -> tuple[str, int, int, int | None]:
    """'Matthæusevangeliet 27:63-64' -> book code, chapter, verse, last verse."""
    match = REFERENCE.match(text.strip())
    if not match:
        raise ValueError(f"cannot read a reference out of {text!r}")
    code = NAME_TO_CODE.get(match.group("name"))
    if code is None:
        raise ValueError(f"unknown book name in {text!r}")
    end = match.group("end")
    return (code, int(match.group("chapter")), int(match.group("verse")),
            int(end) if end else None)


def strip_boilerplate(text: str) -> str:
    return BOILERPLATE.sub("", text or "").strip()


def load_benchmark(path: Path) -> list[GoldRow]:
    """Read the verified pairs."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for entry in raw:
        story, page = parse_row_id(entry["id"])
        book, chapter, verse, end = parse_reference(entry["bible"])
        rows.append(GoldRow(
            id=entry["id"], story=story, page=page, book=book, chapter=chapter,
            verse=verse, end=end, quote=entry.get("blixen_text") or "",
            relation=entry.get("relation_type", ""),
            bible_text=strip_boilerplate(entry.get("bible_text", ""))))
    return rows


T = TypeVar("T")


def group_by_task(items: Iterable[T]) -> dict[tuple[str, int], list[T]]:
    """One task per distinct (book, page): two rows sharing both are one chunk pair.

    Takes rows or pair units -- both carry a `task`.
    """
    grouped: dict[tuple[str, int], list[T]] = defaultdict(list)
    for item in items:
        grouped[item.task].append(item)
    return dict(grouped)


@dataclass(frozen=True)
class PairUnit:
    """One benchmark pair: an annotation, and one continuous run of verses in it.

    This, not `GoldRow`, is what the agent is scored against. An annotation citing
    `Jobs Bog 40:10-19` is a single pair spanning ten verses; an annotation citing
    verses that are not continuous is one pair per run. Two rows filed separately for
    adjacent verses belong to the same run and so to the same unit.
    """

    prefix: str                #: the annotation the unit came from
    story: str
    page: int
    quote: str                 #: the passage of the work
    book: str
    chapter: int
    first: int
    last: int
    relations: tuple[str, ...]
    row_ids: tuple[str, ...]   #: every row whose citation falls in this run

    @property
    def key(self) -> str:
        """A stable name for the unit, for a CSV or a json file."""
        return f"{self.prefix}@{self.book}.{self.chapter}.{self.first}-{self.last}"

    @property
    def verses(self) -> range:
        return range(self.first, self.last + 1)

    @property
    def task(self) -> tuple[str, int]:
        return (self.book, self.page)

    @property
    def reference(self) -> str:
        span = f"{self.chapter}:{self.first}"
        if self.last != self.first:
            span += f"-{self.last}"
        return f"{BOOK_NAMES.get(self.book, self.book)} {span}"

    @property
    def relation(self) -> str:
        return self.relations[0] if len(self.relations) == 1 else " + ".join(self.relations)


def pair_units(rows: Iterable[GoldRow]) -> list[PairUnit]:
    """The benchmark's pairs: one row, one pair.

    A row that cites `Jobs Bog 40:10-19` is one pair however many verses it spans, so a
    range inside a row is not unpacked. Rows filed separately are separate pairs even
    when their verses are adjacent: the annotators keep `1. Mosebog 2:7` and `2:8` apart
    as a special case, so a pair is the row, not the maximal run of verses.
    """
    units = [PairUnit(
        prefix=row.prefix, story=row.story, page=row.page, quote=row.quote,
        book=row.book, chapter=row.chapter, first=row.verse,
        last=row.end if row.end is not None else row.verse,
        relations=(row.relation,), row_ids=(row.id,)) for row in rows]
    return sorted(units, key=lambda unit: (unit.page, unit.book, unit.chapter, unit.first))


# --------------------------------------------------------------------------
# checking the file
# --------------------------------------------------------------------------

def validate(rows: Sequence[GoldRow], corpus, pages: dict[int, str],
             raw: Sequence[dict] | None = None) -> dict:
    """Check every row against the corpus and the pages, before a run depends on it.

    Three questions, one per field that could be wrong:

    * does the reference exist in the corpus, and does `bible_text` match what the
      corpus holds there? A row whose text and reference disagree is filed against the
      wrong verse.
    * is the quoted passage on the page the id names? This is the one that catches a
      passage attributed to the wrong page.
    * is the relation one the harness can commit with?

    Nothing here is a judgement about the annotation -- only about whether the row is
    internally consistent and points where it says it points.
    """
    problems: dict[str, list[str]] = defaultdict(list)
    notes: dict[str, list[str]] = defaultdict(list)
    by_id = {entry["id"]: entry for entry in (raw or [])}
    on_own_page = ambiguous = nowhere = 0

    for row in rows:
        entry = by_id.get(row.id, {})

        verses = []
        for number in row.verses:
            index = corpus.index_of(row.book, row.chapter, number)
            if index is None:
                problems["verse not in the corpus"].append(
                    f"{row.id}: {row.book} {row.chapter}:{number}")
            else:
                verses.append(corpus.verses[index].text)

        if verses:
            expected = " ".join(verses)
            if expected != row.bible_text:
                problems["bible_text does not match the corpus"].append(
                    f"{row.id}: {row.reference}\n"
                    f"        row   : {row.bible_text[:80]!r}\n"
                    f"        corpus: {expected[:80]!r}")

        # cosmetic: the text is right, it just has the website's chapter footer on it.
        # Stripped at load, and named here so the file itself can be cleaned.
        raw_text = entry.get("bible_text", "")
        if raw_text and strip_boilerplate(raw_text) != raw_text:
            notes["bible_text carries the scraper footer"].append(row.id)

        if entry.get("book_name") and entry["book_name"] != row.book:
            problems["book_name disagrees with the reference"].append(
                f"{row.id}: book_name={entry['book_name']!r}, reference says "
                f"{row.book!r}")

        hits = [page for page, text in pages.items() if row.quote and row.quote in text]
        if row.quote and row.page in hits:
            on_own_page += 1
            if len(hits) > 1:
                ambiguous += 1
        else:
            nowhere += 1
            where = f"it occurs on pages {sorted(hits)[:6]}" if hits else "nowhere in the pages"
            problems["quote is not on the page its id names"].append(
                f"{row.id}: id says page {row.page}, {where}\n"
                f"        {row.quote[:80]!r}")

        if row.relation not in RELATIONS:
            notes["relation is not one of the three the harness commits with"].append(
                f"{row.id}: {row.relation!r}")

    ids = Counter(row.id for row in rows)
    repeated = [row_id for row_id, count in ids.items() if count > 1]
    if repeated:
        problems["duplicate ids"].append(f"{len(repeated)}: {repeated[:5]}")

    # Rows are grouped into pairs by the annotation they belong to, which is read off
    # the id. An annotation quoting two different passages would have its rows lumped
    # together and one of the passages quietly scored as the other.
    passages: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        passages[row.prefix].add(row.quote)
    for prefix, quotes in passages.items():
        if len(quotes) > 1:
            problems["one annotation carries more than one quoted passage"].append(
                f"{prefix}: {len(quotes)}")

    return {"problems": dict(problems), "notes": dict(notes), "n_rows": len(rows),
            "n_pairs": len(pair_units(rows)),
            "on_own_page": on_own_page, "ambiguous": ambiguous, "nowhere": nowhere}


def print_validation(result: dict) -> None:
    """Report the check. Problems make a row unusable; notes are untidiness."""
    print(f"\nbenchmark check ({result['n_rows']} rows)")
    print("-" * RULE)
    print(f"  {result['n_rows']} row(s) are {result['n_pairs']} pair(s) to score "
          f"against: one row each")
    print("  the quoted passage is on the page its id names: "
          f"{result['on_own_page']}/{result['n_rows']}")
    if result["ambiguous"]:
        print(f"    of those, {result['ambiguous']} also occur on another page, so the "
              f"id is what places them")
    if result["nowhere"]:
        print(f"  the quoted passage could not be placed at all: {result['nowhere']}")

    problems = result["problems"]
    if problems:
        for kind, items in sorted(problems.items()):
            print(f"\n  {len(items):>4d}  {kind}")
            for item in items[:6]:
                print(f"        {item}")
            if len(items) > 6:
                print(f"        ... and {len(items) - 6} more")
    for kind, items in sorted(result["notes"].items()):
        print(f"\n  {len(items):>4d}  {kind}  (does not affect a run)")
        for item in items[:4]:
            print(f"        {item}")
        if len(items) > 4:
            print(f"        ... and {len(items) - 4} more")

    if not problems:
        print("\n  every reference is in the corpus and every verse text matches it")
        print("  every quoted passage is on the page its id names")


def spec_from_benchmark(rows: Iterable[GoldRow], pages_path: Path,
                        title: str = "side",
                        relative_to: Path | None = None) -> dict:
    """A run spec that sets the agent exactly the pairs the benchmark covers.

    The pages path is written relative to the spec file, so the spec stays portable:
    the same file works in this checkout and on the cluster, where the annotations
    folder sits somewhere else entirely.
    """
    import os

    source = Path(pages_path)
    if relative_to is not None and not source.is_absolute():
        try:
            source = Path(os.path.relpath(source.resolve(),
                                          Path(relative_to).resolve()))
        except ValueError:                       # different drives: nothing relative
            source = source.resolve()
    units = []
    for (book, page), group in sorted(group_by_task(rows).items(),
                                     key=lambda item: (item[0][1], item[0][0])):
        units.append({
            "unit_id": f"pg{page:03d}-{book}", "book": book, "kind": "pages",
            "page": page, "path": str(source), "title": title,
            "benchmark_ids": [row.id for row in group],
        })
    return {"version": 1, "units": units}


# --------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------

def _verses_of(pair: dict) -> set[tuple[str, int, int]]:
    """The verses a committed A span covers, parsed back out of its reference list.

    The pair stores `a_refs` as strings like "Matthæusevangeliet 1:18" -- that is what
    the record shows and what a reader checks. Parsing them back is what lets a
    committed span be compared with a benchmark reference without needing the corpus.
    """
    found = set()
    for reference in pair.get("a_refs") or []:
        match = REFERENCE.match(reference)
        if not match:
            continue
        code = NAME_TO_CODE.get(match.group("name"))
        if code:
            found.add((code, int(match.group("chapter")), int(match.group("verse"))))
    return found


def _cites(pair: dict, unit: PairUnit) -> bool:
    """Does this committed pair cite one of the verses the unit points at?

    Any verse in the unit's range counts: a range annotation says the reuse is of the
    passage, not of one particular verse inside it. This side is scored exactly --
    there is no partial credit for citing a neighbouring verse.
    """
    return any(code == unit.book and chapter == unit.chapter and verse in unit.verses
               for code, chapter, verse in _verses_of(pair))


def _occurrences(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Every place `needle` occurs in `haystack`, as (start, end).

    Every occurrence, not the first: a quoted phrase that recurs on the page should
    count as satisfied by an overlap with any of them.
    """
    spans, cursor = [], haystack.find(needle)
    while cursor != -1:
        spans.append((cursor, cursor + len(needle)))
        cursor = haystack.find(needle, cursor + 1)
    return spans


def _cover(pair: dict, spans: Sequence[tuple[int, int]]) -> float:
    """How much of the annotated passage the committed B span reaches, at best.

    The share is of the *quote*, not of the committed span: the question is how much of
    what the annotator recorded the agent pointed at. A span far wider than the quote
    therefore scores 1.0 -- it does contain the reuse -- which is why the ladder below
    reports identical spans separately, for the reader who wants the strict figure.
    """
    start, end = pair.get("b_start", 0), pair.get("b_end", 0)
    best = 0.0
    for span_start, span_end in spans:
        overlap = min(end, span_end) - max(start, span_start)
        if overlap > 0 and span_end > span_start:
            best = max(best, overlap / (span_end - span_start))
    return best


def _identical(pair: dict, spans: Sequence[tuple[int, int]]) -> bool:
    """Is the committed B span exactly one of those occurrences?"""
    start, end = pair.get("b_start", 0), pair.get("b_end", 0)
    return any((start, end) == span for span in spans)


#: the ladder a committed Blixen span is judged by, loosest first. Exact equality of
#: spans is deliberately not the rule: the agent may quote the sentence around the
#: phrase, which is a correct answer given more generously.
LADDER = (("any overlap", 0.0),
          ("covers 25% or more of it", 0.25),
          ("covers 50% or more of it", 0.50),
          ("covers 75% or more of it", 0.75),
          ("covers all of it", 1.0))


def _reaches(cover: float, threshold: float) -> bool:
    """At the bottom rung "any overlap" means strictly more than none."""
    return cover > 0 and cover >= threshold


def window_of(record: dict) -> str:
    """The reusing text as the agent saw it, recovered from the transcript."""
    from .intertext_report import chunks_from_record
    try:
        return chunks_from_record(record)[1].text
    except (ValueError, KeyError, IndexError):
        return ""


def record_tasks(records: Sequence[dict]) -> list[dict]:
    """One entry per record: the book, the reusing text the agent read, and its pairs.

    Deliberately agnostic about what a task *is*. A record is identified by the two
    chunks it was built from, and the reusing side may be a page and its neighbours or
    a window of a story (`tools/windows.py`); either way what the model saw is a string
    and what it answered is a set of pairs. A benchmark pair is looked for in every
    task of its book whose text contains it -- the windows of a story overlap, so two
    of them can show the same passage, and either could have found it.
    """
    tasks = []
    for record in records:
        book = (record.get("chunk_a") or {}).get("id", "")
        text = window_of(record) if book.startswith("book:") else ""
        if not text:
            continue
        tasks.append({"book": book.split(":", 1)[1],
                      "id": (record.get("chunk_b") or {}).get("id", ""),
                      "text": text, "committed": record.get("committed") or []})
    return tasks


def coverage(records: Sequence[dict], rows: Sequence[GoldRow],
             min_overlap: float = 0.0) -> dict:
    """How many benchmark pairs the agent recovered, and how.

    The unit is the pair, which is one benchmark row; see `pair_units`.
    A pair counts as found when a committed pair cites one of its verses *and* the span
    it commits reaches at least `min_overlap` of the passage the annotator recorded
    (the default, 0, means any overlap at all). The two halves are reported apart,
    because they are different achievements: citing the right verse from somewhere else
    in the window is not the same as pointing at the reuse the annotator recorded.
    """
    tasks = record_tasks(records)
    by_book: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        by_book[task["book"]].append(task)

    # Any row the run showed the model as a worked example has been given away, so it
    # cannot also be scored. This is read off the records rather than passed in, so a
    # report can never be run against a benchmark that forgets the exclusion.
    shown: set[str] = set()
    for record in records:
        example = (record.get("config") or {}).get("example") or {}
        if example.get("row_id"):
            shown.add(example["row_id"])

    # If the example's row id is not in this benchmark, the exclusion matched nothing
    # and the row it names is being scored despite having been shown to the model --
    # which would inflate coverage silently. Say so rather than let it pass.
    known_ids = {row.id for row in rows}
    orphaned = sorted(shown - known_ids)

    all_units = pair_units(rows)
    units = [unit for unit in all_units if not set(unit.row_ids) & shown]

    detail: list[dict] = []
    unlocatable: list[str] = []
    matched: set[tuple[str, str]] = set()
    showing: set[str] = set()

    for unit in units:
        # Every task of this pair's book whose text contains the passage it is about.
        asking, spans_per_task = [], {}
        for task in by_book.get(unit.book, []):
            spans = _occurrences(task["text"], unit.quote) if unit.quote else []
            if spans:
                asking.append(task)
                spans_per_task[task["id"]] = spans
        if asking:
            showing.update(task["id"] for task in asking)
        elif by_book.get(unit.book):
            # the book ran, but the passage is in none of the windows it showed: the
            # annotator quoted something the run never read, so the Blixen side of this
            # pair cannot be measured at all
            unlocatable.append(unit.key)

        cited, cover, exact = 0, 0.0, False
        for task in asking:
            spans = spans_per_task[task["id"]]
            for pair in task["committed"]:
                if not _cites(pair, unit):
                    continue
                cited += 1
                cover = max(cover, _cover(pair, spans))
                exact = exact or _identical(pair, spans)
                if _reaches(_cover(pair, spans), min_overlap):
                    matched.add((task["id"], pair.get("pair_id")))
        # Four outcomes, and the middle one is the reason they are kept apart:
        #   missed     -- the right verse was never cited in any task that showed it
        #   verse_only -- the right verse was cited, but pointed at from elsewhere in
        #                 the window rather than at the passage the annotator recorded.
        #                 A real achievement, a lesser one.
        #   found      -- right verse, and the span reaches the overlap threshold
        #   not_run    -- no task of this run showed the passage
        # A pair whose quote cannot be located falls to `found` on the verse alone,
        # because the B side cannot be checked -- see quote_not_located.
        if not asking:
            status = "not_run"
        elif not cited:
            status = "missed"
        elif not _reaches(cover, min_overlap):
            status = "verse_only"
        else:
            status = "found"
        detail.append({"key": unit.key, "prefix": unit.prefix, "story": unit.story,
                       "book": unit.book, "page": unit.page,
                       "reference": unit.reference, "relation": unit.relation,
                       "status": status, "n_citing_pairs": cited,
                       "best_cover": round(cover, 4), "exact": exact,
                       "quote_located": bool(asking),
                       "n_tasks_showing": len(asking),
                       "n_rows": len(unit.row_ids)})

    total = len(detail)
    found = sum(1 for entry in detail if entry["status"] == "found")
    verse_only = sum(1 for entry in detail if entry["status"] == "verse_only")
    missed = sum(1 for entry in detail if entry["status"] == "missed")
    not_run = sum(1 for entry in detail if entry["status"] == "not_run")

    # The ladder is over every pair, so a pair in a task this run never set -- or whose
    # quote could not be found in the window -- reaches no rung. One denominator
    # throughout: a pair that was not looked for has not been found.
    ladder = {label: sum(1 for entry in detail
                         if _reaches(entry["best_cover"], threshold))
              for label, threshold in LADDER}
    ladder["the span identical to it"] = sum(1 for entry in detail if entry["exact"])
    verse_cited = total - missed - not_run
    # Found on the verse alone, because the passage the annotator quoted is not in the
    # window at all and the Blixen side cannot be measured. Counted in `found`, named
    # here so the number above the ladder is not read as a contradiction of it.
    unmeasured = sum(1 for entry in detail if entry["status"] == "found"
                     and not entry["quote_located"])

    def breakdown(key) -> dict:
        buckets: dict[str, Counter] = defaultdict(Counter)
        for entry in detail:
            buckets[key(entry)][entry["status"]] += 1
        return {name: dict(counts) for name, counts in sorted(buckets.items())}

    extras = sum(1 for task in tasks for pair in task["committed"]
                 if (task["id"], pair.get("pair_id")) not in matched)

    return {
        "pairs": detail, "total": total, "found": found, "verse_only": verse_only,
        "missed": missed, "not_run": not_run, "verse_cited": verse_cited,
        "coverage": found / total if total else None,
        "coverage_with_verse_only": verse_cited / total if total else None,
        "min_overlap": min_overlap,
        "ladder": ladder,
        "n_tasks": len(tasks),
        "n_tasks_showing": len(showing),
        "found_unmeasured": unmeasured,
        "quote_not_located": unlocatable,
        "n_rows": len(rows),
        "n_pairs": len(all_units),
        "n_excluded_pairs": len(all_units) - len(units),
        "shown_as_example": sorted(shown & known_ids),
        "example_not_in_benchmark": orphaned,
        "by_relation": breakdown(lambda entry: entry["relation"] or "unlabelled"),
        "by_story": breakdown(lambda entry: entry["story"] or "unlabelled"),
        "extra_pairs": extras,
    }


def print_coverage(result: dict) -> None:
    """The coverage report, in the house style."""
    print("\nbenchmark coverage")
    print("-" * RULE)
    if result.get("example_not_in_benchmark"):
        for row_id in result["example_not_in_benchmark"]:
            print(f"  !! the prompt's worked example ({row_id}) is not a row in this "
                  f"benchmark, so no row was excluded for it. If that pair is being "
                  f"scored, the coverage below is optimistic.")
    if not result["total"]:
        if result.get("n_excluded_pairs"):
            print(f"  every one of the {result['n_pairs']} pair(s) in the benchmark was "
                  f"shown to the model as the worked example, so nothing is left to "
                  f"score.")
            print("  Add more rows to the benchmark file, or point the harness at a "
                  "different example.")
        else:
            print("  no benchmark pairs")
        return

    total = result["total"]
    print(f"  {result['n_rows']} row(s) in the benchmark are {result['n_pairs']} "
          f"pair(s) to score: one row each")
    if result.get("n_excluded_pairs"):
        print(f"  {result['n_excluded_pairs']} pair(s) were shown to the model as the "
              f"worked example and are excluded from the shares below")

    # The ladder, which is the point of the section: how much of the passage the
    # annotator recorded the agent's own Blixen span actually reaches.
    footer = "the right verse cited at all"
    width = max(len(label) for label in list(result["ladder"]) + ["rule", footer])
    header = f"  {'rule':{width}s}  {'pairs':>9s}  {'share':>6s}"
    print("\n  the agent's span, against the passage the annotator recorded")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, count in result["ladder"].items():
        print(f"  {label:{width}s}  {count:>4d}/{total:<4d}  "
              f"{count / total:>6.3f}")
    print("  " + "-" * (len(header) - 2))
    print(f"  {footer:{width}s}  "
          f"{result['verse_cited']:>4d}/{total:<4d}  "
          f"{result['verse_cited'] / total:>6.3f}   (whatever span, or none)")

    if result["min_overlap"]:
        print(f"\n  counted as found: the right verse, and a span covering at least "
              f"{result['min_overlap']:.0%} of the passage")
    print(f"  coverage           "
          f"{'-' if result['coverage'] is None else format(result['coverage'], '.3f')} "
          f"({result['found']}/{total})")
    print(f"  missed             {result['missed']:>4d}  right verse never cited")
    print(f"  cited, span short  {result['verse_only']:>4d}  right verse, span does not "
          f"reach the passage")
    if result["not_run"]:
        print(f"  not shown          {result['not_run']:>4d}  pairs whose passage no "
              f"task of this run put in front of the model")
    if result.get("found_unmeasured"):
        print(f"  {result['found_unmeasured']:>d} of the {result['found']} are counted "
              f"on the verse alone: the passage the annotator quoted is not in the "
              f"window, so the Blixen side cannot be measured")

    print("\n  by relation")
    for relation, counts in result["by_relation"].items():
        n = sum(counts.values())
        print(f"    {relation:18s} {counts.get('found', 0):>4d}/{n:<4d}")

    if len(result["by_story"]) > 1:
        print("\n  by story")
        for story, counts in result["by_story"].items():
            n = sum(counts.values())
            print(f"    {story[:30]:32s} {counts.get('found', 0):>4d}/{n:<4d}")

    print(f"\n  tasks: {result['n_tasks']} in the run, "
          f"{result['n_tasks_showing']} of them showing at least one benchmark pair")
    print("  pairs the agent committed that match no benchmark pair: "
          f"{result['extra_pairs']}  (expected: the benchmark is not exhaustive)")
    if result["quote_not_located"]:
        print("  pairs whose quoted passage is not in the text this run showed: "
              f"{len(result['quote_not_located'])}")
        for key in result["quote_not_located"][:8]:
            print(f"    {key}")
