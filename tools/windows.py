"""The work's stories, and the windows its text is read in

The page file holds the work page by page with no structure in it. The structure is
recovered from the text: a story begins on the page whose text opens with the story's
title set in capitals, and those pages tile the book exactly -- seven stories, every
page in one of them, none shared. Two details make the detection awkward and are worth
knowing before changing it: the title is followed on the same line by the first chapter
number (`VEJENE OMKRING PISA I. Lugteflasken`) and by the first letter of the opening
word, set as a drop cap (`DIGTEREN D er er en Ring`), so both have to come off the end
of a match.

A window is a run of whole sentences: about `target` words, the next one starting
`stride` words before the previous one ended, so consecutive windows overlap by roughly
half. Sentences are never cut -- a window ends at the sentence that takes it past the
target, not at the word that does -- and a window never crosses a story boundary, since
a story is the unit of context and a window spanning two of them would put two unrelated
texts in one prompt.

The page breaks are kept in the text (`build_window_chunk` cuts the window into one
segment per page it crosses), because the benchmark files every annotation against a
page and a committed span has to be readable as one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .chunks import Chunk, chunk_from_segments

WINDOW_BUILDER = "story-window-v1"

#: A story opens on a page whose first words are its title in capitals.
OPENING = re.compile(r"^[A-ZÆØÅ][A-ZÆØÅ\s'’\-]{3,}")
#: ...and the title is followed by an optional chapter number and the drop cap of the
#: first word, both of which belong to the text rather than to the title.
TRAILING = re.compile(r"^(?:[IVX]+|[A-ZÆØÅ])$")

#: A sentence ends at . ! or ? and any closing quotation marks after it, then space.
#: Danish closes dialogue with », so a sentence can end »Ja,« sagde han. -- the « there
#: must NOT end a sentence, which is why the mark is only looked for after . ! or ?.
SENTENCE_END = re.compile(r"[.!?][»«\"'’”]*\s")

#: A full stop that ends an abbreviation or an ordinal is not a sentence end. Both
#: would otherwise cut a sentence in half at a window boundary.
ABBREVIATIONS = {
    "f.eks", "bl.a", "dvs", "osv", "m.fl", "m.m", "mm", "jfr", "ca", "no", "hr", "dr",
    "prof", "st", "skt", "joh", "matth", "luk", "mark", "kap", "v", "ved", "se", "jf",
    "etc", "div", "evt", "mv", "iflg", "vedr", "ang", "bd", "fig", "tab", "s.d",
}
ORDINAL = re.compile(r"^[IVXLC]+$|^\d+$|^[A-ZÆØÅ]$")


@dataclass(frozen=True)
class Story:
    """One story of the work: where it starts and ends in the page file, and its text."""

    slug: str
    title: str               #: as it is printed, in capitals
    lo: int                  #: first page
    hi: int                  #: last page
    text: str
    pages: tuple[tuple[int, int, int], ...]   #: (page, start, end) offsets into `text`


@dataclass(frozen=True)
class Window:
    """A run of whole sentences, as offsets into its story's text."""

    story: str
    index: int               #: 1-based, within the story
    start: int
    end: int
    first_sentence: int
    last_sentence: int
    words: int
    sentences: int

    @property
    def key(self) -> str:
        return f"{self.story}:{self.index:02d}"


def slugify(title: str) -> str:
    """`Vejene omkring Pisa` -> `vejeneomkringpisa`, matching the annotators' ids."""
    text = title.lower()
    for letter, ascii_ in (("æ", "ae"), ("ø", "oe"), ("å", "aa")):
        text = text.replace(letter, ascii_)
    return re.sub(r"[^a-z0-9]", "", text)


def _title_of(text: str) -> str:
    """The title a page opens with, with the chapter number and drop cap taken off."""
    match = OPENING.match(text)
    if not match:
        return ""
    words = match.group(0).split()
    while len(words) > 1 and TRAILING.match(words[-1]):
        words.pop()
    return " ".join(words)


def stories(pages: dict[int, str], sep: str = "\n\n") -> list[Story]:
    """The work's stories, in reading order.

    The text of a story is its pages joined by a blank line, exactly as the page-based
    setting joined them, so a window's offsets mean the same thing in both.
    """
    ordered = sorted(p for p in pages if pages[p].strip())
    if not ordered:
        raise ValueError("the page file is empty")

    starts = []
    for page in ordered:
        title = _title_of(pages[page])
        # a title is at least one word of real length; `VIII.` opening a page is a
        # chapter number, not a story
        if title and any(len(word) > 2 and not ORDINAL.match(word) for word in title.split()):
            starts.append((page, title))
    if not starts:
        raise ValueError("no page opens with a title in capitals; the page file or the "
                         "detection rule has changed")

    found = []
    for i, (page, title) in enumerate(starts):
        hi = starts[i + 1][0] - 1 if i + 1 < len(starts) else ordered[-1]
        span = [p for p in ordered if page <= p <= hi]
        parts, offsets, cursor = [], [], 0
        for p in span:
            parts.append(pages[p])
            offsets.append((p, cursor, cursor + len(pages[p])))
            cursor += len(pages[p]) + len(sep)
        found.append(Story(slug=slugify(title), title=title, lo=page, hi=hi,
                           text=sep.join(parts), pages=tuple(offsets)))
    return found


def sentences(text: str) -> list[tuple[int, int]]:
    """The (start, end) of every sentence in `text`, covering it end to end."""
    spans, cursor = [], 0
    for match in SENTENCE_END.finditer(text):
        end = match.end() - (len(match.group(0)) - len(match.group(0).rstrip()))
        tail = text[cursor:end].rstrip()
        token = re.split(r"[\s(»«\"]+", tail)[-1].rstrip(".!?»«\"'’")
        if token.lower() in ABBREVIATIONS or ORDINAL.match(token):
            continue                       # an abbreviation or an ordinal, not an end
        spans.append((cursor, end))
        cursor = end
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return [(start, end) for start, end in spans if text[start:end].strip()]


def windows(story: Story, target: int = 2000, stride: int = 1000) -> list[Window]:
    """Sentence-aligned windows over one story, overlapping by about `stride` words.

    "Be loose" is the rule: a window takes sentences until it has reached `target`
    words, so it always overshoots rather than cutting one. The next window starts
    where roughly `stride` words of the current one are still to come, which is what
    makes the overlap about half.
    """
    if target <= 0 or stride <= 0:
        raise ValueError("target and stride are word counts and must be positive")
    if stride >= target:
        raise ValueError(f"stride {stride} must be smaller than target {target}, or the "
                         f"windows would not overlap")
    spans = sentences(story.text)
    if not spans:
        return []
    counts = [len(story.text[start:end].split()) for start, end in spans]

    out: list[Window] = []
    i = 0
    while i < len(spans):
        j, words = i, 0
        while j < len(spans) and words < target:
            words += counts[j]
            j += 1
        out.append(Window(story=story.slug, index=len(out) + 1,
                          start=spans[i][0], end=spans[j - 1][1],
                          first_sentence=i, last_sentence=j - 1,
                          words=words, sentences=j - i))
        if j >= len(spans):
            break
        # walk back from the end of this window until about `stride` words are left
        k, overlap = j - 1, counts[j - 1]
        while k - 1 >= i and overlap + counts[k - 1] <= stride:
            k -= 1
            overlap += counts[k]
        i = k if k > i else i + 1
    return out


#: a character a sentence can end on, for the boundary check below
SENTENCE_MARKS = ".!?»«\"'’”"


def check_windows(found: list[Story], built: dict[str, list[Window]],
                  target: int = 2000) -> dict:
    """Every property the windows are supposed to have, as a list of complaints.

    The windowing is a heuristic over punctuation, so the point of this is to say out
    loud what it produced rather than to trust it: that no window begins or ends inside
    a sentence, that the windows of a story run in order and cover it end to end, and
    that the overlap is the half that was asked for.
    """
    problems: list[str] = []
    stats = {"stories": len(found), "windows": 0, "words": 0, "overlap": []}

    covered_pages: dict[int, str] = {}
    for story in found:
        for page, _, _ in story.pages:
            if page in covered_pages:
                problems.append(f"page {page} is in both {covered_pages[page]} and "
                                f"{story.slug}")
            covered_pages[page] = story.slug

    for story in found:
        runs = built.get(story.slug, [])
        stats["windows"] += len(runs)
        stats["words"] += story.text.count(" ") + 1
        if not runs:
            problems.append(f"{story.slug}: no windows")
            continue

        for i, run in enumerate(runs):
            head, tail = story.text[run.start:run.start + 1], story.text[run.end - 1:run.end]
            if run.start and story.text[run.start - 1] not in SENTENCE_MARKS + " \n":
                problems.append(f"{story.slug} w{run.index}: begins inside a sentence "
                                f"({story.text[run.start - 30:run.start + 20]!r})")
            if not tail.strip() or tail not in SENTENCE_MARKS:
                problems.append(f"{story.slug} w{run.index}: ends without a sentence end "
                                f"({story.text[run.end - 30:run.end + 20]!r})")
            if head.strip() and head.islower():
                problems.append(f"{story.slug} w{run.index}: begins mid-word")
            if run.words < target and i != len(runs) - 1:
                problems.append(f"{story.slug} w{run.index}: {run.words} words, short of "
                                f"the {target} target and not the last window")

        for before, after in zip(runs, runs[1:]):
            if after.start <= before.start:
                problems.append(f"{story.slug}: w{after.index} does not start after "
                                f"w{before.index}")
            if after.start > before.end:
                problems.append(f"{story.slug}: {after.start - before.end} characters "
                                f"between w{before.index} and w{after.index} are in no "
                                f"window")
            stats["overlap"].append((before.end - after.start) / (before.end - before.start))

        if runs[0].start != 0:
            problems.append(f"{story.slug}: the text before the first window is in none")
        if runs[-1].end != len(story.text):
            problems.append(f"{story.slug}: the text after the last window is in none")

    return {"problems": problems, "stats": stats}


def build_window_chunk(story: Story, start: int, end: int, index: int,
                       title: str = "side") -> Chunk:
    """One window as a string, cut into a segment per page it crosses.

    The cuts fall where the pages do, so a committed span still resolves to the pages
    it covers -- the benchmark files every annotation against a page, and a pair that
    cannot be read back as a page is a pair nobody can check against it.
    """
    if not 0 <= start < end <= len(story.text):
        raise ValueError(f"{story.slug}: window {index} is [{start}, {end}), outside the "
                         f"story's {len(story.text)} characters")
    segments, refs = [], []
    for page, page_start, page_end in story.pages:
        piece_start = max(start, page_start)
        piece_end = min(end, page_end)
        if piece_end <= piece_start:
            continue
        segments.append(story.text[piece_start:piece_end])
        refs.append(f"{title} {page}")
    if not segments:
        raise ValueError(f"{story.slug}: window {index} covers no page")
    return chunk_from_segments(
        chunk_id=f"window:{story.slug}:{index:02d}", kind="blixen",
        segments=segments, refs=refs, builder=WINDOW_BUILDER, sep="\n\n")
