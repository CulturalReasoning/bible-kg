"""Chunks for the agentic intertextuality harness

Chunk A is one whole Bible book, the *source*. Chunk B is the text being checked
for reuse of that book -- the *reusing* text. Blixen is the later text, so Blixen
reuses the Bible: a committed pair reads "B quotes / paraphrases / alludes to A".

Verse text is used exactly as the corpus stores it. `tools.text.ortho` must not be
applied: it maps ``aa`` to ``å``, and both the Bible (GT1871 / NT1907) and Blixen's
text predate the 1948 reform, so normalising would make every offset index a
string the agent never saw.

Every chunk keeps a sorted `starts` tuple with a parallel `refs` tuple, so a
character offset maps back to a verse (`Salmernes Bog 23:1`) or a paragraph without
storing an offset->ref dict. That mapping is what lets a committed Bible span be
scored against the 189 gold references in `tools.gold`.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .corpus import Corpus

CHUNK_BUILDER = "verse-nl-v1"        #: book chunks: verses joined by CHUNK_SEP
UNIT_BUILDER = "paragraph-v1"        #: B-side units: paragraphs joined by blank line
CHUNK_SEP = "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def corpus_digest(corpus: Corpus) -> str:
    """A digest of the corpus *content*, not of the file.

    `data/all_verses_ot_nt.json` exists in two spellings (compact and indented)
    with byte-identical content, so hashing the file would report a spurious
    drift between two checkouts of the same corpus.
    """
    digest = hashlib.sha256()
    for verse in corpus:
        digest.update(f"{verse.book}\x1f{verse.chapter}\x1f{verse.verse}\x1f{verse.text}\x1e"
                      .encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class Chunk:
    """A contiguous text the agent reads whole, plus its offset -> source map."""

    id: str
    kind: str                       #: "book" | "blixen" | "placeholder"
    text: str
    starts: tuple[int, ...]         #: char offset where segment i begins
    refs: tuple[str, ...]           #: human-readable id per segment, parallel to starts
    builder: str
    sha256: str
    corpus_sha256: str | None = None

    def __len__(self) -> int:
        return len(self.text)

    def segment_at(self, offset: int) -> int:
        """Index of the segment containing `offset`."""
        index = bisect_right(self.starts, offset) - 1
        return min(max(index, 0), len(self.starts) - 1)

    def refs_for(self, start: int, end: int) -> list[str]:
        """Every source ref a span touches, e.g. ["1. Mosebog 1:1", "1. Mosebog 1:2"]."""
        if not self.starts or end <= start:
            return []
        first, last = self.segment_at(start), self.segment_at(end - 1)
        return list(self.refs[first:last + 1])

    def meta(self) -> dict:
        """The chunk's identity for the record and the content hash."""
        return {"id": self.id, "kind": self.kind, "builder": self.builder,
                "sha256": self.sha256, "n_chars": len(self.text),
                "n_segments": len(self.starts), "corpus_sha256": self.corpus_sha256}

    def as_payload(self) -> dict:
        """The chunk in full, so an isolated child needs no corpus and no spec."""
        return {"id": self.id, "kind": self.kind, "text": self.text,
                "starts": list(self.starts), "refs": list(self.refs),
                "builder": self.builder, "sha256": self.sha256,
                "corpus_sha256": self.corpus_sha256}

    @classmethod
    def from_payload(cls, payload: dict) -> "Chunk":
        chunk = cls(id=payload["id"], kind=payload["kind"], text=payload["text"],
                    starts=tuple(payload["starts"]), refs=tuple(payload["refs"]),
                    builder=payload["builder"], sha256=payload["sha256"],
                    corpus_sha256=payload.get("corpus_sha256"))
        if chunk.sha256 != sha256_text(chunk.text):
            raise ValueError(f"{chunk.id}: the text does not match its recorded sha256; "
                             f"the payload was altered in transit")
        return chunk


def chunk_from_segments(chunk_id: str, kind: str, segments: Sequence[str],
                        refs: Sequence[str], builder: str, sep: str = CHUNK_SEP,
                        corpus_sha256: str | None = None) -> Chunk:
    """Join `segments` into one string, recording where each starts."""
    if len(segments) != len(refs):
        raise ValueError(f"{chunk_id}: {len(segments)} segments but {len(refs)} refs")
    if not segments:
        raise ValueError(f"{chunk_id}: a chunk needs at least one segment")
    text = sep.join(segments)
    starts: list[int] = []
    cursor = 0
    for segment in segments:
        starts.append(cursor)
        cursor += len(segment) + len(sep)
    return Chunk(id=chunk_id, kind=kind, text=text, starts=tuple(starts),
                 refs=tuple(refs), builder=builder, sha256=sha256_text(text),
                 corpus_sha256=corpus_sha256)


def build_book_chunk(corpus: Corpus, book: str, sep: str = CHUNK_SEP) -> Chunk:
    """One whole book of the Bible as a single string, verses joined by `sep`."""
    verses = [v for v in corpus if v.book == book]
    if not verses:
        raise ValueError(f"no verses for book {book!r}")

    keys = [(v.chapter, v.verse) for v in verses]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise ValueError(f"{book}: verses are not in strictly ascending "
                         f"(chapter, verse) order; every offset would be wrong")

    text = sep.join(v.text for v in verses)
    if not unicodedata.is_normalized("NFC", text):
        raise ValueError(f"{book}: the corpus text is not NFC; a rebuild would "
                         f"silently change every offset")
    return chunk_from_segments(
        chunk_id=f"book:{book}", kind="book",
        segments=[v.text for v in verses],
        refs=[corpus.reference(v.index) for v in verses],
        builder=CHUNK_BUILDER, sep=sep, corpus_sha256=corpus_digest(corpus))


_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?»])\s+")


def build_unit_chunk(unit_id: str, text: str, kind: str = "blixen",
                     title: str = "") -> Chunk:
    """A B-side unit from raw text: paragraphs, or sentences if it has no breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError(f"{unit_id}: empty text")

    parts = [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]
    unit = "p" if len(parts) > 1 else "s"
    if len(parts) == 1:
        parts = [p.strip() for p in _SENTENCE.split(parts[0]) if p.strip()]

    label = title or unit_id
    return chunk_from_segments(
        chunk_id=unit_id, kind=kind, segments=parts,
        refs=[f"{label} {unit}{i:04d}" for i in range(1, len(parts) + 1)],
        builder=UNIT_BUILDER, sep="\n\n" if unit == "p" else " ")


# --------------------------------------------------------------------------
# the run spec: which books against which units
# --------------------------------------------------------------------------

PAGES_BUILDER = "page-window-v1"


def load_pages(path: Path) -> dict[int, str]:
    """Read the page-to-text file: one entry per page of the work, in reading order."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    pages: dict[int, str] = {}
    for entry in raw:
        page = int(entry["page"])
        if page in pages:
            raise ValueError(f"{path}: page {page} appears twice")
        pages[page] = entry["text"]
    if not pages:
        raise ValueError(f"{path}: no pages")
    return pages


def build_pages_chunk(pages: dict[int, str], page: int, title: str = "",
                      before: int = 1, after: int = 1) -> Chunk:
    """A window of pages centred on `page`, as one string.

    The reusing text is read as the page it was found on plus its neighbours, so the
    agent sees the passage in its discourse rather than cut down to the sentence the
    benchmark happens to quote. Each page stays a segment, so a committed span still
    resolves to the pages it covers.

    Edge pages and the three gaps in the file simply make the window shorter: a page
    that does not exist is left out rather than substituted.
    """
    if page not in pages:
        raise KeyError(f"page {page} is not in the page file")
    wanted = [p for p in range(page - before, page + after + 1) if p in pages]
    label = title or "side"
    return chunk_from_segments(
        chunk_id=f"pages:{page}", kind="blixen",
        segments=[pages[p] for p in wanted],
        refs=[f"{label} {p}" for p in wanted], builder=PAGES_BUILDER, sep="\n\n")


def load_spec(path: Path) -> dict:
    """Read the run spec: one entry per B-side unit, naming the book it pairs with."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("version") != 1:
        raise ValueError(f"{path}: unsupported spec version {spec.get('version')!r}")
    seen: set[str] = set()
    for unit in spec.get("units", []):
        required = ["unit_id", "book", "kind"]
        if unit.get("kind") == "pages":             # a window over the work's pages
            required += ["path", "page"]
        elif unit.get("kind") == "window":          # a span of one of its stories
            required += ["path", "story", "start", "end", "index"]
        elif unit.get("kind") != "placeholder":     # generated, so it has no source file
            required.append("path")
        for field in required:
            if field not in unit:
                raise ValueError(f"{path}: unit {unit.get('unit_id')!r} has no {field!r}")
        if unit["unit_id"] in seen:
            raise ValueError(f"{path}: duplicate unit_id {unit['unit_id']!r}")
        seen.add(unit["unit_id"])
        if "path" in unit:
            source = Path(unit["path"])
            unit["path"] = str(source if source.is_absolute() else (path.parent / source))
    return spec


def save_spec(spec: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_unit_chunk(unit: dict) -> Chunk:
    """Read a unit's text from disk and build its chunk.

    Three kinds: a `pages` unit is one page plus its neighbours, a `window` unit is a
    stretch of one story (see tools/windows.py), a `blixen` unit is a whole file. The
    first two read the work itself, so they must point outside the repository, into
    `paths.ANNOTATIONS`, which is read-only by convention: the text is copyrighted and
    must not be committed. Placeholder units are generated and live under the run
    directory, which `.gitignore` already excludes.
    """
    path = Path(unit["path"])
    if not path.exists():
        raise FileNotFoundError(f"{unit['unit_id']}: no text at {path}")
    if unit["kind"] in ("blixen", "window", "pages") and "data-annotations" not in path.parts:
        raise ValueError(
            f"{unit['unit_id']}: Blixen text must live in the annotations folder "
            f"(outside the repo), not at {path}")

    if unit["kind"] == "window":
        from .windows import build_window_chunk, stories
        found = {story.slug: story for story in stories(load_pages(path))}
        story = found.get(unit["story"])
        if story is None:
            raise ValueError(f"{unit['unit_id']}: no story {unit['story']!r} in {path}; "
                             f"it holds {sorted(found)}")
        return build_window_chunk(story, int(unit["start"]), int(unit["end"]),
                                  int(unit["index"]), title=unit.get("title", "side"))

    return build_unit_chunk(unit["unit_id"], path.read_text(encoding="utf-8"),
                            kind=unit["kind"], title=unit.get("title", ""))
