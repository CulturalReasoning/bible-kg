#!/usr/bin/env python
"""Write, and check, a run spec that covers the work story by story instead of page by page

    python -m scripts.build_intertext_windows --check
    python -m scripts.build_intertext_windows --write

The page-based spec sets the agent only the pages the benchmark happens to annotate --
152 tasks, covering exactly the (book, page) pairs somebody has already looked at. This
one is the wider search: every story of the work is cut into overlapping windows, and
each window is set against each of the chosen books. Nothing about the benchmark enters
it, so it can find reuse the benchmark does not list, which is the point.

WINDOWS

A window is a run of whole sentences, about `--window` words long, with the next one
starting `--stride` words before the previous ended -- 2,000 and 1,000 by default, so
consecutive windows share about half their text. Sentences are never cut, and a window
never spans two stories. Both properties are checked here before a run depends on them.

BOOKS

`--books` are the Bible books each window is set against. Crossing every window with
every book multiplies: 155 windows against five books is 775 tasks, against all 24 books
of the benchmark it would be 3,720. The default five carry 69% of the benchmark's
annotations (matt 38%, 1mos 13%, luk 7%, aab 6%, joh 5%).

Output goes under the gitignored run directory; nothing derived from the annotations is
written, and the annotations are only ever read.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.chunks import load_pages, save_spec
from tools.corpus import Corpus
from tools.intertext import enable_utf8_stdout
from tools.paths import ANNOTATIONS, DATA
from tools.windows import (build_window_chunk, check_windows, slugify, stories,
                           windows)

DEFAULT_PAGES = ANNOTATIONS / "Blixen_pages.json"
DEFAULT_OUT = DATA / "LLM_annotations" / "intertext" / "spec-windows.json"
#: the books carrying most of the benchmark's annotations, most frequent first
DEFAULT_BOOKS = "matt,1mos,luk,aab,joh"
RULE = 72


def main() -> None:
    enable_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="detect the stories, cut the windows and verify them, then "
                             "stop")
    parser.add_argument("--write", action="store_true", help="write the run spec")
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES,
                        help=f"the page-to-text file (default: {DEFAULT_PAGES})")
    parser.add_argument("--books", default=DEFAULT_BOOKS,
                        help=f"comma-separated book codes (default: {DEFAULT_BOOKS})")
    parser.add_argument("--window", type=int, default=2000, metavar="WORDS",
                        help="words per window before the sentence that overshoots it "
                             "(default: 2000)")
    parser.add_argument("--overlap", type=float, default=0.5, metavar="SHARE",
                        help="how much of a window the next one repeats (default: 0.5)")
    parser.add_argument("--title", default="side",
                        help="what a page is called in the reference list")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"spec to write (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    if not (args.check or args.write):
        parser.error("give --check to verify the windows, or --write to write the spec")
    if not 0.0 < args.overlap < 1.0:
        parser.error("--overlap is a share between 0 and 1, not counting the ends")
    stride = int(round(args.window * (1.0 - args.overlap)))

    corpus = Corpus.load()
    books = [book.strip() for book in args.books.split(",") if book.strip()]
    unknown = [book for book in books if book not in corpus.book_names]
    if unknown:
        parser.error(f"unknown book code(s) {unknown}; the corpus holds "
                     f"{len(corpus.book_names)} books, e.g. "
                     f"{', '.join(sorted(corpus.book_names)[:6])}")

    pages = load_pages(args.pages)
    found = stories(pages)
    built = {story.slug: windows(story, target=args.window, stride=stride)
             for story in found}
    result = check_windows(found, built, target=args.window)

    print(f"\nthe work as {len(found)} stories, from {args.pages.name}")
    print("-" * RULE)
    print(f"  {'story':30s} {'pages':>11s} {'words':>8s} {'windows':>8s} {'words each':>13s}")
    for story in found:
        runs = built[story.slug]
        words = sum(len(story.text[start:end].split()) for _, start, end in story.pages)
        sizes = [run.words for run in runs] or [0]
        print(f"  {story.title[:30]:30s} {f'{story.lo}..{story.hi}':>11s} {words:>8,d} "
              f"{len(runs):>8d} {f'{min(sizes)}-{max(sizes)}':>13s}")
    total = sum(len(runs) for runs in built.values())
    print(f"  {'':30s} {'':>11s} {sum(len(page.split()) for page in pages.values()):>8,d} "
          f"{total:>8d}")

    stats = result["stats"]
    overlap = stats["overlap"]
    print(f"\n  window {args.window} words, stride {stride}, overlap "
          f"{min(overlap):.2f}-{max(overlap):.2f} of a window")
    print(f"  every window begins and ends at a sentence end, and the windows of a "
          f"story cover it end to end")
    for problem in result["problems"][:12]:
        print(f"  !! {problem}")
    if result["problems"]:
        print(f"\n  {len(result['problems'])} problem(s); nothing written")
        sys.exit(1)

    print(f"\n  {'book':8s} {'verses':>8s}")
    for book in books:
        print(f"  {book:8s} {sum(1 for v in corpus if v.book == book):>8,d}")
    tasks = total * len(books)
    print(f"\n  {total} windows x {len(books)} books = {tasks} task(s)")
    print(f"  for comparison, the page-based spec is 152")

    if not args.write:
        print("\n  --check only; nothing written")
        return

    import os
    source = args.pages
    if not source.is_absolute():
        try:
            source = Path(os.path.relpath(source.resolve(), args.out.parent.resolve()))
        except ValueError:                       # different drives: nothing relative
            source = source.resolve()
    units = []
    for story in found:
        for run in built[story.slug]:
            for book in books:
                units.append({
                    "unit_id": f"w{slugify(story.slug)}{run.index:02d}-{book}",
                    "book": book, "kind": "window", "path": str(source),
                    "story": story.slug, "index": run.index,
                    "start": run.start, "end": run.end, "title": args.title,
                })
    path = save_spec({"version": 1, "units": units}, args.out)
    print(f"\nwrote {path}: {len(units)} task(s)")
    print(f"  next:  python -m scripts.run_intertext --spec {path} --run-id windows1 --toy 1")
    print(f"         python -m scripts.run_intertext --spec {path} --run-id windows1 --limit 2")


if __name__ == "__main__":
    main()
