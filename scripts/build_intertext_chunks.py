#!/usr/bin/env python
"""Write, and check, the run spec for the intertextuality harness

    python -m scripts.build_intertext_chunks --check
    python -m scripts.build_intertext_chunks --from-benchmark

The spec is the list of tasks to run: one entry per distinct (book, page) the verified
pairs cover, where the reusing text is that page of the work plus the page before and
the page after. The window is context, not an answer -- the reference being looked for
never enters the prompt and is only used afterwards to score what came back.

--check reads the benchmark and verifies every row against the corpus and the pages
before anything depends on it: each reference exists and the verse text matches what
the corpus holds there, and each quoted passage is really on the page its id names. It
exits non-zero if any row fails, so it can gate a run.

To add a unit by hand rather than deriving one from the benchmark, point at text in the
annotations folder outside this repository (it is copyrighted and must not be
committed):

    {"unit_id": "sff_droemmerne", "book": "1mos", "kind": "blixen",
     "title": "Drømmerne", "path": "../data-annotations/droemmerne.txt"}

then run with the same --spec. Nothing else changes: the harness reads the unit's text,
hashes it into the task key, and treats it like any other unit.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.benchmark import (load_benchmark, print_validation, spec_from_benchmark,
                             validate)
from tools.chunks import load_pages, save_spec
from tools.corpus import Corpus
from tools.intertext import enable_utf8_stdout
from tools.paths import ANNOTATIONS, DATA

DEFAULT_SPEC = DATA / "LLM_annotations" / "intertext" / "spec.json"
DEFAULT_BENCHMARK = ANNOTATIONS / "benchmark.json"
DEFAULT_PAGES = ANNOTATIONS / "Blixen_pages.json"


def main() -> None:
    enable_utf8_stdout()          # Danish book names on a GBK console
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="verify the benchmark against the corpus and the pages, "
                             "then stop")
    parser.add_argument("--from-benchmark", action="store_true",
                        help="build the spec from the verified benchmark")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK,
                        help=f"the verified pairs (default: {DEFAULT_BENCHMARK})")
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES,
                        help=f"the page-to-text file (default: {DEFAULT_PAGES})")
    parser.add_argument("--title", default="side",
                        help="what a page is called in the reference list")
    parser.add_argument("--out", type=Path, default=DEFAULT_SPEC,
                        help=f"spec to write (default: {DEFAULT_SPEC})")
    args = parser.parse_args()

    if not (args.check or args.from_benchmark):
        parser.error("give --check to verify the benchmark, or --from-benchmark to "
                     "write the spec from it")

    if args.check:
        corpus = Corpus.load()
        rows = load_benchmark(args.benchmark)
        raw = json.loads(args.benchmark.read_text(encoding="utf-8"))
        result = validate(rows, corpus, load_pages(args.pages), raw)
        print_validation(result)
        sys.exit(1 if result["problems"] else 0)

    rows = load_benchmark(args.benchmark)
    spec = spec_from_benchmark(rows, args.pages, title=args.title,
                               relative_to=args.out.parent)
    path = save_spec(spec, args.out)
    books = sorted({unit["book"] for unit in spec["units"]})
    print(f"wrote {path}: {len(spec['units'])} task(s) from {len(rows)} verified "
          f"pair(s), over {len(books)} book(s)")
    print(f"  books: {', '.join(books)}")
    print(f"  next:  python -m scripts.run_intertext --spec {path} --toy 2")
    print(f"         python -m scripts.run_intertext --spec {path} --limit 3")
    print("  then:  python -m scripts.run_intertext_report --coverage")


if __name__ == "__main__":
    main()
