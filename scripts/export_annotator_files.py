#!/usr/bin/env python
"""Write the two sheets the annotators read

    python -m scripts.export_annotator_files --run-id windows2

The first sheet is every extracted pair, after removing the repeats (the same Blixen
text at the same place against the same verse, committed twice because the windows
overlap) and folding continuous verse runs back into one pair. The second is fifteen
rows drawn from the pairs that matched the benchmark under neither mode, chosen to
cover as many stories and Bible books as possible so the annotators see the range of
what the agent produced rather than a slice of one story.

Columns, both sheets:
    pair_id          P0001 upwards, assigned over the whole set so the fifteen can be
                     found in the first sheet
    blixen_page      the page(s) the extracted fragment covers
    blixen_text      the fragment the agent committed
    blixen_context   the sentence before + the citing sentence(s) + the sentence after
    bible_verse      the verse text from the corpus
    bible_location   the verse reference
    matched          did it match a benchmark pair under "verse in range" (the looser
                     mode, so False means it matched neither)

The first sheet puts the unmatched rows first and the matched ones at the end; each
block stays in reading order. The fifteen-row sheet is all False by construction.

Output goes into the run directory, next to the records it is derived from. It holds
the copyrighted work, so it lives under the gitignored data directory like the rest.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.annotator_export import build_rows, select_batches, write_rows
from tools.benchmark import load_benchmark
from tools.chunks import load_pages
from tools.corpus import Corpus
from tools.intertext import HarnessConfig, enable_utf8_stdout, model_slug
from tools.intertext_report import load_records
from tools.pair_eval import _matches, benchmark_pairs, extracted_pairs
from tools.paths import ANNOTATIONS, DATA


def main() -> None:
    enable_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path,
                        default=DATA / "LLM_annotations" / "intertext",
                        help="where runs are written")
    parser.add_argument("--run-id", required=True, help="which run to export")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--benchmark", type=Path,
                        default=ANNOTATIONS / "benchmark.json")
    parser.add_argument("--pages", type=Path,
                        default=ANNOTATIONS / "Blixen_pages.json")
    parser.add_argument("--count", type=int, default=15,
                        help="rows in each unmatched sheet (default: 15)")
    parser.add_argument("--batch", type=int, default=1,
                        help="which batch of unmatched rows to write (default: 1); batch "
                             "2 continues where batch 1 stopped, and so on")
    args = parser.parse_args()

    run_dir = args.out_dir / model_slug(HarnessConfig(model=args.model)) / args.run_id
    if not run_dir.exists():
        raise SystemExit(f"no run at {run_dir}")
    records = load_records(run_dir)
    rows = load_benchmark(args.benchmark)
    pages = load_pages(args.pages)
    books = {(record.get("chunk_a") or {}).get("id", "").split(":", 1)[1]
             for record in records
             if (record.get("chunk_a") or {}).get("id", "").startswith("book:")}

    units = benchmark_pairs(rows, books)
    extracted = extracted_pairs(records, books)
    # the loosest mode: a pair that fails this fails "exact verses" too
    matched = {pair for pair in extracted
               if any(_matches("verse in range", pair, unit) for unit in units)}
    keys = {(pair.text, pair.pages, pair.book, pair.chapter, pair.first, pair.last)
            for pair in matched}

    every, problems = build_rows(records, rows, books, Corpus.load(), pages,
                                 matched_keys=keys)
    print(f"extracted pairs: {problems['rows']} over {len(problems['stories'])} "
          f"stories and {len(problems['books'])} books")
    print(f"  matched under verse in range: {len(matched)}; "
          f"not matched: {len(every) - len(matched)}")
    if problems["unplaced"]:
        print(f"  {problems['unplaced']} pair(s) could not be placed in a story")
    path = write_rows(every, run_dir / "annotator_all.csv")
    print(f"wrote {path}")

    if args.batch < 1:
        raise SystemExit("--batch starts at 1")
    pool = [row for row in every if not row.matched]
    batches = select_batches(pool, args.count, args.batch)
    chosen = batches[args.batch - 1]
    suffix = "" if args.batch == 1 else chr(ord("a") + args.batch - 1)
    print(f"unmatched pairs: {len(pool)}; batch {args.batch} takes {len(chosen)} "
          f"covering {len({r.story for r in chosen})} stories and "
          f"{len({r.book for r in chosen})} books")
    path = write_rows(chosen, run_dir / f"annotator_unmatched_{len(chosen)}{suffix}.csv")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
