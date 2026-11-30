#!/usr/bin/env python
"""Run the agentic intertextuality protocol over Bible books against a reusing text

    python -m scripts.run_intertext --spec data/LLM_annotations/intertext/spec-windows.json
    python -m scripts.run_intertext --selfcheck          # the contract, no API calls
    python -m scripts.run_intertext --toy 3              # dump the first 3 prompts

Chunk A is one whole Bible book, the source. Chunk B is the text being checked for
reuse of that book. Blixen is the later text, so Blixen reuses the Bible: a committed
pair reads "B quotes / paraphrases / alludes to A". A pair is one *whole verse* of A
and the fragment of B that reuses it, so a passage of B drawing on several verses is
several pairs, one per verse.

Every pair the agent commits is gated -- the schema, which includes the whole-verse
rule on the A side, then a verbatim re-slice of both chunks, then the duplicate check
on the identity six-tuple -- and a task ends as match, no_match, or failed, never as a
silent empty result. Records land in
out_dir/<model>/<run-id>/tasks/, one self-contained JSON per task, so a later
adjudication pass needs no re-run.

THE SPEC

`--spec` is the run specification: a JSON file listing what to run, one entry per
task, each naming a book (chunk A comes from the corpus) and where chunk B's text
comes from. Write it with `python -m scripts.build_intertext_windows`. It holds the
*texts*, never the answers -- the benchmark is read only afterwards, to score what
came back, and never enters a prompt.

HOW A TASK IS RUN

A program is a file of instructions; a process is one running instance of it. Two
processes cannot see into each other's memory or settings -- to hand something from
one to the other you have to pass it through a file, the command line or an
environment variable.

Every task gets a process of its own. The parent writes the task -- the settings and
both chunk texts -- into a fresh temporary directory, starts a second interpreter on
this same script to run it, and reads back the record it leaves. That second process
gets an environment built from scratch rather than inherited: HOME, TEMP, APPDATA and
the XDG_* variables all point into the throwaway directory, so a task has no
configuration of yours to read and nothing left over from the task before it. This is
the paper's requirement that a task run "hermetically, with a fresh temporary home and
no inherited configuration".

It costs about a second of interpreter startup against a task that takes minutes, and
it buys two things: one task cannot affect another, and a task that takes its
interpreter down with it is recorded as failed instead of killing the run.

DEEPSEEK_API_KEY must be set unless --selfcheck or --toy is used; neither touches the
network.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.intertext import (BETA_BASE_URL, DEFAULT_BASE_URL, HarnessConfig,
                             RunConfig, dump_prompts, enable_utf8_stdout, run,
                             run_child, run_selfcheck)
from tools.paths import DATA

DEFAULT_SPEC = DATA / "LLM_annotations" / "intertext" / "spec-windows.json"


def main() -> None:
    enable_utf8_stdout()          # Danish book names would crash a GBK console
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC,
                        help=f"run spec listing the units (default: {DEFAULT_SPEC})")
    parser.add_argument("--out-dir", type=Path,
                        default=DATA / "LLM_annotations" / "intertext",
                        help="where runs are written")
    parser.add_argument("--run-id", default="run1",
                        help="run directory name; reuse it to resume")

    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help=f"API base url; {BETA_BASE_URL} also works")
    parser.add_argument("--strict", action="store_true",
                        help="ask the API to enforce the tool schemas")
    parser.add_argument("--thinking", choices=("enabled", "disabled"), default="enabled",
                        help="thinking mode is on by default at the API")
    parser.add_argument("--reasoning-effort", choices=("none", "low", "high", "max"),
                        default="high")
    parser.add_argument("--max-tokens", type=int, default=12000,
                        help="completion budget per turn, thinking included")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="has no effect in thinking mode; recorded either way")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--prompt-layout", choices=("split", "single"), default="split",
                        help="split keeps the cacheable prefix first")

    parser.add_argument("--workers", type=int, default=8,
                        help="concurrent tasks; each holds its thread for minutes")
    parser.add_argument("--limit", type=int, default=0,
                        help="run at most this many pending tasks")
    parser.add_argument("--timeout", type=int, default=180,
                        help="HTTP timeout per request, in seconds")
    parser.add_argument("--keep-temp", action="store_true",
                        help="keep each task's temporary home for inspection")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-run tasks that already have a record")
    parser.add_argument("--no-retry-failed", action="store_true",
                        help="do not re-attempt tasks recorded as failed")
    parser.add_argument("--allow-drift", action="store_true",
                        help="append to a run directory built with another config")

    parser.add_argument("--toy", nargs="?", const=2, type=int, metavar="N",
                        help="write and print the first N prompts; no API calls")
    parser.add_argument("--selfcheck", action="store_true",
                        help="exercise the gates, guards and failure paths offline")
    # Internal: how the parent hands a task to the child it spawns for it, and where
    # the child writes its record. Suppressed from --help because nobody should pass
    # them by hand, but they cannot be removed -- they ARE the process-per-task
    # mechanism above.
    parser.add_argument("--child", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child is not None:
        if args.out is None:
            parser.error("--child needs --out")
        sys.exit(run_child(args.child, args.out))

    if args.selfcheck:
        sys.exit(run_selfcheck())

    config = HarnessConfig(
        model=args.model, base_url=args.base_url, strict=args.strict,
        temperature=args.temperature, thinking=args.thinking,
        reasoning_effort=args.reasoning_effort, max_tokens=args.max_tokens,
        max_turns=args.max_turns, prompt_layout=args.prompt_layout)
    run_config = RunConfig(
        out_dir=args.out_dir, run_id=args.run_id, workers=args.workers,
        limit=args.limit, timeout=args.timeout, overwrite=args.overwrite,
        retry_failed=not args.no_retry_failed, allow_drift=args.allow_drift,
        keep_temp=args.keep_temp)

    if args.toy:
        dump_prompts(args.spec, config, run_config, args.toy)
        return

    run(args.spec, config, run_config)


if __name__ == "__main__":
    main()
