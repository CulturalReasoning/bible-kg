#!/usr/bin/env python
"""Run best-worst-scaling annotation of Blixen-Bible pairs with an LLM

    python -m scripts.run_llm_bws --round agent_round --backend deepseek
    python -m scripts.run_llm_bws --round agent_round --backend anthropic
    python -m scripts.run_llm_bws --round em_round --input PATH --backend both
    python -m scripts.run_llm_bws --round agent_round --toy
    python -m scripts.run_llm_bws --round agent_round --limit 10 --overwrite

A round is one blank BWS file sent out for annotation. Every output for a round
is kept in --out-dir/<round>/: one <model>/ folder with raw/ and parsed/
answers and the result CSVs, plus round.json recording the input file (with
its SHA-256) and the human sheet the round belongs to. A round folder refuses
a different input file, so two blank files can never be mixed in one round.

Reads ANNOTATIONS/bws_tuples.csv by default (four rows per tuple). For every
tuple the LLM chooses the pair with the most convincing intertextual
relationship (BEST) and the least convincing one (WORST), following the
best-worst scaling method.

Already-answered tuples are skipped on rerun unless --overwrite is set, so a
crashed run can simply be restarted. DEEPSEEK_API_KEY is needed for --backend
deepseek; --backend anthropic (default model claude-fable-5-2) uses
ANTHROPIC_API_KEY or another credential the Anthropic SDK can resolve.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.bws import (ANTHROPIC_BASE_URL, ANTHROPIC_MAX_TOKENS, ANTHROPIC_MODEL,
                       BACKENDS, DEFAULT_WORKERS, DEEPSEEK_MODEL, MUNIN_MODEL,
                       run_llm_bws)
from tools.paths import LLM_ANNOTATIONS
from tools.rounds import RoundInputMismatch, resolve_round_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", dest="round_name", required=True,
                        help="round name; all output goes to --out-dir/<round>/")
    parser.add_argument("--input", type=Path, default=None,
                        help="blank BWS CSV to annotate (default: ANNOTATIONS/bws_tuples.csv)")
    parser.add_argument("--out-dir", type=Path, default=LLM_ANNOTATIONS,
                        help="base directory for the round folders "
                             "(default: data/LLM_annotations)")
    parser.add_argument("--backend", choices=(*BACKENDS, "both", "all"),
                        default="deepseek",
                        help="which LLM(s) to use: one backend, 'both' = munin + "
                             "deepseek, 'all' = every backend (default: deepseek)")
    parser.add_argument("--munin-model", default=MUNIN_MODEL,
                        help="huggingface name or local directory path of the "
                             "model for --backend munin")
    parser.add_argument("--deepseek-model", default=DEEPSEEK_MODEL,
                        help="model id for --backend deepseek")
    parser.add_argument("--anthropic-model", default=ANTHROPIC_MODEL,
                        help="model id for --backend anthropic "
                             f"(default: {ANTHROPIC_MODEL})")
    parser.add_argument("--anthropic-base-url", default=ANTHROPIC_BASE_URL,
                        help="Anthropic API base URL for --backend anthropic "
                             f"(default: {ANTHROPIC_BASE_URL}); override for a "
                             "gateway")
    parser.add_argument("--limit", type=int, default=0,
                        help="annotate at most this many pending tuples")
    parser.add_argument("--toy", nargs="?", const=2, type=int, metavar="N",
                        help="save and print the first N prompts without loading "
                             "any model or calling any API (default 2)")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-annotate tuples that already have a saved response")
    parser.add_argument("--timeout", type=int, default=300,
                        help="API request timeout in seconds (deepseek/anthropic)")
    parser.add_argument("--max-new-tokens", type=int, default=1024,
                        help="max generated tokens per answer (munin only)")
    parser.add_argument("--anthropic-max-tokens", type=int,
                        default=ANTHROPIC_MAX_TOKENS,
                        help="max output tokens per answer for --backend anthropic "
                             f"(default: {ANTHROPIC_MAX_TOKENS})")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="concurrent API requests for deepseek/anthropic "
                             f"(default: {DEFAULT_WORKERS})")
    args = parser.parse_args()

    if args.backend == "all":
        backends = BACKENDS
    elif args.backend == "both":
        backends = ("munin", "deepseek")
    else:
        backends = (args.backend,)
    try:
        round_dir = resolve_round_dir(args.out_dir, args.round_name)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"round folder: {round_dir}", flush=True)
    try:
        run_llm_bws(args.input, round_dir, backends,
                    munin_model=args.munin_model,
                    deepseek_model=args.deepseek_model,
                    anthropic_model=args.anthropic_model,
                    anthropic_base_url=args.anthropic_base_url,
                    limit=args.limit, toy=args.toy, overwrite=args.overwrite,
                    timeout=args.timeout, max_new_tokens=args.max_new_tokens,
                    anthropic_max_tokens=args.anthropic_max_tokens,
                    workers=args.workers)
    except RoundInputMismatch as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
