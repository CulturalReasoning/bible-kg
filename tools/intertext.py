"""The verifiable-grounding protocol for intertextuality detection

Given a chunk pair (A, B) the agent reads both texts whole and commits intertextual
pairs through six tools. A committed pair cites a fragment of A and a fragment of B
as exact character spans, plus a relation. Three gates guard every commit, and each
rejection is a structured message the agent can act on -- a silent rejection would
just burn turns.

HOW A TASK RUNS

    1. the model reads chunk A (the source book) and chunk B (the reusing text)
           both are in the prompt, whole
    2. the model identifies a candidate pair
           by reading. this happens in the model, not in any function here.
           -> it calls position_lookup to turn that observation into real offsets
    3. the model calls add_pair
           -> the three gates run here (see below)
           -> rejected: the reason goes back into the conversation and it retries
           -> accepted: the pair is committed NOW, not at submit
    4. the model calls submit with its verdict: "match" or "no_match"
    5. the harness records the outcome, the counters and the whole transcript

Steps 2 and 3 repeat as often as the agent likes. Nothing is recorded until step 3
accepts, and the model's closing prose is never read -- the task's answer is exactly
the committed set.

WHAT "TOOL CALLING" MEANS HERE

The model does not only produce text. It can produce a request -- "call
position_lookup with side=b and query=..." -- which the API returns to us instead of
prose. We run the function, append the result to the conversation, and ask again. So
the harness is a loop: the model asks, we answer, it asks again, until it submits.
The six tools:

    position_lookup(side, query)   where exactly does this text occur?
    position_lookup_batch          several of those at once
    add_pair(...)                  commit a pair -- WHERE THE THREE GATES RUN
    list_pairs()                   what have I committed so far?
    remove_pair(id)                revise an accepted pair
    submit(status)                 I am finished, and here is my verdict

WHY position_lookup EXISTS

No model can say that a phrase begins at character 46,213 of a 116,328-character
book. It can read the text; it cannot measure it. So it hands over a piece of text
and the tool answers with offsets and a little surrounding context.

The tool is a lookup, not a search engine: it finds nothing the model does not
already suspect, does no matching and no retrieval, and hands out no offsets when a
query finds nothing. The finding happens in the model's head, from the text in the
prompt; the tool is what makes the offsets real rather than invented, and the gate is
what enforces it. Remove the tool and the model must count characters by hand -- the
paper's ablation, which multiplies rejections ninefold.

The tool and the gate are not redundant. The tool answers "where does this text
occur?"; the gate answers "do the offsets you COMMITTED reproduce the text you
CLAIMED?" The model composes the commit itself, and copying is where models fail --
an off-by-one end offset, a collapsed run of whitespace, a bolted-on full stop. Every
one of those passes the tool and fails the gate.

Note the asymmetry that follows for non-quotations. A quotation shares wording, so
one lookup does both jobs: find the string in B, and the same string is in A. A
paraphrase or an allusion is worded differently on the two sides, so there is no
string to hand the tool twice -- the agent must find the A passage by knowledge, then
ground it. The tool cannot do that step for it, which is why the prompt carries a
worked example of a two-sided pair whose wording does not match.

THE THREE GATES, in the order they run. The first failure returns; the rest are not
evaluated, so a pair that is both mis-cited and a duplicate is counted as verbatim.

    1. schema     can this call be read at all? required arguments present, offsets
                  are integers, both fragments are non-empty text, the relation is one
                  of the three, and 0 <= start < end <= len(chunk) on both sides. Two
                  sub-cases are counted apart because they are the two a model actually
                  hits: an out-of-range span, and an A side that is not exactly one
                  whole verse -- half a verse, or two. Nothing here is a judgement
                  about the claim.
    2. verbatim   does each fragment reproduce at its stated offsets, in its OWN
                  chunk? chunk.text[start:end] == fragment, checked per side. The
                  rejection quotes what the chunk actually holds, where the two first
                  diverge, and how they differ (whitespace only, case only, a newline
                  retyped as a space, a shifted boundary).
    3. duplicate  has this pair already been committed? Identity is the two spans and
                  the two fragment texts. The RELATION IS NOT PART OF IT, so the same
                  spans with two relations is a duplicate, and re-labelling means
                  remove_pair then add_pair.

Nothing checks that the two fragments resemble each other, that the relation is the
right one, or that the reuse is real. Those are the measurements -- precision against
an adjudicated standard, and label agreement -- and gating them would mean the gate's
opinion was the result. The paper puts it as: rejection tracks grounding, not quality.

P1 verifiable grounding: `add_pair` requires the fragment texts, not only the
offsets, and re-slices each chunk at the stated offsets. Without the texts the gate
would only check bounds and would be vacuous.

P2 tool-mediated commitment: the task's answer is exactly the committed set. Each task
is keyed by a content hash of everything that determines its result -- including
provider identity and endpoint -- so the same model name served from two endpoints
cannot silently reuse a result.

P3 enforced completion: every task ends as `match`, `no_match`, or `failed`. A stop
guard blocks termination before submission, a repetition guard interrupts loops, and
`submit` is checked in both directions so the agent cannot abstain while holding
pairs. A failure is never coerced into an empty result: it keeps its partial
transcript, which is what a later adjudication pass needs to see.

This module holds the protocol only. Aggregation and scoring live in
`tools.intertext_report`, and the benchmark in `tools.benchmark`.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .chunks import (Chunk, build_book_chunk, build_pages_chunk, build_unit_chunk,
                     canonical_json, chunk_from_segments, load_pages, load_spec,
                     load_unit_chunk, sha256_text)
from .corpus import Corpus
from .deepseek import (BETA_BASE_URL, DEFAULT_BASE_URL, ENDPOINT, AuthError,
                       DeepSeekError, chat, finish_reason_of, message_of, usage_of)

HARNESS_VERSION = "1.0.0"     #: bump on any change to the loop, guards or gating
PROMPT_VERSION = "sys-v3"     #: bump on any wording change in the prompts
TOOLS_VERSION = "tools-v2"    #: bump on any tool schema change

RELATIONS = ("quotation", "paraphrase", "allusion")
SIDES = ("a", "b")
STATUSES = ("match", "no_match")

#: the three headline rejection categories, for comparability with the paper
GATE_CATEGORIES = ("schema", "verbatim", "duplicate")

CONTEXT_CHARS = 30
MAX_MULTI_MATCH = 20
MAX_BATCH = 8

DEFAULT_WORKERS = 8           #: a multi-turn task holds its thread for minutes
DEFAULT_TASK_TIMEOUT = 1800

STOP_GUARD_TEXT = (
    "You ended your turn without submitting. Nothing is recorded until you call "
    "submit.\n"
    "- If you have committed at least one pair, call submit with status \"match\".\n"
    "- If you have committed no pairs, call submit with status \"no_match\".\n"
    "Your closing message is never read. Do not answer in prose."
)

REPEAT_TEXT = (
    "You have now made this exact call {n} times and it returned the same result "
    "each time:\n  {call}\n"
    "Repeating it will keep returning the same answer. Use what you already have: "
    "commit a pair with add_pair, revise one with remove_pair and then add_pair, or "
    "call submit."
)

TRUNCATE_TEXT = (
    "Your previous message was cut off by the output limit and was discarded. Do not "
    "repeat it in one piece: make one tool call at a time and keep the arguments short."
)

MALFORMED_TEXT = (
    "The API signalled a tool call but no call arrived. Call the tool again, on its own."
)

BUDGET_TEXT = (
    "You have two turns left. Call submit now with your current committed set "
    "(use remove_pair first for any pair you no longer want). A run that stops "
    "without submitting is recorded as a failure."
)


def enable_utf8_stdout() -> None:
    """Danish text on a cp1252/gbk console raises UnicodeEncodeError without this."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class HarnessConfig:
    """Everything that can change a task's result, and therefore enters its key.

    Operational settings -- workers, limits, timeouts, output directory -- belong to
    `RunConfig` instead. If `--workers` entered the key, a resumed run with different
    parallelism would re-run every task.
    """

    model: str = "deepseek-flash"
    base_url: str = DEFAULT_BASE_URL
    endpoint: str = ENDPOINT
    strict: bool = False                #: strict tool schemas (the API enforces them)
    temperature: float = 1.0            #: no effect in thinking mode, recorded anyway
    thinking: str = "enabled"           #: "enabled" | "disabled"
    reasoning_effort: str = "high"      #: none | low | high | max
    max_tokens: int = 12000             #: completion budget, thinking included. 8192 cut
                                        #: off real thinking: 9.7% of run2's turns hit
                                        #: the old cap and were discarded un-replayed,
                                        #: about a third of all the output generated
    prompt_layout: str = "split"        #: "split" keeps the cacheable prefix first

    max_turns: int = 40                 #: turns before a task is failed as turn_cap
    stop_guard_max: int = 3             #: nudges before giving up on an unsubmitted task
    repeat_threshold: int = 3           #: identical calls tolerated before the nudge
    truncate_max: int = 2               #: output-limit truncations tolerated
    malformed_max: int = 3              #: empty tool_calls tolerated
    unknown_finish_max: int = 2         #: unrecognised finish_reasons tolerated
    task_timeout: int = DEFAULT_TASK_TIMEOUT   #: seconds; decides whether a task fails

    context_chars: int = CONTEXT_CHARS
    multi_match_max: int = MAX_MULTI_MATCH
    batch_max: int = MAX_BATCH
    min_fragment_chars: int = 0         #: 0 disables the length floor
    example: dict | None = None         #: overrides WORKED_EXAMPLE when set

    def result_config(self, chunk_a: Chunk, chunk_b: Chunk) -> dict:
        """Everything that determines a task's result, and nothing else.

        This dict is hashed into the task id, so it decides which stored results may be
        reused. Three groups, and the line between them matters:

        * **what produced the answer** -- the model, the endpoint, the thinking
          settings, the prompt and tool-schema versions. Provider identity and endpoint
          are here because the paper requires it: the same model name served from two
          endpoints can behave differently, so it must not reuse the other's results.
        * **what bounds the attempt** -- the guard thresholds. A different turn cap can
          turn a `match` into a `turn_cap` failure, so it changes the result.
        * **what was read** -- both chunks, by hash rather than by text.

        `RunConfig` deliberately holds everything that does *not* appear here: workers,
        limits, output directory. A resumed run with different parallelism must reuse
        the results it already has, not recompute them.
        """
        return {
            "harness_version": HARNESS_VERSION, "prompt_version": PROMPT_VERSION,
            "tools_version": TOOLS_VERSION,
            "provider": "deepseek", "base_url": self.base_url,
            "endpoint": self.endpoint, "strict": self.strict,
            "model": self.model, "temperature": self.temperature,
            "thinking": self.thinking, "reasoning_effort": self.reasoning_effort,
            "max_tokens": self.max_tokens, "prompt_layout": self.prompt_layout,
            "guards": {"max_turns": self.max_turns,
                       "stop_guard_max": self.stop_guard_max,
                       "repeat_threshold": self.repeat_threshold,
                       "truncate_max": self.truncate_max,
                       "malformed_max": self.malformed_max,
                       "unknown_finish_max": self.unknown_finish_max,
                       "task_timeout": self.task_timeout},
            "tools": {"context_chars": self.context_chars,
                      "multi_match_max": self.multi_match_max,
                      "batch_max": self.batch_max},
            "min_fragment_chars": self.min_fragment_chars,
            "example": self.example or WORKED_EXAMPLE,
            "chunk_a": chunk_a.meta(), "chunk_b": chunk_b.meta(),
        }


@dataclass
class RunConfig:
    """Operational settings: they change how a run is executed, not what it means."""

    out_dir: Path
    run_id: str = "run1"
    workers: int = DEFAULT_WORKERS
    limit: int = 0
    timeout: int = 180             #: HTTP timeout per request
    overwrite: bool = False
    retry_failed: bool = True
    allow_drift: bool = False
    keep_temp: bool = False


@dataclass
class TaskSpec:
    """One (book, unit) pair, with everything the child needs to run it."""

    task_id: str
    chunk_a: Chunk
    chunk_b: Chunk

    @property
    def name(self) -> str:
        book = self.chunk_a.id.split(":", 1)[-1]
        return f"{book}__{self.chunk_b.id}"

    def slug(self) -> str:
        """`name` made safe for a filename: chunk ids may contain a colon."""
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", self.name)

    def filename(self) -> str:
        return f"{self.slug()}__{self.task_id}.json"

    def as_payload(self, config: HarnessConfig) -> dict:
        return {"task_id": self.task_id, "name": self.name,
                "chunk_a": self.chunk_a.as_payload(),
                "chunk_b": self.chunk_b.as_payload(),
                "config": asdict(config)}

    @classmethod
    def from_payload(cls, payload: dict) -> "TaskSpec":
        return cls(task_id=payload["task_id"],
                   chunk_a=Chunk.from_payload(payload["chunk_a"]),
                   chunk_b=Chunk.from_payload(payload["chunk_b"]))


Transport = Callable[[dict], "tuple[dict, dict]"]


# --------------------------------------------------------------------------
# the committed set and its gates
# --------------------------------------------------------------------------

def _near_miss(expected: str, got: str) -> str:
    """Name the *kind* of mismatch, so the report can separate sloppiness from strictness.

    The paper treats endpoint punctuation and shifted boundaries as distinct
    candidates; this measures what that strictness actually costs.
    """
    if expected == got:
        return "none"
    if expected.replace("\n", " ") == got:
        return "newline_as_space"
    if expected.split() == got.split():
        return "whitespace_only"
    if expected.strip() == got.strip():
        return "edge_whitespace"
    if expected.lower() == got.lower():
        return "case_only"
    if expected.rstrip(".,;:!?»") == got.rstrip(".,;:!?»"):
        return "trailing_punct"
    if got in expected or expected in got:
        return "boundary_shift"
    return "other"


def _first_difference(expected: str, got: str) -> int:
    for index, (left, right) in enumerate(zip(expected, got)):
        if left != right:
            return index
    return min(len(expected), len(got))


class PairStore:
    """The committed set, and the only route into it.

    One of these is built per task, so nothing in it survives a task. That is the whole
    of the isolation guarantee for task state: `committed` and `counters` are instance
    attributes, never module globals, so two tasks cannot see each other's pairs even
    when they run on the same thread.
    """

    def __init__(self, chunk_a: Chunk, chunk_b: Chunk, config: HarnessConfig):
        self.chunks = {"a": chunk_a, "b": chunk_b}
        self.config = config
        self.committed: dict[str, dict] = {}   # identity key -> pair, the answer
        self.by_id: dict[str, dict] = {}       # pair_id -> the same pair
        self.removed: list[dict] = []          # pairs taken back, kept for the record
        self.lookup_spans: set[tuple] = set()  # every span any lookup has returned
        self.counters: Counter = Counter()
        self._next_id = 1

    # -- positioning ------------------------------------------------------

    def position(self, side: str, query: str) -> dict:
        """Exact substring search over one chunk, with surroundings but never markers.

        Case- and whitespace-sensitive, no regex, no fuzzy matching -- `str.find`. The
        model supplies the text; the tool supplies the offsets. It cannot find anything
        the model does not already suspect, and that is the point: the finding happens
        in the model, the measuring happens here.

        Context is returned as separate `before` / `after` fields rather than one
        marked-up string, because a model handed `[[...]]` would copy the markers into
        add_pair and generate a rejection that measures the harness, not itself.
        """
        if side not in self.chunks:
            return {"ok": False, "error": "unknown_side",
                    "message": f"side must be one of {list(SIDES)}, not {side!r}"}
        if not isinstance(query, str) or not query:
            return {"ok": False, "error": "empty_query",
                    "message": "the query must be a non-empty string"}
        chunk = self.chunks[side]
        self.counters["position_queries"] += 1

        # every non-overlapping occurrence, capped: a truncated answer is still an
        # honest one, and an unbounded one is a token hazard for a query like "og"
        matches, cursor = [], chunk.text.find(query)
        while cursor != -1 and len(matches) < self.config.multi_match_max:
            start, end = cursor, cursor + len(query)
            before = chunk.text[max(0, start - self.config.context_chars):start]
            after = chunk.text[end:end + self.config.context_chars]
            matches.append({"start": start, "end": end,
                            "before": before, "after": after,
                            "refs": chunk.refs_for(start, end)})
            # remembered so a commit can later be checked against what was looked up.
            # Diagnostic only -- see a_grounded_in_tool in add_pair.
            self.lookup_spans.add((side, start, end, query))
            cursor = chunk.text.find(query, end)

        result: dict[str, Any] = {
            "ok": True, "side": side, "n_matches": len(matches), "matches": matches,
            "unique": len(matches) == 1,
            "truncated": len(matches) >= self.config.multi_match_max,
            "chunk_chars": len(chunk.text),
        }
        if not matches:
            # ok is true: the tool succeeded, and "it is not there" is the answer.
            self.counters["position_zero_match"] += 1
            result["hint"] = self._zero_match_hint(chunk.text, query)
        else:
            self.counters["position_matched"] += 1
            if len(matches) > 1:
                self.counters["position_multi_match"] += 1
            if result["truncated"]:
                self.counters["position_truncated"] += 1
        return result

    @staticmethod
    def _zero_match_hint(text: str, query: str) -> dict:
        """Why a lookup failed -- stated without ever handing out offsets.

        Offsets that the gate would reject would be worse than useless: they would
        turn a grounding tool into a source of ungrounded commits.
        """
        hint: dict[str, Any] = {"query_chars": len(query),
                                "matches_case_insensitively": query.lower() in text.lower()}
        collapsed = " ".join(query.split())
        hint["matches_ignoring_whitespace"] = collapsed in " ".join(text.split())
        longest = 0
        for length in range(min(len(query), 200), 7, -1):
            if query[:length] in text:
                longest = length
                break
        hint["longest_matching_prefix_chars"] = longest
        if longest:
            hint["note"] = ("the opening of your query does occur; the tail differs. "
                            "Search for a shorter, distinctive phrase.")
        else:
            hint["note"] = ("this wording does not occur in the chunk. If the reuse is "
                            "a paraphrase or an allusion, the wording will differ by "
                            "design -- quote the fragment exactly as it stands.")
        return hint

    # -- commitment -------------------------------------------------------

    def add_pair(self, args: dict) -> dict:
        """The three gates, in order. The first failure returns; the rest do not run.

        That ordering is worth knowing when reading the counters: a pair that is both
        mis-cited *and* a duplicate is counted as `verbatim`, because verbatim is
        checked first.

        Every rejection is a dict the model reads on its next turn, so it has to say
        what was wrong and what to do instead -- a silent rejection would just burn
        turns, and the paper's finding that most rejected attempts still end in an
        accepted pair depends on the model being able to correct itself.
        """
        self.counters["add_pair_calls"] += 1

        # gate 1: can this call be read at all? Nothing here judges the claim.
        problem = self._schema_problem(args)
        if problem:
            return self._reject("schema", problem["message"], problem["detail"])

        # gate 1b: are the spans inside the chunks? Counted under `schema` (it is a
        # malformed call), but as its own sub-counter, because "the model cannot count"
        # and "the model sent the wrong shape" are different problems.
        side_problem = self._range_problem(args)
        if side_problem:
            self.counters["rej_range"] += 1
            return self._reject("schema", side_problem["message"], side_problem["detail"])

        # gate 1c: is the A side one whole verse? A pair claims "this verse, and this
        # text of B". Part of a verse is not that claim and two verses are two claims,
        # so both are refused here rather than accepted and scored as something else.
        # Checked before the re-slice, because it is a fact about the span, not about
        # whether the model copied the text.
        verse_problem = self._verse_problem(args)
        if verse_problem:
            self.counters["rej_verse_span"] += 1
            return self._reject("schema", verse_problem["message"], verse_problem["detail"])

        # gate 2: does each fragment reproduce at its stated offsets, in its own chunk?
        # Per side, and the two are independent -- nothing here compares a_text to
        # b_text, which is deliberate: whether the two fragments are *related* is the
        # measurement, not a gate. See the module docstring.
        for side in SIDES:
            span = (args[f"{side}_start"], args[f"{side}_end"])
            expected = self.chunks[side].text[span[0]:span[1]]
            got = args[f"{side}_text"]
            if expected == got:
                continue
            self.counters[f"rej_verbatim_{side}"] += 1
            # how it differs, so the report can say whether the strictness rule is
            # costing rejections on trivia or the model genuinely cannot copy
            self.counters[f"near_miss_{_near_miss(expected, got)}"] += 1
            at = _first_difference(expected, got)
            return self._reject("verbatim", (
                f"the {side.upper()}-fragment does not reproduce at "
                f"[{span[0]}, {span[1]}). The chunk has {expected[:80]!r} there; you "
                f"sent {got[:80]!r}. They first differ at offset {at} of the fragment. "
                f"Call position_lookup and commit the text exactly as it comes back."), {
                    "side": side, "expected": expected[:120], "got": got[:120],
                    "first_difference": at, "near_miss": _near_miss(expected, got),
                    "span": [span[0], span[1]]})

        # gate 3: is this pair already in the set? Identity is the two spans and the
        # two fragments; the relation is deliberately NOT part of it, so re-labelling
        # means remove_pair then add_pair. Without that, one finding could sit in the
        # set several times under several labels and inflate every count.
        identity = self._identity_key(args)
        if identity in self.committed:
            existing = self.committed[identity]
            return self._reject("duplicate", (
                f"this exact pair is already committed as {existing['pair_id']} with "
                f"relation {existing['relation']!r}. A pair is identified by its "
                f"spans and fragments, not by its relation, so to change the relation "
                f"call remove_pair({existing['pair_id']!r}) and then add_pair again."), {
                    "existing_pair_id": existing["pair_id"],
                    "existing_relation": existing["relation"]})

        # off by default: a length floor is a semantic filter the protocol does not
        # have, and switching it on would change the match rate. Reported instead.
        minimum = self.config.min_fragment_chars
        if minimum and min(len(args["a_text"]), len(args["b_text"])) < minimum:
            return self._reject("too_short", (
                f"a fragment must be at least {minimum} characters; this pair has "
                f"{len(args['a_text'])} and {len(args['b_text'])}."),
                {"min_fragment_chars": minimum})

        pair = {
            "pair_id": f"p{self._next_id:04d}",
            "a_start": args["a_start"], "a_end": args["a_end"], "a_text": args["a_text"],
            "b_start": args["b_start"], "b_end": args["b_end"], "b_text": args["b_text"],
            "relation": args["relation"],
            # offsets resolved back to verses and pages, so the pair can be read as a
            # citation and scored against the benchmark without the chunks
            "a_refs": self.chunks["a"].refs_for(args["a_start"], args["a_end"]),
            "b_refs": self.chunks["b"].refs_for(args["b_start"], args["b_end"]),
            "a_len": len(args["a_text"]), "b_len": len(args["b_text"]),
            # was this span ever returned by a lookup? A diagnostic, NEVER a gate: as a
            # gate it would make the no-positioning-tool run a 100% rejection rate,
            # which would measure nothing at all.
            "a_grounded_in_tool": ("a", args["a_start"], args["a_end"],
                                   args["a_text"]) in self.lookup_spans,
            "b_grounded_in_tool": ("b", args["b_start"], args["b_end"],
                                   args["b_text"]) in self.lookup_spans,
        }
        self._next_id += 1
        # no overlap or containment check either: identity is exact equality only, and
        # a containment rule would suppress legitimate longer and shorter candidates
        self.committed[identity] = pair
        self.by_id[pair["pair_id"]] = pair
        self.counters["add_pair_accepted"] += 1
        return {"ok": True, "pair_id": pair["pair_id"],
                "message": (f"committed {pair['pair_id']}: B[{pair['b_start']},"
                            f"{pair['b_end']}) {pair['relation']} A[{pair['a_start']},"
                            f"{pair['a_end']}), A refs {pair['a_refs']}"),
                "pair": pair}

    def _schema_problem(self, args: dict) -> dict | None:
        required = ("a_start", "a_end", "a_text", "b_start", "b_end", "b_text",
                    "relation")
        missing = [key for key in required if key not in args]
        if missing:
            return {"message": f"missing arguments {missing}; all of {list(required)} "
                               f"are required",
                    "detail": {"missing": missing}}
        for side in SIDES:
            for field in ("start", "end"):
                value = args[f"{side}_{field}"]
                # `isinstance(True, int)` is True in Python, so a boolean offset would
                # otherwise slip through as 1 or 0 and land the span somewhere legal
                # but wrong. Excluded explicitly.
                if isinstance(value, bool) or not isinstance(value, int):
                    return {"message": f"{side}_{field} must be an integer, not "
                                       f"{type(value).__name__}",
                            "detail": {"argument": f"{side}_{field}", "value": repr(value)}}
            # the fragment text is required, not optional: without it the re-slice gate
            # below could only check bounds, which proves nothing about the citation
            if not isinstance(args[f"{side}_text"], str) or not args[f"{side}_text"]:
                return {"message": f"{side}_text must be the fragment's text, copied "
                                   f"exactly; it is empty or not a string",
                        "detail": {"argument": f"{side}_text"}}
        if args["relation"] not in RELATIONS:
            return {"message": f"relation must be one of {list(RELATIONS)}, not "
                               f"{args['relation']!r}",
                    "detail": {"allowed": list(RELATIONS)}}
        return None

    def _range_problem(self, args: dict) -> dict | None:
        """Half-open, 0-based, inside the chunk -- stated in the error so it teaches."""
        for side in SIDES:
            start, end = args[f"{side}_start"], args[f"{side}_end"]
            length = len(self.chunks[side].text)
            if not 0 <= start < end <= length:
                return {"message": f"{side.upper()} span [{start}, {end}) is outside the "
                                   f"chunk: offsets are 0-based and half-open, so 0 <= "
                                   f"start < end <= {length}",
                        "detail": {"side": side, "span": [start, end],
                                   "chunk_chars": length}}
        return None

    def _verse_problem(self, args: dict) -> dict | None:
        """Is the A side exactly one whole verse, first character to last?

        A book chunk is its verses joined by a single newline and no verse's text
        contains one, so a span is a whole verse exactly when it begins where a verse
        begins, ends where one ends, and touches no other. The B side has no such rule
        -- the reusing text has no verses to be whole about -- so this looks at A only.
        """
        chunk = self.chunks["a"]
        start, end = args["a_start"], args["a_end"]
        begins = start == 0 or chunk.text[start - 1] == "\n"
        ends = end == len(chunk.text) or chunk.text[end] == "\n"
        refs = chunk.refs_for(start, end)

        if begins and ends and len(refs) == 1:
            return None
        if len(refs) > 1:
            return {"message": (
                f"the A span [{start}, {end}) covers {len(refs)} verses "
                f"({', '.join(refs)}). A pair is one whole verse: commit one pair for "
                f"each verse, paired with the text of B that reuses that verse."),
                "detail": {"span": [start, end], "refs": refs}}
        return {"message": (
            f"the A span [{start}, {end}) is part of a verse, not a whole one "
            f"({', '.join(refs) if refs else 'no verse'}). The A side of a pair is a "
            f"complete verse, from its first character to its last, and it is rejected "
            f"unless it is. Call position_lookup with the whole verse as the query and "
            f"commit the offsets and the text it returns."),
            "detail": {"span": [start, end], "refs": refs}}

    @staticmethod
    def _identity_key(args: dict) -> str:
        """Span and text on both sides. The relation is absent on purpose.

        Both the offsets *and* the fragments are in the key, per the paper's rule that
        two candidates are the same only if they agree on the chunk pair, both fragment
        texts, and both offset ranges. Keeping the texts as well as the numbers means
        the key still means something if a chunk is ever rebuilt.
        """
        return canonical_json({"a": [args["a_start"], args["a_end"], args["a_text"]],
                               "b": [args["b_start"], args["b_end"], args["b_text"]]})

    def _reject(self, category: str, message: str, detail: dict) -> dict:
        """Count the rejection once, under its headline category and no other."""
        self.counters["add_pair_rejected"] += 1
        self.counters[f"rej_{category}"] += 1
        return {"ok": False, "error": category, "message": message, "detail": detail}

    def list_pairs(self) -> dict:
        return {"ok": True, "n": len(self.by_id),
                "pairs": [{"pair_id": p["pair_id"], "relation": p["relation"],
                           "a": [p["a_start"], p["a_end"]], "b": [p["b_start"], p["b_end"]],
                           "a_text": p["a_text"][:120], "b_text": p["b_text"][:120],
                           "a_refs": p["a_refs"]}
                          for p in self.by_id.values()]}

    def remove_pair(self, pair_id: str) -> dict:
        pair = self.by_id.pop(pair_id, None)
        if pair is None:
            self.counters["remove_not_found"] += 1
            return {"ok": False, "error": "unknown_pair",
                    "message": f"no pair {pair_id!r}; call list_pairs to see the "
                               f"committed ones"}
        identity = self._identity_key(
            {"a_start": pair["a_start"], "a_end": pair["a_end"], "a_text": pair["a_text"],
             "b_start": pair["b_start"], "b_end": pair["b_end"], "b_text": pair["b_text"]})
        self.committed.pop(identity, None)
        self.removed.append({**pair, "removed_at": _utc_now()})
        self.counters["remove_removed"] += 1
        return {"ok": True, "message": f"removed {pair_id}; commit it again with a "
                                       f"different relation if that was the problem"}

    def submit(self, status: str, comment: str = "") -> dict:
        """End the task, and check the closing verdict against the committed set.

        The check runs in **both** directions, and that is the whole point of P3. An
        agent that commits something and then says "no_match" to be safe would land in
        the abstention column while its own committed set says otherwise; an agent that
        says "match" having committed nothing claims a finding it never recorded. Both
        are refused, and -- this matters -- refused as a *rejection the model can fix*,
        not as a classification. It gets the message, removes the pairs or changes the
        verdict, and submits again.
        """
        self.counters["submit_calls"] += 1
        if status not in STATUSES:
            return {"ok": False, "error": "schema",
                    "message": f"status must be one of {list(STATUSES)}"}
        n = len(self.by_id)
        if status == "match" and n == 0:
            self.counters["submit_rejected_contract"] += 1
            self.counters["match_without_pairs"] += 1
            return {"ok": False, "error": "contract_violation",
                    "message": ("status 'match' requires at least one committed pair, "
                                "and none is committed. Commit a grounded pair, or "
                                "submit with status 'no_match' if there is no reuse.")}
        if status == "no_match" and n > 0:
            self.counters["submit_rejected_contract"] += 1
            self.counters["no_match_with_pairs"] += 1
            return {"ok": False, "error": "contract_violation",
                    "message": (f"status 'no_match' requires an empty committed set, but "
                                f"{n} pair(s) are committed. Use remove_pair for any you "
                                f"no longer want, or submit with status 'match'.")}
        # accepted: the outcome is derived from this plus the set, in run_task
        self.counters["submit_accepted"] += 1
        return {"ok": True, "status": status, "n_pairs": n, "comment": comment,
                "message": f"submitted as {status} with {n} pair(s)"}


# --------------------------------------------------------------------------
# tools and prompt
# --------------------------------------------------------------------------

def build_tools(config: HarnessConfig) -> list[dict]:
    """The six task tools, as OpenAI-style function schemas."""

    def schema(name: str, description: str, properties: dict) -> dict:
        function = {"name": name, "description": description,
                    "parameters": {"type": "object", "properties": properties,
                                   "required": list(properties),
                                   "additionalProperties": False}}
        if config.strict:
            function["strict"] = True
        return {"type": "function", "function": function}

    span_props = {
        "start": {"type": "integer", "description": "0-based start offset, inclusive"},
        "end": {"type": "integer", "description": "end offset, exclusive"},
    }
    return [
        schema("position_lookup",
               "Find exact character offsets of a fragment in one chunk. Returns every "
               "occurrence with surrounding context. The context fields are surrounding "
               "text only; they are not part of the match.",
               {"side": {"type": "string", "enum": list(SIDES),
                         "description": "which chunk: 'a' is the source book, 'b' is "
                                        "the reusing text"},
                "query": {"type": "string",
                          "description": "the fragment to locate, copied exactly"}}),
        schema("position_lookup_batch",
               "Locate several fragments in one call.",
               {"queries": {"type": "array", "description": f"at most {config.batch_max} "
                                                            f"lookups",
                            "items": {"type": "object", "properties": {
                                "side": {"type": "string", "enum": list(SIDES)},
                                "query": {"type": "string"}},
                                "required": ["side", "query"],
                                "additionalProperties": False}}}),
        schema("add_pair",
               "Commit one intertextual pair: one whole verse of A, and the fragment of "
               "B that reuses it. Both fragments must be copied exactly as they stand "
               "in their chunk, and both offsets must come from position_lookup. The "
               "pair is rejected unless the A side is exactly one whole verse and each "
               "fragment reproduces verbatim at its stated offsets.",
               {"a_start": span_props["start"], "a_end": span_props["end"],
                "a_text": {"type": "string",
                           "description": "the whole verse of A, copied exactly"},
                "b_start": span_props["start"], "b_end": span_props["end"],
                "b_text": {"type": "string",
                           "description": "the reusing fragment, copied exactly"},
                "relation": {"type": "string", "enum": list(RELATIONS)}}),
        schema("list_pairs", "List the pairs committed so far.", {}),
        schema("remove_pair",
               "Remove a committed pair. This is the only way to revise an accepted "
               "pair; to change its relation, remove it and commit it again.",
               {"pair_id": {"type": "string"}}),
        schema("submit",
               "End the task. Nothing is recorded until you call this. Use status "
               "'match' if at least one pair is committed, 'no_match' if none is.",
               {"status": {"type": "string", "enum": list(STATUSES)},
                "comment": {"type": "string",
                            "description": "one sentence, for the record only"}}),
    ]


SYSTEM_PROMPT = """\
You look for intertextual reuse: places where the text in chunk B takes something \
from the text in chunk A.

A is the earlier text and the source. B is the later text that reuses it. Every pair \
you commit asserts that a fragment of B reuses a fragment of A, never the other way \
round.

Reuse means traceable textual dependence, nothing weaker. Shared topic, agreement in \
doctrine, a common vocabulary, or a diffuse influence of A on B are all excluded. If \
you cannot point at the words or the specific thing in A that B is taking up, do not \
commit the pair.

Classify each pair you commit with exactly one relation:

- quotation: B reproduces distinctive wording from a biblical source passage, \
allowing for minor linguistic variation.
- paraphrase: B reformulates the content of a localized source passage without \
preserving its wording.
- allusion: B evokes a particular biblical passage, event, figure, or motif more \
indirectly.

Both fragments are cited as character spans into the chunk exactly as it is given to \
you: 0-based, half-open [start, end), so the fragment is chunk[start:end]. Newline \
characters count as characters and must be reproduced. Offsets and fragment text must \
agree: the protocol re-slices each chunk at your offsets and rejects the pair unless \
the fragment reproduces verbatim.

A pair is one whole verse of A and the fragment of B that reuses it. The A side is \
always a complete verse, from its first character to its last -- never part of a verse, \
never two verses together. If the text of B draws on several verses, commit one pair \
for each of them, pairing every verse with the text of B that reuses it; a fragment \
that reuses one verse is not also a claim about its neighbours.

Getting there: call position_lookup with the fragment you have in mind. It returns \
every occurrence with its exact offsets and a little surrounding context. Copy the \
offsets it gives you and the text exactly as it comes back. The tool proves a string \
occurs somewhere; the commit is a claim about specific offsets in this pair, and it is \
checked on its own -- so an offset you counted by hand, a fragment you typed from \
memory, or text you copied from the wrong chunk will all be rejected.

To revise a committed pair -- including changing its relation -- call remove_pair and \
then add_pair again. A pair is identified by its two spans and their fragments, not by \
its relation, so the same spans cannot be committed twice.

Nothing outside the tools is read. Your closing message does not count and is not \
parsed. When you are finished, call submit. Status "match" requires at least one \
committed pair; status "no_match" requires none. If the two texts share no reuse, \
saying so is a complete and correct answer.\
"""

TASK_TEXT = """\
Work through chunk A and chunk B and commit every pair where B reuses A. Then call \
submit with status "match", or submit with status "no_match" if there is none.

Work in small steps: locate a candidate with position_lookup, commit it with \
add_pair, and move on.\
"""

#: The worked example shown in the system prompt.
#:
#: It demonstrates the shape of a pair whose two sides are worded differently, which
#: is the thing a model reading only the definitions misses: the first benchmark run
#: found the right passage and then abstained, having read "traceable dependence" as
#: "shared wording" and never looked at the source side at all.
#:
#: `a_text` is the wording the CORPUS holds at Matthæusevangeliet 1:18, not the wording
#: the benchmark row quotes. The row was annotated against NT1992
#: ("Med Jesu Kristi fødsel gik det sådan til: Hans mor Maria var forlovet med Josef,
#: ...") while chunk A is NT1907. An example is meant to show the model what it will
#: actually read in the book, so quoting a translation that is not in the chunk would
#: send it looking for words that are not there.
#:
#: `row_id` names the benchmark row this pair came from. That row is therefore being
#: shown to the model and must not also be scored: `tools.benchmark.coverage` reads
#: this id off the records and leaves the row out of the shares.
WORKED_EXAMPLE = {
    "row_id": "sff_vejeneomkringpisa_19_forlovelsestid",
    "a_text": ("Men med Jesu Kristi Fødsel gik det saaledes til. Da Maria, hans Moder, "
               "var trolovet med Josef, fandtes hun, førend de kom sammen, at være "
               "frugtsommelig af den Helligaand."),
    "a_ref": "Matthæusevangeliet 1:18",
    "b_text": "den hellige Jomfru i deres Forlovelsestid",
    "relation": "allusion",
}

#: what the evidence for each relation amounts to, for the worked example
EXAMPLE_NOTES = {
    "quotation": ("The wording itself is the evidence: the two fragments share "
                  "distinctive words."),
    "paraphrase": ("The content carries over and the wording does not: the two sides "
                   "are worded differently."),
    "allusion": ("The evidence is the passage, event or figure B points at, not any "
                 "shared wording: the two sides are worded differently."),
}


def system_prompt(config: HarnessConfig) -> str:
    """The system prompt, with the worked example appended.

    The example lives in the system message so it stays byte-identical across every
    task of a run and does not break the cacheable prefix.

    A row used here is being shown to the model, so it must not also be scored: the
    coverage report reads the example's id off the records and leaves that row out.
    """
    example = config.example or WORKED_EXAMPLE
    note = EXAMPLE_NOTES.get(example.get("relation", ""), EXAMPLE_NOTES["allusion"])
    return SYSTEM_PROMPT + (
        "\n\nWORKED EXAMPLE. This shows the shape of a committed pair. It is an "
        "illustration of the form, not a list of what to look for.\n\n"
        f"  A  \"{example.get('a_text', '')}\"\n"
        f"     ({example.get('a_ref', '')})\n"
        f"  B  \"{example.get('b_text', '')}\"\n"
        f"  relation: {example.get('relation', '')}\n\n"
        f"{note} Each side is located in its own chunk with position_lookup and "
        f"committed exactly as that chunk has it, so both fragments reproduce verbatim "
        f"whatever the wording looks like.")


def build_messages(spec: TaskSpec, config: HarnessConfig) -> list[dict]:
    """The opening conversation.

    Order matters for cost: the system prompt and chunk A are byte-identical for every
    unit of the same book, so they form a prefix DeepSeek's cache can reuse. The
    task statement is constant too, so it sits before chunk B rather than after it.
    """
    a, b = spec.chunk_a, spec.chunk_b
    header_a = (f"CHUNK A -- the complete book of {a.id.split(':', 1)[-1]}, "
                f"{len(a.text)} characters. Offsets into exactly this string are "
                f"0-based and half-open. Verses are separated by a single newline "
                f"character, and newline characters count.")
    header_b = (f"CHUNK B -- the reusing text, {len(b.text)} characters. Offsets into "
                f"exactly this string are 0-based and half-open.")
    body_a = f"{header_a}\n\n{a.text}"
    body_b = f"{header_b}\n\n{b.text}\n\n{TASK_TEXT}"
    if config.prompt_layout == "single":
        return [{"role": "system", "content": system_prompt(config)},
                {"role": "user", "content": f"{body_a}\n\n{header_b}\n\n{b.text}\n\n"
                                            f"{TASK_TEXT}"}]
    return [{"role": "system", "content": system_prompt(config)},
            {"role": "user", "content": body_a},
            {"role": "user", "content": TASK_TEXT},
            {"role": "user", "content": body_b}]


def build_request(messages: list[dict], config: HarnessConfig) -> dict:
    """The request body.

    `tool_choice` is always "auto". The API refuses `required` or a named tool in
    thinking mode with HTTP 400 ("Thinking mode does not support this tool_choice"),
    and thinking is on by default -- so the harness cannot force a tool call on the
    first turn. That is exactly why the stop guard exists rather than being belt and
    braces: the model can legitimately end a turn with prose, and the guard is what
    catches it.
    """
    payload: dict[str, Any] = {
        "model": config.model, "messages": messages, "stream": False,
        "tools": build_tools(config), "tool_choice": "auto",
        "max_tokens": config.max_tokens, "temperature": config.temperature,
    }
    if config.thinking == "disabled":
        payload["thinking"] = {"type": "disabled"}
    else:
        # reasoning_effort is part of the task key: it changes the result. temperature
        # is sent for completeness but the API ignores it in thinking mode.
        payload["thinking"] = {"type": "enabled",
                               "reasoning_effort": config.reasoning_effort}
    return payload


# --------------------------------------------------------------------------
# the task loop
# --------------------------------------------------------------------------

def _assistant_message(message: dict) -> dict:
    """The assistant turn as the transcript must replay it, tool calls intact."""
    kept: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        kept["tool_calls"] = message["tool_calls"]
    if message.get("reasoning_content"):
        kept["reasoning_content"] = message["reasoning_content"]
    return kept


def _call_arguments(call: dict) -> tuple[dict, str | None]:
    raw = (call.get("function") or {}).get("arguments") or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"arguments are not valid JSON ({exc.msg})"
    if not isinstance(parsed, dict):
        return {}, "arguments must be a JSON object"
    return parsed, None


def dispatch(call: dict, store: PairStore) -> tuple[dict, bool]:
    """Run one tool call. Never raises: a bad call is information for the agent.

    Returns the tool result and whether it was an *accepted* submit, which is the only
    thing that ends the task. Every other outcome -- a rejection, a malformed call, an
    unknown tool -- comes back as a result the model reads on its next turn.
    """
    name = (call.get("function") or {}).get("name") or ""
    store.counters["tool_calls_total"] += 1
    args, problem = _call_arguments(call)
    if problem:
        store.counters["bad_args_json"] += 1
        return {"ok": False, "error": "bad_arguments",
                "message": f"{problem}; send the arguments as a JSON object"}, False

    if name == "position_lookup":
        store.counters["position_calls"] += 1
        return store.position(args.get("side", ""), args.get("query", "")), False
    if name == "position_lookup_batch":
        queries = args.get("queries")
        store.counters["position_batch_calls"] += 1
        if not isinstance(queries, list) or not queries:
            return {"ok": False, "error": "schema",
                    "message": "queries must be a non-empty list of {side, query}"}, False
        if len(queries) > store.config.batch_max:
            return {"ok": False, "error": "batch_too_large",
                    "message": f"at most {store.config.batch_max} queries per call"}, False
        return {"ok": True, "results": [
            store.position(q.get("side", ""), q.get("query", ""))
            if isinstance(q, dict) else {"ok": False, "error": "schema",
                                         "message": "each query is {side, query}"}
            for q in queries]}, False
    if name == "add_pair":
        return store.add_pair(args), False
    if name == "list_pairs":
        store.counters["list_pairs_calls"] += 1
        return store.list_pairs(), False
    if name == "remove_pair":
        store.counters["remove_pair_calls"] += 1
        return store.remove_pair(args.get("pair_id", "")), False
    if name == "submit":
        result = store.submit(args.get("status", ""), args.get("comment", ""))
        return result, bool(result.get("ok"))

    store.counters["unknown_tool"] += 1
    return {"ok": False, "error": "unknown_tool",
            "message": f"there is no tool {name!r}"}, False


def resolved_config(config: HarnessConfig) -> HarnessConfig:
    """The config as it actually runs: the worked example is always present.

    The example is part of the prompt, so it has to be part of what the record stores
    and what the task key hashes. Resolving it here, rather than substituting it at
    render time, means the prompt, the record and the hash all describe the same run --
    otherwise a record would claim `example: None` while the model was shown one, and
    the coverage report would score a row it had already given away.
    """
    if config.example:
        return config
    from dataclasses import replace
    return replace(config, example=WORKED_EXAMPLE)


def run_task(spec: TaskSpec, config: HarnessConfig, transport: Transport) -> dict:
    """Run one task to a terminal outcome and return its record.

    Never raises for a task-level failure: an API error, an exhausted retry budget or
    a turn cap each produce a record marked `failed`, with the partial transcript and
    the counters so far. A failure is never rewritten as an empty result.
    """
    config = resolved_config(config)
    started = _utc_now()
    began = time.monotonic()
    store = PairStore(spec.chunk_a, spec.chunk_b, config)
    messages = build_messages(spec, config)
    turns: list[dict] = []
    outcome: str | None = None
    failure: str | None = None
    error: dict | None = None
    submission: dict | None = None
    deadline = began + config.task_timeout
    counter = store.counters
    repeats: dict[tuple, list] = {}
    budget_notice_sent = False
    resolved: str | None = None

    def finish(terminal: str, reason: str | None = None) -> None:
        nonlocal outcome, failure
        outcome, failure = terminal, reason

    try:
        while True:
            # --- bounds, checked before every request -------------------------
            if len(turns) >= config.max_turns:
                finish("failed", "turn_cap")
                break
            if time.monotonic() > deadline:
                finish("failed", "task_timeout")
                break
            # A notice two turns before the cap turns a would-be `turn_cap` failure into
            # a finished task. Counted separately, so how often it was needed is visible
            # rather than hidden inside the outcome split.
            if (not budget_notice_sent
                    and len(turns) >= config.max_turns - 2 and submission is None):
                messages.append({"role": "user", "content": BUDGET_TEXT})
                counter["budget_notice"] += 1
                budget_notice_sent = True

            payload = build_request(messages, config)
            response, meta = transport(payload)
            if resolved is None:
                # the id the provider says it served: an alias or a silent re-route
                # would otherwise be invisible in the data
                resolved = response.get("model")
            counter["http_attempts"] += meta.get("attempts", 1)
            counter["n_429"] += meta.get("n_429", 0)
            counter["n_5xx"] += meta.get("n_5xx", 0)
            message = message_of(response)
            reason = finish_reason_of(response)
            calls = message.get("tool_calls") or []
            usage = usage_of(response)
            turn = {"turn": len(turns) + 1, "latency_s": meta.get("latency_s"),
                    "attempts": meta.get("attempts"), "finish_reason": reason,
                    "usage": usage, "tool_results": []}
            counter["turns"] += 1

            # --- classify what came back, before touching any state -----------
            # The dispatch key is `msg.tool_calls`, never `finish_reason`: the reason
            # says what the provider thinks it sent, the message says what it did.
            if reason == "length":
                # Not appended to the transcript: a message cut off mid-tool-call
                # cannot be replayed, so it is discarded and the model told to slow
                # down. Bounded, or a model that keeps overrunning loops here forever.
                counter["truncated_turns"] += 1
                turns.append(turn)
                if counter["truncated_turns"] > config.truncate_max:
                    finish("failed", "truncated")
                    break
                messages.append({"role": "user", "content": TRUNCATE_TEXT})
                continue

            if reason == "tool_calls" and not calls:
                # Also not appended: an assistant turn claiming tool calls it does not
                # carry is not a valid message to replay.
                counter["malformed_tool_calls"] += 1
                turns.append(turn)
                if counter["malformed_tool_calls"] > config.malformed_max:
                    finish("failed", "malformed_tool_calls")
                    break
                messages.append({"role": "user", "content": MALFORMED_TEXT})
                continue

            if reason not in ("stop", "tool_calls", None):
                # An unrecognised reason is tolerated once or twice before it counts as
                # a failure, so a provider adding a new one does not silently break
                # every task.
                counter["unknown_finish"] += 1
                if counter["unknown_finish"] > config.unknown_finish_max:
                    turns.append(turn)
                    finish("failed", "unknown_finish")
                    break

            messages.append(_assistant_message(message))

            if not calls:
                # --- the stop guard (P3) -------------------------------------
                # The model ended its turn in prose without submitting. Nothing is
                # recorded until it submits, so say so and go round again. We cannot
                # prevent this with tool_choice (see build_request), which is why this
                # is the mechanism that enforces completion rather than a backstop.
                counter["stop_guard_injections"] += 1
                turns.append(turn)
                if counter["stop_guard_injections"] > config.stop_guard_max:
                    finish("failed", "stop_guard_exhausted")
                    break
                messages.append({"role": "user", "content": STOP_GUARD_TEXT})
                continue

            # --- run every call, in order, answering each one -----------------
            # One tool message per call with its own tool_call_id, never merged or
            # reordered: the API rejects a turn that leaves a call unanswered or
            # answers it with the wrong id.
            repeated = []
            for call in calls:
                name = (call.get("function") or {}).get("name") or ""
                args, _ = _call_arguments(call)
                result, submitted = dispatch(call, store)
                body = json.dumps(result, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "name": name, "content": body})
                turn["tool_results"].append({"tool_call_id": call.get("id", ""),
                                             "name": name, "args": args,
                                             "result_ok": result.get("ok"),
                                             "error": result.get("error")})
                # --- the repetition guard (P3) --------------------------------
                # Keyed on the call *and* a digest of its result: the same call
                # returning something new is progress, the same call returning the same
                # thing is a loop. The repeated call still executes -- skipping it
                # would leave the transcript disagreeing with the state.
                digest = sha256_text(body)
                key = (name, canonical_json(args))
                seen = repeats.setdefault(key, [0, digest])
                if seen[1] == digest:
                    seen[0] += 1
                else:
                    seen[1], seen[0] = digest, 1
                counter["max_repeat_run"] = max(counter["max_repeat_run"], seen[0])
                if seen[0] >= config.repeat_threshold:
                    counter["repeat_events"] += 1
                    repeated.append((seen[0], f"{name}({canonical_json(args)[:120]})"))
                if submitted:
                    submission = result
            turns.append(turn)

            if repeated:
                # One message covering every repeat of this turn, not one per repeat.
                counter["repeat_guard_injections"] += 1
                messages.append({"role": "user", "content": "\n\n".join(
                    REPEAT_TEXT.format(n=n, call=text) for n, text in repeated)})

            # --- terminal: only an ACCEPTED submit ends the task --------------
            # The outcome is derived here from the verdict plus the committed set,
            # which submit has already checked in both directions. A rejected submit
            # never reaches this line, so the model keeps its turn to fix it.
            if submission is not None:
                finish("match" if store.by_id else "no_match")
                break
    except AuthError as exc:
        finish("failed", "auth_error")
        error = {"type": type(exc).__name__, "message": str(exc)}
    except DeepSeekError as exc:
        finish("failed", "api_error")
        error = {"type": type(exc).__name__, "message": str(exc)}
    except Exception as exc:                      # noqa: BLE001 - recorded, not swallowed
        finish("failed", "internal_error")
        error = {"type": type(exc).__name__, "message": str(exc),
                 "traceback": _traceback()}

    if outcome is None:
        finish("failed", "internal_error")

    # The record, and why it holds what it holds. It is written whether the task
    # succeeded or failed: a failed task keeps its partial transcript, because a hole
    # in the record would be indistinguishable from a task that never ran, and a
    # failure silently rewritten as an empty result is exactly what P3 forbids.
    #
    # `messages` embeds both chunk texts once, which is what makes the record
    # self-contained -- a later adjudication pass needs no corpus, no spec and no
    # re-run. It is also what lets the report rebuild the chunks and check their
    # hashes (see tools.intertext_report.chunks_from_record).
    committed = list(store.by_id.values())
    return {
        "task_id": spec.task_id, "record_version": 1, "name": spec.name,
        # what was asked for vs what answered: a model alias or a provider-side
        # re-route shows up here rather than being invisible
        "model_requested": config.model, "model_resolved": resolved,
        "provider": {"name": "deepseek", "base_url": config.base_url,
                     "endpoint": config.endpoint, "strict": config.strict},
        "chunk_a": spec.chunk_a.meta(), "chunk_b": spec.chunk_b.meta(),
        "config": asdict(config),
        "timestamp": {"started_utc": started, "finished_utc": _utc_now(),
                      "duration_s": round(time.monotonic() - began, 2)},
        "outcome": outcome, "failure_reason": failure, "error": error,
        "submission": submission,
        # the answer, and everything it used to be: a removed pair is kept so a
        # revision is visible rather than looking like it never happened
        "committed": committed, "committed_ever": committed + store.removed,
        "messages": messages, "turns": turns,
        "counters": dict(sorted(store.counters.items())), "usage": _total_usage(turns),
        "derived": {}, "derived_by": {"harness_version": HARNESS_VERSION,
                                      "time": _utc_now()},
    }


def _traceback() -> str:
    import traceback
    return traceback.format_exc()[-4000:]


def _total_usage(turns: Sequence[dict]) -> dict:
    total: Counter = Counter()
    for turn in turns:
        for key, value in (turn.get("usage") or {}).items():
            if isinstance(value, int):
                total[key] += value
    total["turns"] = len(turns)
    return dict(total)


# --------------------------------------------------------------------------
# records, manifest, drift
# --------------------------------------------------------------------------

def write_json_atomic(path: Path, payload: Any) -> Path:
    """Write via a temp file and a rename, so a killed run leaves no half-written record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def model_slug(config: HarnessConfig) -> str:
    slug = config.model.rstrip("/").split("/")[-1]
    if config.base_url.rstrip("/") != DEFAULT_BASE_URL:
        slug += "-beta"
    return slug


def run_dir_of(run: RunConfig, config: HarnessConfig) -> Path:
    return run.out_dir / model_slug(config) / run.run_id


def read_manifest(run_dir: Path) -> dict | None:
    path = run_dir / "manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def check_drift(manifest: dict, settings: dict, allow: bool) -> list[str]:
    """Report, and by default refuse, a run directory reused with different settings.

    Compares the settings this run would use against the ones the directory records,
    and returns the differences. A run directory must hold one experiment: the task
    key keeps one task's result from being misattributed, but nothing else stops two
    configurations' records piling up in `tasks/` for `aggregate` to blend together.

    The stored field is still named `result_config`; read with a default so a manifest
    written before that name settled, or one missing the field entirely, is compared
    key by key and reported as drift rather than crashing.
    """
    differences = []
    for key, value in settings.items():
        stored = manifest.get("result_config", {}).get(key, "<absent>")
        if stored != value:
            differences.append(f"  {key}: recorded {stored!r}, now {value!r}")
    if differences and not allow:
        raise SystemExit("configuration drift: this run directory was built with "
                         "different settings.\n"
                         + "\n".join(differences)
                         + "\nPass --allow-drift to append to it anyway, or choose "
                           "another --run-id.")
    return differences


def _environment() -> dict:
    return {"python": sys.version.split()[0], "executable": sys.executable,
            "platform": platform.platform()}


def _repo_state() -> dict:
    """Provenance: which commit produced this run, and whether the tree was dirty."""
    root = Path(__file__).resolve().parents[1]
    state: dict[str, Any] = {"git_head": None, "dirty": None}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, timeout=10,
                              capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, timeout=10,
                               capture_output=True, text=True)
        if head.returncode == 0:
            state["git_head"] = head.stdout.strip()
        if dirty.returncode == 0:
            state["dirty"] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return state


# --------------------------------------------------------------------------
# isolation: run each task in a child with a constructed environment
# --------------------------------------------------------------------------

def child_environment(home: Path, api_key: str) -> dict:
    """A constructed environment, not an inherited one.

    `-I`/`-E` are deliberately not used on the child: `tools.paths` reads the
    `tools_DATA` / `tools_ANNOTATIONS` overrides from the environment, and isolating
    the interpreter would ignore them.
    """
    temp = str(home)
    return {
        "DEEPSEEK_API_KEY": api_key,
        "HOME": temp, "USERPROFILE": temp,
        "TMPDIR": temp, "TEMP": temp, "TMP": temp,
        "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(home / "cache"),
        "APPDATA": str(home / "appdata"), "LOCALAPPDATA": str(home / "localappdata"),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8",
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),      # Windows needs this
    }


def run_child(task_file: Path, record_file: Path) -> int:
    """The isolated half: read the task, run it, write the record."""
    payload = json.loads(task_file.read_text(encoding="utf-8"))
    spec = TaskSpec.from_payload(payload)
    config = HarnessConfig(**payload["config"])
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")

    isolation = {"mode": "proc", "pid": os.getpid(), "cwd": os.getcwd(),
                 "home": os.environ.get("HOME") or os.environ.get("USERPROFILE"),
                 "env_keys": sorted(os.environ)}

    def transport(request: dict) -> tuple[dict, dict]:
        response, meta = chat(request, api_key, config.base_url, timeout=180)
        return response, meta.as_dict()

    record = run_task(spec, config, transport)
    record["isolation"] = isolation
    record["model_resolved"] = None
    write_json_atomic(record_file, record)
    return 0


def _isolated(task: TaskSpec, config: HarnessConfig, run: RunConfig,
              api_key: str) -> dict:
    """Run one task in a child process, and read back what it recorded.

    The hand-off is a file, not shared memory: the parent writes the task (config plus
    both chunk texts) into a fresh temporary directory, the child reads it and writes a
    record back, and the parent reads that. Nothing is inherited, so nothing can leak
    in -- and a child that dies takes only itself down, becoming a `failed` record
    rather than a dead worker thread.

    The chunk texts cross that boundary in full, and `Chunk.from_payload` re-hashes
    them on the other side: a corrupted hand-off aborts before the task runs, rather
    than silently running on the wrong text and producing offsets that mean nothing.
    """
    workdir = Path(tempfile.mkdtemp(prefix=f"intertext_{task.task_id[:8]}_"))
    try:
        task_file = workdir / "task.json"
        record_file = workdir / "record.json"
        task_file.write_text(json.dumps(task.as_payload(config), ensure_ascii=False),
                             encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "scripts" / "run_intertext.py"
        try:
            # cwd and env are both the temp directory: the child's home, temp and
            # config locations all point inside it, which is the paper's "fresh
            # temporary home and no inherited configuration"
            completed = subprocess.run(
                [sys.executable, str(script), "--child", str(task_file),
                 "--out", str(record_file)],
                cwd=str(workdir), env=child_environment(workdir, api_key),
                capture_output=True, text=True, timeout=config.task_timeout + 120)
        except subprocess.TimeoutExpired:
            return _child_failure(task, config, run, "task_timeout",
                                  "the child did not finish in time")
        if record_file.exists():
            # a record on disk wins even if the child then exited badly: the work is
            # done, and the exit code is noted alongside it rather than replacing it
            record = json.loads(record_file.read_text(encoding="utf-8"))
            if completed.returncode != 0:
                record.setdefault("error", {})["child_exit"] = completed.returncode
            return record
        # no record: the child died before it could write one. Its last output is the
        # only diagnostic there is, so it goes in the error field.
        return _child_failure(task, config, run, "child_crash",
                              (completed.stderr or completed.stdout or "")[-2000:])
    finally:
        if not run.keep_temp:
            shutil.rmtree(workdir, ignore_errors=True)


def _child_failure(task: TaskSpec, config: HarnessConfig, run: RunConfig,
                   reason: str, detail: str) -> dict:
    """A crashed child is a failed task, not a missing one.

    Same shape as a real record, with empty transcript and counters: the aggregates
    count it, the report shows it in the failure split, and nothing downstream has to
    special-case a missing file.
    """
    return {
        "task_id": task.task_id, "record_version": 1, "name": task.name,
        "model_requested": config.model,
        "provider": {"name": "deepseek", "base_url": config.base_url,
                     "endpoint": config.endpoint, "strict": config.strict},
        "chunk_a": task.chunk_a.meta(), "chunk_b": task.chunk_b.meta(),
        "config": asdict(config),
        "timestamp": {"started_utc": _utc_now(), "finished_utc": _utc_now(),
                      "duration_s": None},
        "outcome": "failed", "failure_reason": reason,
        "error": {"type": "ChildFailure", "message": detail},
        "submission": None, "committed": [], "committed_ever": [], "messages": [],
        "turns": [], "counters": {}, "usage": {},
        "isolation": {"mode": "proc"}, "derived": {},
        "derived_by": {"harness_version": HARNESS_VERSION, "time": _utc_now()},
    }


# --------------------------------------------------------------------------
# tasks, and the code that runs them
# --------------------------------------------------------------------------

def task_key(config: HarnessConfig, chunk_a: Chunk, chunk_b: Chunk) -> str:
    """The content hash that keys a task's result."""
    return sha256_text(canonical_json(config.result_config(chunk_a, chunk_b)))[:16]


def build_tasks(spec: dict, corpus: Corpus, config: HarnessConfig) -> list[TaskSpec]:
    """Turn a spec into one task per unit, building each chunk as it goes.

    A `pages` unit slices the work's text out of a page file; anything else names a
    file to read. Either way the unit supplies chunk B, the corpus supplies chunk A,
    and the pair's content hash becomes the task id -- which is what lets a rerun
    recognise work it has already done.
    """
    books: dict[str, Chunk] = {}          # one book chunk per book, shared by its tasks
    page_files: dict[str, dict[int, str]] = {}
    tasks: list[TaskSpec] = []
    for unit in spec["units"]:
        book = unit["book"]
        if book not in books:
            books[book] = build_book_chunk(corpus, book)
        chunk_a = books[book]

        if unit["kind"] == "pages":
            # The work's text is copyrighted and lives outside the repository, in the
            # annotations folder. Refusing any other location keeps a copy from being
            # made inside the repo by accident.
            source = Path(unit["path"])
            if "data-annotations" not in source.parts:
                raise ValueError(
                    f"{unit['unit_id']}: the work's text must stay in the annotations "
                    f"folder outside the repository, not at {source}")
            if str(source) not in page_files:
                page_files[str(source)] = load_pages(source)
            chunk_b = build_pages_chunk(page_files[str(source)], int(unit["page"]),
                                        title=unit.get("title", ""))
        else:
            chunk_b = load_unit_chunk(unit)

        tasks.append(TaskSpec(task_id=task_key(config, chunk_a, chunk_b),
                              chunk_a=chunk_a, chunk_b=chunk_b))
    return tasks


def _existing_record(path: Path, task_id: str) -> dict | None:
    """A record is usable only if it parses and agrees with its own filename."""
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return record if record.get("task_id") == task_id else None


def run(spec_path: Path, config: HarnessConfig, run: RunConfig) -> dict:
    """Run every task in the spec, resuming whatever is already recorded.

    The order of what happens here matters and is the whole of P2's caching story:

    1. build the chunks, which gives every task its content hash
    2. create or read the manifest, and refuse a run directory built with a different
       result configuration
    3. work out what is pending -- everything not already recorded, plus anything
       recorded as failed, which is retried because transport failures are usually
       transient
    4. run the pending tasks, each in a process of its own, writing every record from
       the main thread as results arrive
    5. aggregate

    A task whose file already exists is never re-run, so a stopped run resumes by
    being started again with the same arguments.
    """
    from .intertext_report import aggregate, print_report

    enable_utf8_stdout()

    corpus = Corpus.load()
    spec = load_spec(spec_path)
    run_dir = run_dir_of(run, config)
    # chunk building is where a `pages` unit is sliced out of the work; the pair it
    # makes with the book is what gives the task its content hash
    tasks = build_tasks(spec, corpus, config)

    # What the drift check compares: the *settings* only, deliberately without the
    # chunks. Each task already carries its own content hash in its key, which is what
    # stops a stale result being reused when a chunk changes; repeating the first
    # task's chunks here would turn an ordinary edit to the benchmark into a hard
    # refusal. What the settings have to catch is the thing a task key cannot: two
    # configurations writing records into one directory, which `aggregate` would then
    # blend into one report.
    #
    # (Called `settings`, not `baseline`, because in this project "baseline" would read
    # as a comparison method, which is not what this is.)
    full_config = config.result_config(tasks[0].chunk_a, tasks[0].chunk_b)
    settings = {key: value for key, value in full_config.items()
                if key not in ("chunk_a", "chunk_b")}
    settings_hash = sha256_text(canonical_json(settings))

    manifest = read_manifest(run_dir)
    if manifest is None:
        manifest = {"run_id": run.run_id, "created_utc": _utc_now(),
                    "harness": {"harness_version": HARNESS_VERSION,
                                "prompt_version": PROMPT_VERSION,
                                "tools_version": TOOLS_VERSION},
                    "result_config": settings, "result_config_hash": settings_hash,
                    "run_config": {k: str(v) for k, v in vars(run).items()},
                    "environment": _environment(), "repo": _repo_state(),
                    "corpus": {"n_verses": len(corpus)},
                    "tasks": [{"task_id": t.task_id, "name": t.name,
                               "chunk_a": t.chunk_a.meta(), "chunk_b": t.chunk_b.meta()}
                              for t in tasks]}
        # Written now, before a single request, and rewritten at the end with the
        # counts. Writing it only at the end would mean an interrupted run -- the case
        # where you are most likely to change something before resuming -- left no
        # manifest, and the next run would read None, treat itself as fresh, and skip
        # the drift check entirely.
        write_json_atomic(run_dir / "manifest.json", manifest)
    else:
        check_drift(manifest, settings, run.allow_drift)

    records_dir = run_dir / "tasks"
    failed_dir = run_dir / "tasks_failed"

    # A task is pending unless a usable record already exists. A `failed` record is
    # retired to tasks_failed/ rather than overwritten, so attempts accumulate and a
    # task that needed three tries is visible as such instead of looking like one.
    pending: list[TaskSpec] = []
    skipped = 0
    for task in tasks:
        path = records_dir / task.filename()
        record = _existing_record(path, task.task_id)
        if record is None:
            pending.append(task)
        elif run.overwrite or (record.get("outcome") == "failed" and run.retry_failed):
            failed_dir.mkdir(parents=True, exist_ok=True)
            path.replace(failed_dir / f"{path.stem}.{_utc_now().replace(':', '')}.json")
            pending.append(task)
        else:
            skipped += 1
    if run.limit:
        pending = pending[:run.limit]

    print(f"[{model_slug(config)}] {len(pending)} of {len(tasks)} tasks to run "
          f"({skipped} already recorded)\n[{model_slug(config)}] run dir {run_dir}",
          flush=True)
    if not pending:
        stats = aggregate(run_dir)
        print_report(stats)
        return stats

    # Checked here, before the first task, in both cases: the parent needs the key to
    # hand it to each child, and without that check a forgotten export would mean every
    # task failing one by one with an authentication error.
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set - export it before running, "
                         "e.g. $env:DEEPSEEK_API_KEY = \"sk-...\"")

    def work(task: TaskSpec) -> dict:
        """One task, in a process of its own."""
        return _isolated(task, config, run, api_key)

    done = failed = 0
    workers = max(1, run.workers)
    print(f"[{model_slug(config)}] {workers} worker(s)", flush=True)

    # --- running the tasks, several at a time --------------------------------
    #
    # A thread is like an extra worker inside this same process. Unlike a process it
    # has no memory of its own: every thread here shares this program's variables and
    # open files. That makes threads cheap to start -- no new interpreter -- but it
    # means they can trip over each other, which is what shapes the code below.
    #
    # Why bother, if each task is a separate process anyway? Because the time goes on
    # WAITING, not computing. A task spends nearly all of its life waiting for the API
    # to answer -- minutes of it. Run one at a time and the program sits idle for
    # almost the whole run. With 8 in flight, eight waits overlap, so the same work
    # finishes in roughly an eighth of the time.
    #
    # (Threads would not help for work that keeps the processor busy: Python runs only
    # one thread's instructions at a time. This works because waiting is not
    # computing.)
    #
    # ThreadPoolExecutor is a fixed set of worker threads plus a queue of jobs. We hand
    # it every pending task at once; it gives them out to whichever worker is free, and
    # never runs more than `workers` at the same time. That limit matters -- the API
    # will only take so many requests at once, and each worker also holds one child
    # process open.
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        # submit() does not run the task. It puts it in the queue and returns a Future:
        # a placeholder for a result that does not exist yet. This dict keeps track of
        # which placeholder belongs to which task, so when a result arrives we know
        # whose it is.
        futures = {pool.submit(work, task): task for task in pending}
        # as_completed hands back the futures one at a time, in the order they FINISH --
        # not the order they were submitted. A quick task submitted last can arrive
        # first, which is why the loop uses the dict above rather than a counter.
        for number, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                # The worker's return value. If the worker raised instead, the same
                # exception is re-raised here, in the main thread -- that is how an
                # error from another thread reaches code that can deal with it.
                record = future.result()
            except Exception as exc:                  # a worker-level surprise
                record = _child_failure(task, config, run, "internal_error", repr(exc))
            # This loop runs in the MAIN thread -- the one you started. The workers
            # only return values; nothing writes to the run directory from inside them.
            # One writer means two results can never be written at once, and every
            # failure is handled in one place instead of scattered across threads.
            write_json_atomic(records_dir / task.filename(), record)
            counters = record.get("counters") or {}
            if record["outcome"] == "failed":
                failed += 1
                print(f"[{model_slug(config)} {number}/{len(pending)}] {task.name}: "
                      f"FAILED {record.get('failure_reason')}", file=sys.stderr, flush=True)
            else:
                done += 1
                print(f"[{model_slug(config)} {number}/{len(pending)}] {task.name}: "
                      f"{record['outcome']}  {len(record['committed'])} pairs  "
                      f"{counters.get('position_queries', 0)} lookups  "
                      f"{counters.get('add_pair_rejected', 0)} rejected  "
                      f"{len(record['turns'])} turns", flush=True)
    except KeyboardInterrupt:
        # Ctrl-C, which lands in the main thread while it is inside this loop.
        #   wait=False      -- do not sit here waiting for the tasks still running
        #   cancel_futures  -- drop the ones still queued, that never started
        # Records already written are kept, and running again picks up the rest, so
        # interrupting costs you only the tasks that were in flight.
        print("\ninterrupted - cancelling queued tasks; finished records are kept",
              file=sys.stderr)
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        # The normal path: no interruption, so let any last workers finish before
        # carrying on to the totals below. The pool is finished with either way.
        pool.shutdown(wait=True)

    manifest["updated_utc"] = _utc_now()
    manifest["counts"] = {"planned": len(tasks), "ran": done, "failed": failed,
                          "skipped": skipped}
    write_json_atomic(run_dir / "manifest.json", manifest)
    print(f"\n[{model_slug(config)}] finished: {done} completed, {failed} failed, "
          f"{skipped} skipped")
    stats = aggregate(run_dir)
    print_report(stats)
    return stats


def dump_prompts(spec_path: Path, config: HarnessConfig, run: RunConfig,
                 count: int) -> None:
    """Write the first `count` prompts to disk and print them. No API calls."""
    enable_utf8_stdout()

    corpus = Corpus.load()
    spec = load_spec(spec_path)
    run_dir = run_dir_of(run, config)
    tasks = build_tasks(spec, corpus, config)
    prompt_dir = run_dir / "prompts"
    for task in tasks[:count]:
        messages = build_messages(task, config)
        path = write_json_atomic(prompt_dir / f"{task.slug()}.json",
                                 {"task_id": task.task_id, "name": task.name,
                                  "messages": messages,
                                  "tools": build_tools(config)})
        print(f"\n{'-' * 78}\n{task.name} (task {task.task_id}) -> {path}\n{'-' * 78}")
        for message in messages:
            body = message["content"]
            print(f"[{message['role']}] {len(body):,} chars\n"
                  f"{body[:600]}{' ...' if len(body) > 600 else ''}\n")
    print(f"wrote {len(tasks[:count])} prompts to {prompt_dir} "
          f"- no API calls were made")


# --------------------------------------------------------------------------
# offline self-check: the contract, without spending a call
# --------------------------------------------------------------------------

class ScriptedTransport:
    """Replays a fixed script of responses so the contract can be tested offline."""

    def __init__(self, script: Sequence[Any]):
        self.script = list(script)
        self.requests: list[dict] = []
        self._serial = 0

    def __call__(self, payload: dict) -> tuple[dict, dict]:
        self.requests.append(payload)
        if not self.script:
            raise DeepSeekError("the script ran out")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, {"attempts": 1, "latency_s": 0.0, "statuses": [200],
                      "n_429": 0, "n_5xx": 0, "n_transport_errors": 0}


def _tool_response(*calls: tuple[str, dict], finish: str = "tool_calls",
                   serial: int = 0) -> dict:
    return {"choices": [{"finish_reason": finish, "message": {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": f"call_{serial}_{i}", "type": "function",
                        "function": {"name": name,
                                     "arguments": json.dumps(args, ensure_ascii=False)}}
                       for i, (name, args) in enumerate(calls)]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


def _stop_response(text: str = "I have finished.") -> dict:
    return {"choices": [{"finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5}}


def _length_response() -> dict:
    return {"choices": [{"finish_reason": "length",
                         "message": {"role": "assistant", "content": "I was cut o"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


def run_selfcheck() -> int:
    """Exercise the gates, the guards and the failure classification. No API calls.

    This repo has no test suite, no pytest and no CI, so this is where the contract's
    correctness is established: every gate category, both directions of the submit
    check, all three guards, and hash invariance.
    """
    enable_utf8_stdout()

    a = chunk_from_segments("book:tst", "book",
                            ["I Begyndelsen skabte Gud Himmelen og Jorden.",
                             "Og Jorden var øde og tom, og der var mørkt over dybet.",
                             "Og Gud sagde: Bliv Lys! og det blev Lys."],
                            ["Testbogen 1:1", "Testbogen 1:2", "Testbogen 1:3"],
                            builder="test-v1")
    b = build_unit_chunk("tst-unit", "Han mindedes ordene.\n\nOg Gud sagde: Bliv Lys! "
                         "og det blev Lys.\n\nResten var tavshed.", kind="blixen",
                         title="Test")
    spec = TaskSpec(task_id="t0000", chunk_a=a, chunk_b=b)
    frag = "Og Gud sagde: Bliv Lys! og det blev Lys."
    a_start = a.text.index(frag)
    b_start = b.text.index(frag)

    def good(**overrides) -> dict:
        args = {"a_start": a_start, "a_end": a_start + len(frag), "a_text": frag,
                "b_start": b_start, "b_end": b_start + len(frag), "b_text": frag,
                "relation": "quotation"}
        args.update(overrides)
        return args

    def run_script(script, **cfg) -> tuple[dict, ScriptedTransport]:
        settings = {"max_turns": 8, "stop_guard_max": 3, "repeat_threshold": 3}
        settings.update(cfg)
        transport = ScriptedTransport(script)
        return run_task(spec, HarnessConfig(**settings), transport), transport

    failures: list[str] = []
    checks = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(f"{name}: {detail}")
        print(f"  {'ok  ' if condition else 'FAIL'} {name}"
              f"{'' if condition else '  <- ' + detail}")

    def tool_notes(record: dict) -> list[dict]:
        """Every tool result in the transcript, parsed back out of its JSON string."""
        notes = []
        for message in record["messages"]:
            if message.get("role") == "tool":
                try:
                    notes.append(json.loads(message["content"]))
                except (json.JSONDecodeError, TypeError):
                    notes.append({})
        return notes

    def call_pairing_ok(record: dict) -> bool:
        """One tool message per call, in order, each carrying its own id.

        This is the invariant that matters: the API rejects a turn that leaves a
        tool call unanswered, or answers it with the wrong id.
        """
        messages = record["messages"]
        for index, message in enumerate(messages):
            if message.get("role") != "assistant" or not message.get("tool_calls"):
                continue
            expected = [call["id"] for call in message["tool_calls"]]
            following = []
            for later in messages[index + 1:]:
                if later.get("role") != "tool":
                    break
                following.append(later.get("tool_call_id"))
            if following != expected:
                return False
        return True

    print("chunk offsets")
    check("refs_for crosses a verse boundary",
          a.refs_for(a.starts[1] - 5, a.starts[1] + 5) == ["Testbogen 1:1", "Testbogen 1:2"],
          str(a.refs_for(a.starts[1] - 5, a.starts[1] + 5)))
    check("segment_at maps an offset inside verse 3",
          a.refs_for(a.starts[2] + 2, a.starts[2] + 9) == ["Testbogen 1:3"])
    check("chunk payload round-trips", Chunk.from_payload(a.as_payload()) == a)
    check("a tampered payload is refused", _refuses(a.as_payload()))

    print("\ngates")
    record, _ = run_script([_tool_response(("add_pair", good())),
                            _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("a grounded pair is accepted and reaches 'match'", record["outcome"] == "match",
          record["outcome"])
    check("the accepted pair carries both refs",
          bool(record["committed"]) and record["committed"][0]["a_refs"] == ["Testbogen 1:3"],
          str(record["committed"][:1]))

    record, transport = run_script([
        _tool_response(("add_pair", good(relation="quote"))),
        _tool_response(("add_pair", good())),
        _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("an unknown relation is a schema rejection",
          record["counters"].get("rej_schema") == 1, str(record["counters"]))
    check("the schema rejection explains the allowed values",
          "quotation" in json.dumps(record["messages"]))
    check("a rejection does not end the task",
          record["outcome"] == "match" and len(record["committed"]) == 1)

    record, _ = run_script([
        _tool_response(("add_pair", good(a_text=frag[:-1] + "X"))),
        _tool_response(("add_pair", good())),
        _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("a corrupted fragment is a verbatim rejection",
          record["counters"].get("rej_verbatim") == 1, str(record["counters"]))
    check("the re-slice failure is attributed to side A",
          record["counters"].get("rej_verbatim_a") == 1)
    check("the near-miss kind is recorded",
          any(k.startswith("near_miss_") and v for k, v in record["counters"].items()),
          str(record["counters"]))
    check("the rejection quotes what the chunk actually holds",
          "Bliv Lys" in json.dumps(record["messages"], ensure_ascii=False))

    record, _ = run_script([
        _tool_response(("add_pair", good(a_end=len(a.text) + 5))),
        _tool_response(("add_pair", good())),
        _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("an out-of-range span is rejected without crashing",
          record["counters"].get("rej_range") == 1, str(record["counters"]))

    # half a verse: the span is inside verse 3 and reproduces verbatim there, so only
    # the whole-verse rule can refuse it
    part = frag[:12]
    record, _ = run_script([
        _tool_response(("add_pair", good(a_end=a_start + len(part), a_text=part))),
        _tool_response(("add_pair", good())),
        _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("half a verse is a schema rejection, not an accepted pair",
          record["counters"].get("rej_verse_span") == 1, str(record["counters"]))
    check("the rejection says the A side must be a whole verse",
          "whole verse" in json.dumps(record["messages"], ensure_ascii=False))
    check("then the whole verse is accepted", len(record["committed"]) == 1)

    # two verses at once: legal offsets, verbatim on both sides, still not a pair
    record, _ = run_script([
        _tool_response(("add_pair", good(a_start=a.starts[1], a_end=len(a.text),
                                         a_text=a.text[a.starts[1]:]))),
        _tool_response(("submit", {"status": "no_match", "comment": ""}))])
    check("a span over two verses is refused as two claims",
          record["counters"].get("rej_verse_span") == 1
          and record["outcome"] == "no_match" and not record["committed"],
          f"{record['outcome']}/{record['counters'].get('rej_verse_span')}")
    check("the rejection names both verses",
          "Testbogen 1:2" in json.dumps(record["messages"], ensure_ascii=False)
          and "Testbogen 1:3" in json.dumps(record["messages"], ensure_ascii=False))

    record, _ = run_script([
        _tool_response(("add_pair", good())),
        _tool_response(("add_pair", good(relation="allusion"))),
        _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("the same spans with a different relation are a duplicate",
          record["counters"].get("rej_duplicate") == 1, str(record["counters"]))
    check("the duplicate message names remove_pair",
          "remove_pair" in json.dumps(record["messages"]))
    check("only one pair survives the duplicate attempt",
          len(record["committed"]) == 1)

    record, _ = run_script([
        _tool_response(("add_pair", good())),
        _tool_response(("remove_pair", {"pair_id": "p0001"})),
        _tool_response(("add_pair", good(relation="allusion"))),
        _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("remove_pair then add_pair re-labels the pair",
          record["outcome"] == "match" and record["committed"][0]["relation"] == "allusion",
          str(record["committed"][:1]))
    check("the removed pair is kept in the record",
          len(record["committed_ever"]) == 2, str(len(record["committed_ever"])))

    print("\nthe submit contract, both directions")
    record, _ = run_script([
        _tool_response(("submit", {"status": "match", "comment": ""})),
        _tool_response(("submit", {"status": "no_match", "comment": ""}))])
    check("'match' with nothing committed is rejected",
          record["counters"].get("match_without_pairs") == 1, str(record["counters"]))
    check("the task can still abstain afterwards", record["outcome"] == "no_match",
          record["outcome"])

    record, _ = run_script([
        _tool_response(("add_pair", good())),
        _tool_response(("submit", {"status": "no_match", "comment": ""})),
        _tool_response(("submit", {"status": "match", "comment": ""}))])
    check("'no_match' while holding a pair is rejected",
          record["counters"].get("no_match_with_pairs") == 1, str(record["counters"]))
    check("the agent cannot hedge its way to an abstention",
          record["outcome"] == "match", record["outcome"])

    print("\nguards")
    record, _ = run_script([_stop_response(),
                            _tool_response(("submit", {"status": "no_match",
                                                        "comment": ""}))])
    check("the stop guard fires on a prose ending",
          record["counters"].get("stop_guard_injections") == 1, str(record["counters"]))
    check("the task still ends properly", record["outcome"] == "no_match")
    check("the stop-guard directive is in the transcript",
          any("without submitting" in m.get("content", "") for m in record["messages"]))

    record, _ = run_script([_stop_response(), _stop_response(), _stop_response(),
                            _stop_response()])
    check("the stop guard gives up rather than looping",
          record["outcome"] == "failed" and record["failure_reason"] == "stop_guard_exhausted",
          f"{record['outcome']}/{record['failure_reason']}")

    repeat = ("position_lookup", {"side": "a", "query": "Bliv Lys"})
    record, _ = run_script([_tool_response(repeat), _tool_response(repeat),
                            _tool_response(repeat),
                            _tool_response(("submit", {"status": "no_match",
                                                        "comment": ""}))])
    check("the repetition guard fires on the third identical call",
          record["counters"].get("repeat_guard_injections") == 1, str(record["counters"]))

    record, _ = run_script([_tool_response(repeat), _tool_response(repeat),
                            _tool_response(("submit", {"status": "no_match",
                                                        "comment": ""}))])
    check("two identical calls are not yet a loop",
          record["counters"].get("repeat_guard_injections") is None,
          str(record["counters"]))

    record, _ = run_script([_tool_response(("position_lookup", {"side": "a", "query": f"Lys {i}"}))
                            for i in range(6)], max_turns=3)
    check("the turn cap ends the task as failed",
          record["outcome"] == "failed" and record["failure_reason"] == "turn_cap",
          f"{record['outcome']}/{record['failure_reason']}")
    check("the budget notice is sent before the cap",
          record["counters"].get("budget_notice") == 1, str(record["counters"]))

    print("\nfailures and malformed turns")
    record, _ = run_script([DeepSeekError("the network is down")])
    check("a transport failure is recorded as failed, not as an empty result",
          record["outcome"] == "failed" and record["failure_reason"] == "api_error",
          f"{record['outcome']}/{record['failure_reason']}")
    check("the failed record keeps its error", bool(record["error"]))

    record, _ = run_script([AuthError("bad key")])
    check("a rejected key is its own failure reason",
          record["failure_reason"] == "auth_error", str(record["failure_reason"]))

    record, _ = run_script([_length_response(),
                            _tool_response(("submit", {"status": "no_match",
                                                        "comment": ""}))])
    check("a truncated turn is discarded and the task continues",
          record["outcome"] == "no_match"
          and record["counters"].get("truncated_turns") == 1)
    check("the truncated assistant message is not replayed",
          not any(m.get("content", "").startswith("I was cut o")
                  for m in record["messages"] if m["role"] == "assistant"))

    record, _ = run_script([
        {"choices": [{"finish_reason": "tool_calls",
                      "message": {"role": "assistant", "content": ""}}], "usage": {}},
        _tool_response(("submit", {"status": "no_match", "comment": ""}))])
    check("a tool_calls finish with no calls is survivable",
          record["outcome"] == "no_match"
          and record["counters"].get("malformed_tool_calls") == 1,
          str(record["counters"]))

    print("\ntool plumbing")
    transport = ScriptedTransport([
        _tool_response(("position_lookup", {"side": "a", "query": "Bliv Lys"}),
                       ("position_lookup", {"side": "b", "query": "tavshed"})),
        _tool_response(("submit", {"status": "no_match", "comment": ""}))])
    record = run_task(spec, HarnessConfig(max_turns=4), transport)
    first_turn = record["turns"][0]
    check("parallel calls are answered one for one",
          len(first_turn["tool_results"]) == 2)
    check("each assistant tool call is answered with its own id",
          call_pairing_ok(record),
          str([m.get("tool_call_id") for m in record["messages"] if m["role"] == "tool"]))
    check("both lookups come back with offsets and context",
          sum(1 for note in tool_notes(record) if note.get("n_matches")) == 2,
          json.dumps(tool_notes(record))[:200])

    record, _ = run_script([_tool_response(("frobnicate", {})),
                            _tool_response(("submit", {"status": "no_match",
                                                        "comment": ""}))])
    check("an unknown tool is reported, not crashed on",
          record["counters"].get("unknown_tool") == 1, str(record["counters"]))

    record, _ = run_script([_tool_response(("position_lookup", {"side": "a",
                                                                "query": "not in the text"})),
                            _tool_response(("submit", {"status": "no_match",
                                                        "comment": ""}))])
    check("a zero-match lookup is counted", record["counters"].get("position_zero_match") == 1)
    zero_notes = [note for note in tool_notes(record) if note.get("n_matches") == 0]
    check("a zero-match lookup hands out no offsets at all",
          bool(zero_notes) and zero_notes[0].get("matches") == []
          and "start" not in json.dumps(zero_notes[0].get("matches")),
          json.dumps(zero_notes[:1])[:200])
    check("a zero-match lookup explains itself without giving an offset",
          bool(zero_notes) and "hint" in zero_notes[0])

    record, _ = run_script([_tool_response(("position_lookup", {"side": "a", "query": "og"})),
                            _tool_response(("submit", {"status": "no_match",
                                                        "comment": ""}))])
    multi = [note for note in tool_notes(record) if len(note.get("matches") or []) > 1]
    check("a repeated substring returns every occurrence, in order",
          bool(multi) and [m["start"] for m in multi[0]["matches"]]
          == sorted(m["start"] for m in multi[0]["matches"]),
          json.dumps(multi[:1])[:200])
    check("every match carries context as separate fields, never markers",
          bool(multi) and all("before" in m and "after" in m
                              and "[[" not in m["before"] for m in multi[0]["matches"]),
          json.dumps(multi[:1])[:200])

    print("\nhashing")
    small = chunk_from_segments("book:t", "book", ["alpha beta gamma"],
                                ["T 1:1"], builder="test-v1")
    other = chunk_from_segments("book:u", "book", ["delta epsilon"], ["U 1:1"],
                                builder="test-v1")
    base = HarnessConfig()
    reference = task_key(base, small, other)
    check("operational settings do not change the key",
          task_key(base, small, other) == reference)
    check("the model changes the key",
          task_key(HarnessConfig(model="deepseek-v4-pro"), small, other) != reference)
    check("the endpoint changes the key",
          task_key(HarnessConfig(base_url=BETA_BASE_URL), small, other) != reference)
    check("a different chunk changes the key",
          task_key(base, other, other) != reference)
    check("thinking settings change the key",
          task_key(HarnessConfig(reasoning_effort="max"), small, other) != reference)

    print("\nthe run directory")
    settings = {"model": "deepseek-flash", "max_turns": 40}

    def refuses(call, *args) -> bool:
        try:
            call(*args)
        except SystemExit:
            return True
        return False

    # What the drift check does with a directory that already holds records: refuse
    # when the settings differ, stay quiet when they do not.
    recorded = {"result_config": dict(settings)}
    check("the same settings are not drift",
          check_drift(recorded, settings, False) == [])
    check("a changed setting is drift",
          refuses(check_drift, recorded, {**settings, "model": "other"}, False))
    check("--allow-drift reports the difference instead of refusing",
          check_drift(recorded, {**settings, "model": "other"}, True) != [])
    check("a manifest recording no settings at all counts as drift",
          refuses(check_drift, {"result_config": {}}, settings, False))

    # Whether a file on disk may be treated as this task's result. The task_id stored
    # inside has to agree with the name it was found under, or a half-written or
    # hand-edited file would be served as an answer.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t__abc.json"
        check("no file means the task is not recorded",
              _existing_record(path, "abc") is None)
        path.write_text(json.dumps({"task_id": "abc"}), encoding="utf-8")
        check("a record filed under this key is found",
              (_existing_record(path, "abc") or {}).get("task_id") == "abc")
        check("a record filed under another key is not",
              _existing_record(path, "zzz") is None)
        path.write_text("{not json", encoding="utf-8")
        check("an unreadable record is treated as absent",
              _existing_record(path, "abc") is None)

    colon = TaskSpec(task_id="abc123", chunk_a=small, chunk_b=other)
    check("a colon in a chunk id never reaches a filename",
          ":" not in colon.filename() and colon.filename().endswith("__abc123.json"),
          colon.filename())
    check("two endpoints cannot share a run directory",
          run_dir_of(RunConfig(out_dir=Path("x")), base)
          != run_dir_of(RunConfig(out_dir=Path("x")),
                        HarnessConfig(base_url=BETA_BASE_URL)))

    print(f"\n{checks - len(failures)}/{checks} checks passed")
    for failure in failures:
        print(f"  FAILED {failure}")
    return 1 if failures else 0


def _refuses(payload: dict) -> bool:
    """True when a payload whose text was altered is rejected on reconstruction."""
    tampered = dict(payload)
    tampered["text"] = payload["text"] + "!"
    try:
        Chunk.from_payload(tampered)
    except ValueError:
        return True
    return False

