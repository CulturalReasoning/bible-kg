"""The one place that talks to the DeepSeek chat API

`tools.bws.query_deepseek` does this for the best-worst-scaling study, but it is
single-turn, hardcodes `temperature: 0`, and returns only `response.json()`. The
intertextuality harness needs the opposite on all three counts: a multi-turn loop
that controls thinking, and per-request telemetry, because a task's cost and its
record both depend on how many attempts a turn took and what the prefix cache did.

Retry policy matches the existing one so the two behave alike: exponential backoff,
`Retry-After` honoured on 429, and 401/402/403 raised immediately -- retrying a bad
key just burns time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import requests
from requests.adapters import HTTPAdapter

DEFAULT_BASE_URL = "https://api.deepseek.com"
BETA_BASE_URL = "https://api.deepseek.com/beta"   #: kept for comparison; strict
                                                  #: schemas work on the default url
ENDPOINT = "/chat/completions"
RETRIES = 5

#: requests' default pool holds 10 connections, which throttles the worker threads
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=512))


class DeepSeekError(RuntimeError):
    """Any failure that survives the retries."""


class AuthError(DeepSeekError):
    """The key was rejected; never retried."""


@dataclass
class CallMeta:
    """What one logical request cost, for the record and the report."""

    attempts: int = 0
    latency_s: float = 0.0
    statuses: list[int] = field(default_factory=list)
    n_429: int = 0
    n_5xx: int = 0
    n_transport_errors: int = 0

    def as_dict(self) -> dict:
        return {"attempts": self.attempts, "latency_s": round(self.latency_s, 3),
                "statuses": list(self.statuses), "n_429": self.n_429,
                "n_5xx": self.n_5xx, "n_transport_errors": self.n_transport_errors}


def chat(payload: dict, api_key: str, base_url: str = DEFAULT_BASE_URL,
         timeout: int = 180, session: requests.Session | None = None
         ) -> tuple[dict, CallMeta]:
    """POST one chat request, retrying transient failures.

    Returns the decoded response and the telemetry for the attempt sequence. Raises
    `AuthError` on a rejected key and `DeepSeekError` when the retries run out --
    never a fabricated empty response, so the caller can record a real failure.
    """
    url = base_url.rstrip("/") + ENDPOINT
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}
    session = session or SESSION
    meta = CallMeta()
    started = time.monotonic()
    last_error: Exception | None = None

    for attempt in range(1, RETRIES + 1):
        meta.attempts = attempt
        try:
            response = session.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            meta.n_transport_errors += 1
            time.sleep(2 ** attempt)
            continue

        meta.statuses.append(response.status_code)
        if response.status_code == 200:
            meta.latency_s = time.monotonic() - started
            return response.json(), meta
        if response.status_code in (401, 402, 403):
            raise AuthError(f"DeepSeek rejected the key (HTTP {response.status_code}); "
                            f"check DEEPSEEK_API_KEY")
        if response.status_code == 429:
            meta.n_429 += 1
            retry_after = response.headers.get("Retry-After")
            time.sleep(float(retry_after) if retry_after else 2 ** attempt)
            continue
        if response.status_code >= 500:
            meta.n_5xx += 1
        last_error = DeepSeekError(f"HTTP {response.status_code}: {response.text[:300]}")
        time.sleep(2 ** attempt)

    meta.latency_s = time.monotonic() - started
    raise DeepSeekError(f"DeepSeek request failed after {RETRIES} attempts: {last_error}")


def usage_of(response: dict[str, Any]) -> dict:
    """Token usage, including the reasoning and prefix-cache fields.

    The API puts the interesting numbers in two places: the cache counters at the top
    level, and the reasoning and cached counts nested under
    `completion_tokens_details` / `prompt_tokens_details`. Both are flattened here, so
    a record's usage block is complete on its own.
    """
    usage = response.get("usage") or {}
    keys = ("prompt_tokens", "completion_tokens", "total_tokens",
            "reasoning_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")
    flat = {key: usage[key] for key in keys if key in usage}
    for parent, wanted in (("completion_tokens_details", ("reasoning_tokens",)),
                           ("prompt_tokens_details", ("cached_tokens",))):
        for key, value in (usage.get(parent) or {}).items():
            if key in wanted and key not in flat:
                flat[key] = value
    return flat


def message_of(response: dict[str, Any]) -> dict:
    """The assistant message, as the transcript must replay it."""
    choices = response.get("choices") or []
    if not choices:
        raise DeepSeekError(f"no choices in the response: {str(response)[:200]}")
    return choices[0].get("message") or {}


def finish_reason_of(response: dict[str, Any]) -> str | None:
    choices = response.get("choices") or []
    return choices[0].get("finish_reason") if choices else None
