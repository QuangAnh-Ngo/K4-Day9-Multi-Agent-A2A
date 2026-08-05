"""Precise rate-limit backoff shared by every Groq call site.

Each Groq free-tier key caps at 6000 tokens/minute (observed via the
x-ratelimit-* response headers), which is the real bottleneck -- far tighter
than the request-count limit. To avoid being capped by a single key, every
call rotates round-robin across every key configured in .env (GROQ_API_KEY
plus fallback_1..fallback_5, see src/config.py). On a 429 from the current
key, we immediately try the next key instead of sleeping -- another key is
very likely still under its own 6000 TPM cap. Only once every key has been
tried within the same attempt do we fall back to sleeping, using the real
`retry-after` header instead of blind exponential backoff. Each client is
built with `max_retries=0` so the SDK's own blind retry never fires.
"""
from __future__ import annotations

import itertools
import time

import groq

from src.config import GROQ_API_KEYS

_clients = [groq.Groq(api_key=key, max_retries=0) for key in GROQ_API_KEYS]
_client_cycle = itertools.cycle(range(len(_clients)))

_MAX_RETRIES = max(8, len(_clients) * 2)
_DEFAULT_WAIT_SECONDS = 5.0


def _next_client() -> groq.Groq:
    return _clients[next(_client_cycle)]


def _retry_after_seconds(exc: groq.APIStatusError) -> float:
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header is None:
        return _DEFAULT_WAIT_SECONDS
    try:
        return float(header) + 0.5
    except ValueError:
        return _DEFAULT_WAIT_SECONDS


def create_with_backoff(trace: list[dict] | None, agent_name: str, **kwargs):
    for attempt in range(_MAX_RETRIES):
        client = _next_client()
        # A fresh key almost certainly still has TPM headroom, so only sleep
        # once we've cycled through every key within this call and are still
        # getting rate-limited.
        exhausted_full_cycle = attempt >= len(_clients) - 1
        try:
            return client.chat.completions.create(**kwargs)
        except groq.RateLimitError as exc:
            wait = _retry_after_seconds(exc) if exhausted_full_cycle else 0.0
            phase = "rate_limited"
        except (groq.APITimeoutError, groq.APIConnectionError) as exc:
            wait = _DEFAULT_WAIT_SECONDS
            phase = "connection_retry"
        if trace is not None:
            trace.append(
                {
                    "agent": agent_name,
                    "phase": phase,
                    "attempt": attempt + 1,
                    "wait_seconds": wait,
                }
            )
        if wait:
            time.sleep(wait)
    return _next_client().chat.completions.create(**kwargs)
