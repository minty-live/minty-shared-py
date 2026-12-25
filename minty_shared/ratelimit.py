"""A call a service refused for its rate limit (HTTP 429), tried again when the service says
(2026-12-23; Xero first: its 60 calls a minute per organisation were spent by a 17-line report or a
run of bills, and every 429 failed its entry outright).

``call(send, what=...)`` runs ``send()`` - any callable returning an object with ``status_code``
(and ``headers``, e.g. a ``requests.Response``) - and, on a 429, waits ``Retry-After`` seconds and
sends again:

* While a person waits for the answer (the default): only a wait of ``QUICK_WAIT_SECONDS`` or
  less, and one more try. A request must stay well inside the services' 120 s worker limit.
* Inside ``with patient():`` (a background job: a publish worker, a file re-send): waits of up to
  ``longest`` seconds each, ``budget`` seconds in all for the block, ``PATIENT_TRIES`` tries a call.
* Xero's daily limit (``X-Rate-Limit-Problem: day``) is never waited for. No usable
  ``Retry-After`` waits one second.

What is still refused comes back as the service's 429, for the caller to say "busy". A 429 means
the call was not carried out, so a create is safe to send again. Each wait is logged at WARNING.
Standard library only.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("minty_shared.ratelimit")

QUICK_WAIT_SECONDS = 3.0
QUICK_TRIES = 2
PATIENT_WAIT_SECONDS = 60.0
PATIENT_BUDGET_SECONDS = 180.0
PATIENT_TRIES = 3
DEFAULT_WAIT_SECONDS = 1.0


@dataclass
class _Patience:
    longest: float
    left: float


_patience: ContextVar[_Patience | None] = ContextVar("minty_ratelimit_patience", default=None)


def sleep(seconds: float) -> None:
    """The wait (tests replace it)."""
    time.sleep(seconds)


@contextmanager
def patient(
    budget: float = PATIENT_BUDGET_SECONDS, longest: float = PATIENT_WAIT_SECONDS
) -> Iterator[None]:
    """Inside the block, calls wait out longer limits: ``longest`` seconds a wait, ``budget`` in all."""
    token = _patience.set(_Patience(longest=float(longest), left=float(budget)))
    try:
        yield
    finally:
        _patience.reset(token)


def allowance() -> float | None:
    """Seconds this ``patient()`` block may still wait for one thing (at most ``longest``, at most
    what is left of its budget); None outside a patient block - the caller uses its own short limit.
    For a wait that is not a 429 (``minty_shared.django.xero_gate``'s shared budget)."""
    patience = _patience.get()
    if patience is None:
        return None
    return max(0.0, min(patience.longest, patience.left))


def spend(seconds: float) -> None:
    """Count ``seconds`` waited outside :func:`call` against the patient block's budget (no-op
    outside one)."""
    patience = _patience.get()
    if patience is not None:
        patience.left = max(0.0, patience.left - max(0.0, seconds))


def _headers(answer: Any) -> dict:
    headers = getattr(answer, "headers", None)
    return headers if headers is not None else {}


def _retry_after(answer: Any) -> float | None:
    """Seconds to wait, or None for a limit not worth waiting for (the daily one)."""
    headers = _headers(answer)
    if str(headers.get("X-Rate-Limit-Problem") or "").strip().lower() == "day":
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return DEFAULT_WAIT_SECONDS
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_WAIT_SECONDS
    return seconds if seconds >= 0 else DEFAULT_WAIT_SECONDS


def _wait_for(answer: Any) -> float | None:
    seconds = _retry_after(answer)
    if seconds is None:
        return None
    patience = _patience.get()
    if patience is None:
        return seconds if seconds <= QUICK_WAIT_SECONDS else None
    if seconds > patience.longest or seconds > patience.left:
        return None
    patience.left -= seconds
    return seconds


#: The header ``minty_shared.django.xero_gate`` puts on the 429 it answers without calling Xero.
HELD_BACK_HEADER = "X-Minty-Gate"


def _why(answer: Any) -> str:
    """The log's words for a 429: the service's limit, or Minty's own hold-back (v0.46: the dev
    logs of 2026-12-24 read the Xero gate's stand-in as Xero refusing)."""
    headers = _headers(answer)
    if str(headers.get(HELD_BACK_HEADER) or "").strip().lower() == "busy":
        return "held back by Minty's shared Xero budget (429, not sent to Xero)"
    return f"rate limited (429, {headers.get('X-Rate-Limit-Problem') or 'unspecified'} limit)"


def call[R](send: Callable[[], R], *, what: str) -> R:
    """``send()``, sent again after each 429 the limits allow waiting for; the last answer."""
    tries = PATIENT_TRIES if _patience.get() is not None else QUICK_TRIES
    for attempt in range(1, tries + 1):
        answer = send()
        if getattr(answer, "status_code", None) != 429 or attempt == tries:
            return answer
        wait = _wait_for(answer)
        why = _why(answer)
        if wait is None:
            logger.warning("%s: %s; not waited for", what, why)
            return answer
        logger.warning(
            "%s: %s; waiting %g s, then try %d of %d",
            what,
            why,
            wait,
            attempt + 1,
            tries,
        )
        sleep(wait)
    raise AssertionError("unreachable")  # the loop always returns
