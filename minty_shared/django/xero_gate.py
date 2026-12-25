"""One shared Xero budget per organisation for every service and worker (the user, 2026-12-24).

Xero allows 60 calls a minute and 5 at once per organisation, across all of Minty's Xero app:
accounts-api's sync, Petty Cash's publish and Payment Request's publish spend the same allowance.
Each process waiting out its own 429s (``minty_shared.ratelimit``) still let a bulk publish of 20
bills spend the minute in seconds. :func:`send` is the one way a service calls Xero:

* **Budget:** a token bucket per organisation in ``{DB_SCHEMA}.xero_rate_budget`` (minty-db v0.41):
  ``RATE_PER_MINUTE`` tokens a minute, at most ``BURST`` saved up, one token per call (each retry
  too). No token left: wait until one comes.
* **At once:** at most ``SLOTS`` calls per organisation hold a Postgres advisory lock
  (``xero-slot:<org>:<n>``) while the call runs; a call waits for a free slot.
* **How long it waits:** while a person waits for the answer, ``QUICK_WAIT_SECONDS`` a call; inside
  ``ratelimit.patient()`` (a publish worker, a file re-send) what the block still allows, counted
  against its budget. Each wait is logged once, at INFO (v0.48: ordinary pacing, not a problem). When the wait would be longer, the call is not
  sent and answers as Xero's own 429 does (``Retry-After`` = the wait), so every caller's existing
  "Xero is busy" path applies and ``ratelimit.call`` decides whether to try again.
* **Calls kept for people** (v0.47, the user 2026-12-25): a background call (inside
  ``ratelimit.patient()``) takes a token only while more than ``PEOPLE_RESERVE`` would be left, and
  never takes the last of the ``SLOTS``, so a person's screen finds a call ready while a bulk publish
  runs (it used to win every new token and leave the screen to answer "busy"). The job's pace stays
  ``RATE_PER_MINUTE`` but for the calls people use.
* A call with no ``Xero-Tenant-Id`` header (the connections list, the token endpoint) is not
  counted: Xero's per-organisation limits do not apply to it.

The gate uses **its own autocommit connection**, never the request's: a caller inside
``transaction.atomic`` (accounts-api's sync holds its company lock while it reads Xero) would
otherwise keep the budget row locked until it commits, and an advisory lock must outlive no call.
**The connection lives for one turn** (v0.44, 2026-12-24): opened when a call starts its turn,
closed when the turn ends, and closed while it waits for the budget (nothing is held then). v0.43
kept one per thread for the thread's life, and every web server thread that had called Xero kept an
idle connection: prestaging's session pooler (15 clients) filled up and requests got 500s.

Setting ``MINTY_XERO_GATE`` (required, ``True`` or ``False``): ``False`` only in tests whose
database has no ``xero_rate_budget`` (each service's test settings say so). The gate never fails a
call on its own account silently: a database error reaches the caller.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import requests
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from minty_shared import ratelimit

logger = logging.getLogger("minty_shared.xero_gate")

#: Calls a minute per organisation - under Xero's 60, leaving room for a call no gate counted.
RATE_PER_MINUTE = 50.0
#: Tokens an idle organisation saves up: a short burst goes at once, a long run is paced.
BURST = 10.0
#: Calls at once per organisation (Xero allows 5).
SLOTS = 4
#: Tokens a background call (inside ``ratelimit.patient()``) leaves for people's calls.
PEOPLE_RESERVE = 2.0
#: The longest a call waits for its turn while a person waits for the answer.
QUICK_WAIT_SECONDS = 10.0
#: How often a call waiting for a slot looks again.
SLOT_POLL_SECONDS = 0.25
#: The least ``Retry-After`` a held-back call answers: longer than ``ratelimit`` waits while a person
#: waits, so the refusal is not tried again at once (the front end tries again after it).
BUSY_RETRY_AFTER_SECONDS = 5

TENANT_HEADER = "Xero-Tenant-Id"
_ORG = re.compile(r"[0-9a-fA-F-]{32,36}")

_local = threading.local()


class GateBusy(Exception):  # noqa: N818 - a wait too long, not an error: the caller says "busy"
    """The organisation's turn is further away than this call may wait. ``wait``: seconds until it
    would have come (the ``Retry-After`` of the 429 :func:`send` answers instead)."""

    def __init__(self, org: str, wait: float):
        super().__init__(f"Xero budget for {org}: next turn in {wait:.1f} s")
        self.org = org
        self.wait = wait


# ---- settings ------------------------------------------------------------------------------------


def enabled() -> bool:
    value = getattr(settings, "MINTY_XERO_GATE", None)
    if not isinstance(value, bool):
        raise ImproperlyConfigured(
            "MINTY_XERO_GATE must be set to True or False (the shared Xero budget)."
        )
    return value


def _schema() -> str:
    value = getattr(settings, "DB_SCHEMA", None)
    if not isinstance(value, str) or not re.fullmatch(r"[a-z_][a-z0-9_]*", value):
        raise ImproperlyConfigured(
            "DB_SCHEMA is not set to a valid value (the shared Xero budget)."
        )
    return value


def check_settings() -> None:
    """Refuse to start without what the gate needs."""
    if enabled():
        _schema()


# ---- the gate's own connection -------------------------------------------------------------------


def _new_connection() -> Any:
    """A DB-API connection of its own to the default database, in autocommit (tests replace it)."""
    from django.db import connections

    wrapper = connections.create_connection("default")
    wrapper.ensure_connection()
    raw = wrapper.connection
    raw.autocommit = True
    _local.wrapper = wrapper  # keeps the wrapper (and so the connection) alive with the thread
    return raw


def _connection() -> Any:
    conn = getattr(_local, "conn", None)
    if conn is None or getattr(conn, "closed", False):
        conn = _local.conn = _new_connection()
    return conn


def close() -> None:
    """Close this thread's gate connection, if one is open (every turn ends with it; harmless to
    call again, as background threads still do on their way out)."""
    conn = getattr(_local, "conn", None)
    _local.conn = None
    _local.wrapper = None
    if conn is not None and not getattr(conn, "closed", False):
        conn.close()


# ---- budget and slots ----------------------------------------------------------------------------


def _take_token(org: str, reserve: float = 0.0) -> float:
    """One token from ``org``'s budget: 0 when taken, else the seconds until one comes (nothing
    taken). ``reserve``: tokens that must be left after it (a background call's
    ``PEOPLE_RESERVE``). One short transaction on the gate's connection."""
    schema = _schema()
    table = f"{schema}.xero_rate_budget"
    rate = RATE_PER_MINUTE / 60.0
    conn = _connection()
    with conn.cursor() as cur:
        cur.execute("BEGIN")
        try:
            cur.execute(
                f"SELECT tokens, EXTRACT(EPOCH FROM now() - refilled_at) FROM {table} "
                "WHERE xero_org_id = %s FOR UPDATE",
                [org],
            )
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    f"INSERT INTO {table} (xero_org_id, tokens, refilled_at) VALUES (%s, %s, now()) "
                    "ON CONFLICT (xero_org_id) DO NOTHING",
                    [org, BURST - 1],
                )
                if cur.rowcount == 1:
                    cur.execute("COMMIT")
                    return 0.0
                cur.execute(  # another worker made the row a moment ago
                    f"SELECT tokens, EXTRACT(EPOCH FROM now() - refilled_at) FROM {table} "
                    "WHERE xero_org_id = %s FOR UPDATE",
                    [org],
                )
                row = cur.fetchone()
            tokens, elapsed = float(row[0]), max(0.0, float(row[1]))
            available = min(BURST, tokens + elapsed * rate)
            taken = available >= 1.0 + reserve
            left = available - 1.0 if taken else available
            cur.execute(
                f"UPDATE {table} SET tokens = %s, refilled_at = now() WHERE xero_org_id = %s",
                [round(max(0.0, left), 3), org],
            )
            cur.execute("COMMIT")
        except BaseException:
            cur.execute("ROLLBACK")
            raise
    return 0.0 if taken else (1.0 + reserve - available) / rate


def _slot_key(org: str, slot: int) -> str:
    return f"xero-slot:{org}:{slot}"


def _try_slot(org: str, slots: int = SLOTS) -> int | None:
    conn = _connection()
    with conn.cursor() as cur:
        for slot in range(slots):
            cur.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", [_slot_key(org, slot)]
            )
            if cur.fetchone()[0]:
                return slot
    return None


def _release_slot(org: str, slot: int) -> None:
    conn = _connection()
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", [_slot_key(org, slot)])


def _wait_limit() -> float:
    allowed = ratelimit.allowance()
    return QUICK_WAIT_SECONDS if allowed is None else allowed


def _wait(
    org: str, seconds: float, why: str, waited: float, limit: float, *, log: bool = True
) -> float:
    if waited + seconds > limit:
        raise GateBusy(org, seconds)
    if log:
        logger.info("Xero budget for org %s: %s; waiting %.1f s", org, why, seconds)
    ratelimit.sleep(seconds)
    ratelimit.spend(seconds)
    return waited + seconds


@contextmanager
def turn(org: str) -> Iterator[None]:
    """Hold one of ``org``'s calls: a token from its budget and a slot, waiting as allowed; raises
    :class:`GateBusy` when the turn is further away. The slot is released when the block ends."""
    limit = _wait_limit()
    background = ratelimit.allowance() is not None
    reserve = PEOPLE_RESERVE if background else 0.0
    slots = SLOTS - 1 if background else SLOTS
    waited = 0.0
    try:
        steps = 0
        while True:
            wait = _take_token(org, reserve)
            if wait <= 0:
                break
            close()  # nothing is held while it waits for a token: no idle connection meanwhile
            # One line per wait, not per step (v0.46: callers that lost each new token to another
            # logged every 1.2 s, dozens of lines a minute)
            waited = _wait(org, wait, "no call left this minute", waited, limit, log=steps == 0)
            steps += 1
        polls = 0
        while True:
            slot = _try_slot(org, slots)
            if slot is not None:
                break
            waited = _wait(
                org,
                SLOT_POLL_SECONDS,
                f"{slots} calls already running",
                waited,
                limit,
                log=polls == 0,
            )
            polls += 1
        try:
            yield
        finally:
            _release_slot(org, slot)
    finally:
        close()  # the turn's connection never outlives it (Postgres frees any lock it still held)


# ---- the call ------------------------------------------------------------------------------------


def tenant_of(kwargs: dict) -> str | None:
    """The organisation a call is for: its ``Xero-Tenant-Id`` header, or None."""
    headers = kwargs.get("headers") or {}
    for name, value in headers.items():
        if str(name).lower() == TENANT_HEADER.lower() and value:
            org = str(value).strip()
            if not _ORG.fullmatch(org):
                raise ValueError(f"not a Xero organisation id: {org!r}")
            return org.lower()
    return None


def busy_response(url: str, wait: float) -> requests.Response:
    """What a call the gate held back answers: Xero's own 429 shape, ``Retry-After`` the wait."""
    response = requests.Response()
    response.status_code = 429
    response.url = url
    response.headers["Retry-After"] = str(max(BUSY_RETRY_AFTER_SECONDS, int(wait + 0.999)))
    response.headers["X-Rate-Limit-Problem"] = "minute"
    response.headers["X-Minty-Gate"] = "busy"
    response._content = b""
    response.encoding = "utf-8"
    return response


def send(verb: str, url: str, **kwargs: Any) -> requests.Response:
    """``requests.<verb>(url, **kwargs)`` within the organisation's shared budget, and Xero's 429
    waited out where ``ratelimit`` allows. Raises ``requests.RequestException`` when Xero can't be
    reached."""
    org = tenant_of(kwargs) if enabled() else None

    def once() -> requests.Response:
        if org is None:
            return getattr(requests, verb)(url, **kwargs)
        try:
            with turn(org):
                return getattr(requests, verb)(url, **kwargs)
        except GateBusy as busy:
            logger.warning(
                "Xero budget for org %s: %s %s held back (%.1f s to its turn)",
                org,
                verb.upper(),
                url.split("?", 1)[0],
                busy.wait,
            )
            return busy_response(url, busy.wait)

    return ratelimit.call(once, what=f"Xero {verb.upper()} {url.split('?', 1)[0]}")
