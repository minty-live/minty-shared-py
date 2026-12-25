"""minty_shared.django.xero_gate: one shared Xero budget per organisation (2026-12-24).

The library's CI has no Postgres, so these run the gate against a fake DB-API connection that keeps
the ``xero_rate_budget`` rows and the advisory locks the way Postgres does for the statements the gate
sends. The same gate against a real database: minty-petty-cash-api's ``test_xero_gate_pg.py``.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
import requests
from django.core.exceptions import ImproperlyConfigured

from minty_shared import ratelimit
from minty_shared.django import xero_gate

ORG = "a6481110-b014-4d1b-a957-437455e73510"
OTHER = "0e5d4c2b-1111-4222-8333-944455556666"
HEADERS = {"Authorization": "Bearer x", "Xero-Tenant-Id": ORG}


class FakeDB:
    """The rows and locks every fake connection shares; ``now`` moves only when someone sleeps."""

    def __init__(self):
        self.now = 1_000.0
        self.rows: dict[str, tuple[float, float]] = {}  # org -> (tokens, refilled_at)
        self.locks: dict[str, object] = {}  # advisory key -> holding connection
        self.statements: list[str] = []
        self.opened: list[FakeConn] = []

    def open_connections(self) -> int:
        return sum(1 for c in self.opened if not c.closed)


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.db = conn.db
        self.result = None
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        db = self.db
        db.statements.append(sql.split()[0])
        if sql in ("BEGIN", "COMMIT", "ROLLBACK"):
            return
        assert "pettycashv3.xero_rate_budget" in sql or "advisory" in sql, sql
        if sql.startswith("SELECT tokens"):
            row = db.rows.get(params[0])
            self.result = (
                None if row is None else (Decimal(str(row[0])), Decimal(str(db.now - row[1])))
            )
        elif sql.startswith("INSERT"):
            if params[0] in db.rows:
                self.rowcount = 0
            else:
                db.rows[params[0]] = (float(params[1]), db.now)
                self.rowcount = 1
        elif sql.startswith("UPDATE"):
            db.rows[params[1]] = (float(params[0]), db.now)
        elif "pg_try_advisory_lock" in sql:
            holder = db.locks.get(params[0])
            if holder is None or holder is self.conn:
                db.locks[params[0]] = self.conn
                self.result = (True,)
            else:
                self.result = (False,)
        elif "pg_advisory_unlock" in sql:
            assert db.locks.get(params[0]) is self.conn, "unlock of a lock not held"
            del db.locks[params[0]]
            self.result = (True,)
        else:
            raise AssertionError(sql)

    def fetchone(self):
        return self.result


class FakeConn:
    def __init__(self, db):
        self.db = db
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


class _Answer:
    def __init__(self, status, headers=None):
        self.status_code = status
        self.headers = headers or {}


@pytest.fixture
def db(monkeypatch, settings):
    settings.MINTY_XERO_GATE = True
    settings.DB_SCHEMA = "pettycashv3"
    fake = FakeDB()
    xero_gate.close()

    def connect():
        conn = FakeConn(fake)
        fake.opened.append(conn)
        return conn

    monkeypatch.setattr(xero_gate, "_new_connection", connect)

    def sleep(seconds):
        fake.slept.append(seconds)
        fake.now += seconds

    fake.slept = []
    monkeypatch.setattr(ratelimit, "sleep", sleep)
    yield fake
    xero_gate.close()


@pytest.fixture
def xero(monkeypatch):
    """requests.get answering the queued answers (200 once the queue is empty), counting calls."""
    queue: list[_Answer] = []
    sent: list[str] = []

    def get(url, **kwargs):
        sent.append(url)
        return queue.pop(0) if queue else _Answer(200)

    monkeypatch.setattr(requests, "get", get)
    get.queue, get.sent = queue, sent
    return get


def _call():
    return xero_gate.send(
        "get", "https://api.xero.com/api.xro/2.0/Contacts", headers=HEADERS, timeout=5
    )


def test_a_burst_goes_at_once_and_a_longer_run_is_paced(db, xero):
    for _ in range(int(xero_gate.BURST)):
        assert _call().status_code == 200
    assert db.slept == []
    assert _call().status_code == 200  # the 11th waits for the next token
    assert db.slept == [pytest.approx(60 / xero_gate.RATE_PER_MINUTE)]
    assert len(xero.sent) == int(xero_gate.BURST) + 1


def test_the_budget_fills_again_while_idle_up_to_the_burst(db, xero):
    for _ in range(int(xero_gate.BURST)):
        _call()
    db.now += 3600
    for _ in range(int(xero_gate.BURST)):
        _call()
    assert db.slept == []
    tokens, _ = db.rows[ORG]
    assert tokens == 0


def test_organisations_have_their_own_budgets(db, xero):
    for _ in range(int(xero_gate.BURST)):
        _call()
    other = {"Xero-Tenant-Id": OTHER}
    assert (
        xero_gate.send(
            "get", "https://api.xero.com/api.xro/2.0/Contacts", headers=other
        ).status_code
        == 200
    )
    assert db.slept == []


def test_a_retry_after_xero_429_spends_a_token_too(db, xero):
    xero.queue.append(_Answer(429, {"Retry-After": "1"}))
    assert _call().status_code == 200
    tokens, _ = db.rows[ORG]
    assert tokens == pytest.approx(
        xero_gate.BURST - 2 + (1 * xero_gate.RATE_PER_MINUTE / 60), abs=0.01
    )


def test_no_free_slot_is_waited_for_then_answers_busy_without_calling_xero(db, xero):
    other = FakeConn(db)
    for slot in range(xero_gate.SLOTS):
        db.locks[xero_gate._slot_key(ORG, slot)] = other
    answer = _call()
    assert answer.status_code == 429
    assert answer.headers["X-Minty-Gate"] == "busy" and int(answer.headers["Retry-After"]) >= 1
    assert answer.content == b""
    assert xero.sent == []
    assert sum(db.slept) <= xero_gate.QUICK_WAIT_SECONDS


def test_a_slot_freed_while_waiting_is_taken(db, xero, monkeypatch):
    other = FakeConn(db)
    for slot in range(xero_gate.SLOTS):
        db.locks[xero_gate._slot_key(ORG, slot)] = other
    sleep = ratelimit.sleep

    def free_one(seconds):
        sleep(seconds)
        db.locks.pop(xero_gate._slot_key(ORG, 2), None)

    monkeypatch.setattr(ratelimit, "sleep", free_one)
    assert _call().status_code == 200
    assert db.slept == [xero_gate.SLOT_POLL_SECONDS]


def test_the_slot_is_released_after_the_call_even_when_it_raises(db, monkeypatch):
    def broken(url, **kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", broken)
    with pytest.raises(requests.ConnectionError):
        _call()
    assert db.locks == {}


def test_no_connection_is_left_open_after_a_call(db, xero, monkeypatch):
    """2026-12-24, prestaging: a connection kept per thread for the thread's life filled the session
    pooler (15 clients) with idle gate connections from every gunicorn thread that called Xero."""
    during: list[int] = []

    def get(url, **kwargs):
        during.append(db.open_connections())
        return _Answer(200)

    monkeypatch.setattr(requests, "get", get)
    for _ in range(3):
        assert _call().status_code == 200
    assert during == [1, 1, 1], "one connection while the call holds its slot"
    assert db.open_connections() == 0
    assert db.locks == {}


def test_no_connection_is_held_while_waiting_for_the_budget(db, xero, monkeypatch):
    open_while_waiting: list[int] = []
    sleep = ratelimit.sleep

    def watch(seconds):
        open_while_waiting.append(db.open_connections())
        sleep(seconds)

    monkeypatch.setattr(ratelimit, "sleep", watch)
    for _ in range(int(xero_gate.BURST) + 1):  # the last one waits for a token
        assert _call().status_code == 200
    assert open_while_waiting and set(open_while_waiting) == {0}
    assert db.open_connections() == 0


def test_a_wait_for_the_budget_is_logged_once_not_at_every_step(db, xero, monkeypatch, caplog):
    """dev 2026-12-24: one WARNING per 1.2 s step per caller, dozens a minute, while other callers
    took each new token first (v0.46: one line per wait)."""
    answers = iter([1.2, 1.2, 1.2, 0.0])
    monkeypatch.setattr(xero_gate, "_take_token", lambda org, reserve=0.0: next(answers))
    with caplog.at_level("INFO", logger="minty_shared.xero_gate"):
        assert _call().status_code == 200
    assert db.slept == [pytest.approx(1.2)] * 3
    waits = [r for r in caplog.records if "no call left" in r.getMessage()]
    assert [r.getMessage() for r in waits] == [
        f"Xero budget for org {ORG}: no call left this minute; waiting 1.2 s"
    ]
    # TESTING 2026-12-25: a wait is ordinary pacing (about 45 lines a 15-bill Republish) - INFO
    assert [r.levelname for r in waits] == ["INFO"]


def test_a_call_held_back_closes_its_connection(db, xero):
    other = FakeConn(db)
    for slot in range(xero_gate.SLOTS):
        db.locks[xero_gate._slot_key(ORG, slot)] = other
    assert _call().status_code == 429
    assert db.open_connections() == 0


def test_a_background_job_waits_within_its_patient_budget(db, xero):
    other = FakeConn(db)
    for slot in range(xero_gate.SLOTS):
        db.locks[xero_gate._slot_key(ORG, slot)] = other
    with ratelimit.patient(budget=2, longest=60):
        answer = _call()
        assert ratelimit.allowance() == pytest.approx(0, abs=xero_gate.SLOT_POLL_SECONDS)
    assert answer.status_code == 429 and xero.sent == []
    assert sum(db.slept) == pytest.approx(2, abs=xero_gate.SLOT_POLL_SECONDS)


def test_a_background_job_leaves_the_last_calls_for_people(db, xero):
    # 2026-12-25 (the user: "Reserve calls"): a bulk publish took every new token, so a person's
    # screen waited and then said "busy". A background call now leaves PEOPLE_RESERVE tokens.
    db.rows[ORG] = (float(xero_gate.PEOPLE_RESERVE), db.now)
    with ratelimit.patient(budget=60, longest=60):
        assert _call().status_code == 200
    assert db.slept == [pytest.approx(60 / xero_gate.RATE_PER_MINUTE)]


def test_a_person_takes_one_of_the_calls_a_background_job_leaves(db, xero):
    db.rows[ORG] = (float(xero_gate.PEOPLE_RESERVE), db.now)
    assert _call().status_code == 200
    assert db.slept == []
    tokens, _ = db.rows[ORG]
    assert tokens == pytest.approx(xero_gate.PEOPLE_RESERVE - 1)


def test_a_background_burst_stops_at_the_reserve(db, xero):
    with ratelimit.patient(budget=60, longest=60):
        for _ in range(int(xero_gate.BURST - xero_gate.PEOPLE_RESERVE)):
            assert _call().status_code == 200
    assert db.slept == []
    tokens, _ = db.rows[ORG]
    assert tokens == pytest.approx(xero_gate.PEOPLE_RESERVE)


def test_a_background_job_never_takes_the_last_slot(db, xero):
    other = FakeConn(db)
    for slot in range(xero_gate.SLOTS - 1):
        db.locks[xero_gate._slot_key(ORG, slot)] = other
    with ratelimit.patient(budget=2, longest=60):
        answer = _call()
    assert answer.status_code == 429 and xero.sent == []
    assert _call().status_code == 200  # a person gets the slot kept free
    assert len(xero.sent) == 1


def test_a_call_without_an_organisation_is_not_counted(db, xero):
    assert xero_gate.send(
        "get", "https://api.xero.com/connections", headers={"Authorization": "Bearer x"}
    )
    assert db.statements == [] and len(xero.sent) == 1


def test_switched_off_the_gate_touches_no_database(db, xero, settings):
    settings.MINTY_XERO_GATE = False
    assert _call().status_code == 200
    assert db.statements == []


def test_the_setting_is_required_and_a_bad_tenant_refused(db, xero, settings):
    del settings.MINTY_XERO_GATE
    with pytest.raises(ImproperlyConfigured):
        _call()
    settings.MINTY_XERO_GATE = True
    with pytest.raises(ValueError):
        xero_gate.send("get", "https://api.xero.com/x", headers={"Xero-Tenant-Id": "'; DROP"})
    settings.DB_SCHEMA = "bad schema"
    with pytest.raises(ImproperlyConfigured):
        xero_gate.check_settings()


def test_a_database_error_rolls_back_and_reaches_the_caller(db, xero, monkeypatch):
    def refuse(self, sql, params=()):
        self.db.statements.append(sql.split()[0])
        if sql.startswith("SELECT tokens"):
            raise RuntimeError("database down")

    monkeypatch.setattr(FakeCursor, "execute", refuse)
    with pytest.raises(RuntimeError):
        _call()
    assert db.statements[-1] == "ROLLBACK" and xero.sent == []


def test_ratelimit_allowance_and_spend():
    assert ratelimit.allowance() is None
    ratelimit.spend(5)  # no-op outside a patient block
    with ratelimit.patient(budget=30, longest=20):
        assert ratelimit.allowance() == 20
        ratelimit.spend(25)
        assert ratelimit.allowance() == 5
