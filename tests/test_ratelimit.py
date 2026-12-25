"""minty_shared.ratelimit: a call refused with 429 is tried again when the service says (2026-12-23)."""

from __future__ import annotations

import pytest

from minty_shared import ratelimit


class _Answer:
    def __init__(self, status, headers=None):
        self.status_code = status
        self.headers = headers or {}


@pytest.fixture
def slept(monkeypatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr(ratelimit, "sleep", waits.append)
    return waits


def _sender(*answers):
    queue = list(answers)
    calls = []

    def send():
        calls.append(1)
        return queue.pop(0)

    send.calls = calls
    return send


def test_an_answer_that_is_not_429_is_returned_at_once(slept):
    send = _sender(_Answer(200))
    assert ratelimit.call(send, what="GET Contacts").status_code == 200
    assert len(send.calls) == 1 and slept == []


def test_a_short_wait_is_waited_out_even_while_a_person_waits(slept):
    send = _sender(_Answer(429, {"Retry-After": "2"}), _Answer(200))
    assert ratelimit.call(send, what="GET Contacts").status_code == 200
    assert slept == [2.0]


def test_a_person_waiting_never_waits_long_and_is_tried_once_more_only(slept):
    long_wait = _sender(_Answer(429, {"Retry-After": "40"}))
    assert ratelimit.call(long_wait, what="GET Contacts").status_code == 429
    assert slept == [] and len(long_wait.calls) == 1

    twice = _sender(
        _Answer(429, {"Retry-After": "1"}), _Answer(429, {"Retry-After": "1"}), _Answer(200)
    )
    assert ratelimit.call(twice, what="GET Contacts").status_code == 429
    assert slept == [1.0] and len(twice.calls) == 2


def test_a_background_job_waits_as_long_as_the_service_says(slept):
    send = _sender(
        _Answer(429, {"Retry-After": "40"}), _Answer(429, {"Retry-After": "15"}), _Answer(201)
    )
    with ratelimit.patient():
        assert ratelimit.call(send, what="POST Files").status_code == 201
    assert slept == [40.0, 15.0]


def test_a_background_job_stops_waiting_once_its_budget_is_spent(slept):
    with ratelimit.patient(budget=50, longest=60):
        first = _sender(_Answer(429, {"Retry-After": "40"}), _Answer(200))
        assert ratelimit.call(first, what="GET a").status_code == 200
        second = _sender(_Answer(429, {"Retry-After": "20"}))
        assert ratelimit.call(second, what="GET b").status_code == 429  # 10 s left: not waited
    assert slept == [40.0]


def test_a_wait_longer_than_the_longest_is_not_waited(slept):
    with ratelimit.patient(longest=30):
        send = _sender(_Answer(429, {"Retry-After": "45"}))
        assert ratelimit.call(send, what="GET a").status_code == 429
    assert slept == []


def test_the_daily_limit_is_never_waited_for(slept):
    send = _sender(_Answer(429, {"Retry-After": "2", "X-Rate-Limit-Problem": "day"}))
    with ratelimit.patient():
        assert ratelimit.call(send, what="GET a").status_code == 429
    assert slept == [] and len(send.calls) == 1


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "soon"}, {"Retry-After": "-3"}])
def test_no_usable_retry_after_waits_one_second(slept, headers):
    send = _sender(_Answer(429, headers), _Answer(200))
    assert ratelimit.call(send, what="GET a").status_code == 200
    assert slept == [1.0]


def test_an_answer_without_headers_is_handled(slept):
    class Bare:
        status_code = 429

    send = _sender(Bare(), _Answer(200))
    assert ratelimit.call(send, what="GET a").status_code == 200
    assert slept == [1.0]


def test_each_wait_is_logged(slept, caplog):
    send = _sender(
        _Answer(429, {"Retry-After": "2", "X-Rate-Limit-Problem": "minute"}), _Answer(200)
    )
    with caplog.at_level("WARNING", logger="minty_shared.ratelimit"):
        ratelimit.call(send, what="GET Contacts")
    assert "GET Contacts" in caplog.text and "minute" in caplog.text and "2 s" in caplog.text


def test_a_429_minty_held_back_is_logged_as_not_sent_to_xero(slept, caplog):
    """dev 2026-12-24: every "rate limited (429, minute limit)" line was the Xero gate's own
    stand-in (``X-Minty-Gate: busy``), read as Xero refusing (v0.46)."""
    held = {"Retry-After": "5", "X-Rate-Limit-Problem": "minute", "X-Minty-Gate": "busy"}
    with caplog.at_level("WARNING", logger="minty_shared.ratelimit"):
        ratelimit.call(_sender(_Answer(429, held)), what="Xero GET Contacts")
        with ratelimit.patient():
            ratelimit.call(_sender(_Answer(429, held), _Answer(200)), what="Xero GET Accounts")
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 2
    assert all("not sent to Xero" in line and "rate limited" not in line for line in lines)
    assert "Xero GET Contacts" in lines[0] and "not waited for" in lines[0]
    assert "Xero GET Accounts" in lines[1] and "waiting 5 s" in lines[1]


def test_patience_ends_with_its_block(slept):
    with ratelimit.patient():
        pass
    send = _sender(_Answer(429, {"Retry-After": "40"}))
    assert ratelimit.call(send, what="GET a").status_code == 429
    assert slept == []
