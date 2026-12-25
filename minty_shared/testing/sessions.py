"""pytest plugin (v0.8): no test reaches minty-accounts-api's session touch.

``pytest_plugins = ["minty_shared.testing.sessions"]`` in a service's root ``conftest.py``: every
test starts with an empty :data:`minty_shared.tokens.SESSIONS` and a fake touch in which every
sign-in lives - unless the test ends it with ``hub_sessions.end(sid)``. ``hub_sessions.calls``
lists the sids that were asked about. (v0.9) ``hub_sessions.unreachable()`` makes every touch fail
as an unreachable accounts-api would (``SessionCheckError``); ``reachable()`` undoes it. (v0.30)
``hub_sessions.owe_terms(sid)`` makes a sign-in's person owe the Terms (``TermsOwedError``);
``accept_terms(sid)`` clears it. (v0.45) It also stands in for
:func:`minty_shared.django.sessions.still_open` (when Django is installed): a sign-in ended with
``end(sid)`` has no row either.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from minty_shared import tokens


class HubSessions:
    """The fake behind ``minty_shared.tokens.touch_over_http`` in a test."""

    def __init__(self) -> None:
        self.ended: set[str] = set()
        self.calls: list[str] = []
        self.down = False
        self.owing: set[str] = set()

    def owe_terms(self, sid: str) -> None:
        self.owing.add(sid)

    def accept_terms(self, sid: str) -> None:
        self.owing.discard(sid)

    def end(self, sid: str) -> None:
        self.ended.add(sid)

    def unreachable(self) -> None:
        self.down = True

    def reachable(self) -> None:
        self.down = False

    def still_open(self, sid: str) -> bool:
        return sid not in self.ended

    def touch(self, accounts_api_url: str, secret: str, sid: str, **kwargs: Any) -> bool | str:
        self.calls.append(sid)
        if self.down:
            raise tokens.SessionCheckError("accounts-api unreachable (hub_sessions.unreachable())")
        if sid in self.ended:
            return False
        return tokens.OWES_TERMS if sid in self.owing else True


@pytest.fixture(autouse=True)
def hub_sessions(monkeypatch: pytest.MonkeyPatch) -> Iterator[HubSessions]:
    fake = HubSessions()
    monkeypatch.setattr(tokens, "touch_over_http", fake.touch)
    try:
        from minty_shared.django import sessions as session_rows
    except ImportError:  # no Django: nothing to stand in for
        pass
    else:
        monkeypatch.setattr(session_rows, "still_open", fake.still_open)
    tokens.SESSIONS.forget()
    yield fake
    tokens.SESSIONS.forget()
