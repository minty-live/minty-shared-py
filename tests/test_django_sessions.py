"""minty_shared.django.sessions (v0.45): the sign-in's row, read as minty-accounts-api's hub reads it
(no database here: the cursor is replaced; each API reads a real row in its own tests)."""

import pytest

pytest.importorskip("django")


class _Cursor:
    def __init__(self, row):
        self.row, self.sql, self.params = row, None, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self.sql, self.params = sql, params

    def fetchone(self):
        return self.row


def test_the_key_is_accounts_apis_key(settings):
    from minty_shared.django import sessions

    # the same value minty-accounts-api's hub.session_store.session_key_for gives for this secret and sid
    assert sessions.session_key_for("sid-1", "test-secret") == "87bfd7f27cbc3a7740140bcb0d80061b"


@pytest.mark.parametrize("row, alive", [((1,), True), (None, False)])
def test_a_row_still_open_means_alive(settings, monkeypatch, row, alive):
    from minty_shared.django import sessions

    settings.SECRET_KEY, settings.DB_SCHEMA = "test-secret", "pettycashv3"
    cursor = _Cursor(row)
    monkeypatch.setattr(sessions, "_cursor", lambda: cursor)
    assert sessions.still_open("sid-1") is alive
    assert cursor.sql == (
        'SELECT 1 FROM "pettycashv3".django_session WHERE session_key = %s AND expire_date > now()'
    )
    assert cursor.params == [sessions.session_key_for("sid-1", "test-secret")]


def test_a_bad_schema_refuses(settings):
    from django.core.exceptions import ImproperlyConfigured

    from minty_shared.django import sessions

    settings.DB_SCHEMA = 'x"; drop'
    with pytest.raises(ImproperlyConfigured):
        sessions.still_open("sid-1")
