"""The sign-in's row, read as minty-accounts-api's hub reads it (v0.45, the user, 2026-12-25).

A hand-off token's ``sid`` names a hub sign-in; its row is ``django_session``'s, keyed by
:func:`session_key_for` (minty-accounts-api's ``hub.session_store.session_key_for``: the same HMAC
on the shared ``SECRET_KEY``). A sign-out deletes the row, so :func:`still_open` - passed to
:func:`minty_shared.tokens.session_alive` as ``still_open`` - ends a signed-out token at once in
every API, instead of when the process's one-minute memory of "alive" runs out. A read only:
nothing is kept alive here (the touch does that).
"""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import Any

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.db import connection

#: minty-accounts-api's ``hub.session_store.KEY_SALT``.
KEY_SALT = b"minty-hub-session:"


def session_key_for(sid: str, secret: str) -> str:
    """The session key of the sign-in ``sid`` names (32 hex characters, Django's length)."""
    return hmac.new(secret.encode(), KEY_SALT + sid.encode(), hashlib.sha256).hexdigest()[:32]


def _schema() -> str:
    value = getattr(settings, "DB_SCHEMA", None)
    if not isinstance(value, str) or not re.fullmatch(r"[a-z_][a-z0-9_]*", value):
        raise ImproperlyConfigured("DB_SCHEMA is not set to a valid value (the sign-in check).")
    return value


def _cursor() -> Any:
    return connection.cursor()


def still_open(sid: str) -> bool:
    """Whether the sign-in ``sid`` names still has its row, unexpired."""
    sql = (
        f'SELECT 1 FROM "{_schema()}".django_session WHERE session_key = %s AND expire_date > now()'
    )
    with _cursor() as cursor:
        cursor.execute(sql, [session_key_for(sid, settings.SECRET_KEY)])
        return cursor.fetchone() is not None
