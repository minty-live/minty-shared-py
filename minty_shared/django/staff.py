"""The Django half of :mod:`minty_shared.staff`: a ``Q`` that matches Minty's own team, so a list
leaves them out in SQL (``.exclude(staff_q("user__"))``) rather than one row at a time."""

from __future__ import annotations

import operator
from functools import reduce

from django.db.models import Q

from minty_shared.staff import ADDRESS_FIELDS, STAFF_DOMAINS


def staff_q(prefix: str = "", fields: tuple[str, ...] = ADDRESS_FIELDS) -> Q:
    """Rows whose person is one of the team: any of ``fields`` (under ``prefix``, e.g.
    ``"user__"``) ending ``@<staff domain>``, case ignored. ``fields=("email",)`` for an
    invitation, which has one address."""
    return reduce(
        operator.or_,
        (
            Q((f"{prefix}{field}__iendswith", f"@{domain}"))
            for field in fields
            for domain in STAFF_DOMAINS
        ),
    )


def hidden_q(prefix: str = "", *, subscriber: object = None) -> Q:
    """The rows a customer must not see: the team (``staff_q``), except the entity's subscriber
    (``subscriber``, its ``entities.subscriber_user_id``), who is shown (the owner, 2026-12-22).
    ``prefix`` leads to the user (``"user__"``); the subscriber is matched on its id."""
    q = staff_q(prefix)
    if subscriber is None or str(subscriber) == "":
        return q
    return Q(q, ~Q((f"{prefix}id" if prefix else "id", subscriber)))
