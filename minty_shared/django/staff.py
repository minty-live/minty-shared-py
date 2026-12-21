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
