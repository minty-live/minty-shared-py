"""Minty's own team, and who may see them.

The owner (2026-12-21): people on Minty's own domains (``@oliveandvinehk.com``,
``@dailyminty.com``) are invisible to everyone else. A customer never sees them in a member list,
a picker or an invitation list, cannot act on them by id (each API answers 404), and sees
"Minty Support" with no email wherever a record names one of them (submitted by, an audit row,
the subscriber). The team still see everyone, as before. Nothing stored changes: only what is
sent to a customer.

A person is one of the team when any address they sign in or are mailed by (``email``,
``username``, ``xero_email``) is on one of :data:`STAFF_DOMAINS` exactly - case ignored, a
subdomain does not count. The viewer is always the server's own user row, never anything the
client sends. Standard library only; the Django ``Q`` for lists is ``minty_shared.django.staff``.
"""

from __future__ import annotations

from collections.abc import Mapping

#: Minty's own domains (the owner, 2026-12-21).
STAFF_DOMAINS: tuple[str, ...] = ("oliveandvinehk.com", "dailyminty.com")

#: The user row's address columns a person is judged by.
ADDRESS_FIELDS: tuple[str, ...] = ("email", "username", "xero_email")

#: What a customer sees in place of a team member's name.
SUPPORT_LABEL = "Minty Support"


def is_staff_address(address: object) -> bool:
    """Whether ``address`` is on one of Minty's own domains (case ignored)."""
    if not isinstance(address, str) or "@" not in address:
        return False
    return address.strip().rsplit("@", 1)[-1].lower() in STAFF_DOMAINS


def _field(person: object, name: str) -> object:
    if isinstance(person, Mapping):
        return person.get(name)
    return getattr(person, name, None)


def is_staff(person: object) -> bool:
    """Whether this person (a user row, or a mapping with its address fields) is one of Minty's
    own, by any address they sign in or are mailed by. ``None`` is not."""
    if person is None:
        return False
    return any(is_staff_address(_field(person, name)) for name in ADDRESS_FIELDS)


def hides(viewer: object, person: object) -> bool:
    """Whether ``person`` is hidden from ``viewer``: a team member seen by a customer. A
    ``viewer`` of ``None`` (a public share link, an email to a customer) is a customer."""
    return is_staff(person) and not is_staff(viewer)


def shown_person(viewer: object, person: object, name: str, email: str = "") -> tuple[str, str]:
    """The ``(name, email)`` to send ``viewer`` for ``person``: the real ones, or
    ``(SUPPORT_LABEL, "")`` when ``person`` is hidden from them."""
    if hides(viewer, person):
        return SUPPORT_LABEL, ""
    return name, email
