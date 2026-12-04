"""Has a module's free trial ended - read from its subscription row, not from the hourly switch.

subscription-api's ``close-trials`` pass (hourly) is what turns a module off when its trial ends
(``entity_function_map.is_enabled``). Between ``trial_end`` and that pass the switch still says
"on", so a company was let in - and cut off mid-session at the pass (known gap, 2026-12-02).
The doors (accounts-api's hand-offs, petty-cash-api's gate) ask :func:`trial_lapsed` as well, so
the cut lands at ``trial_end``.

Only a trial the pass is CERTAIN to expire counts (subscription-api ``store.due_trials`` and
``checkout._convert_due_trials``):

* a cancelled trial (``scheduled_cancel``, never billed) past ``trial_end`` - it never converts;
* a running trial past ``trial_end`` when no due running trial of the company has a payer -
  nobody to charge.

A due trial WITH a payer may convert (card, consent, a charge) - only the pass knows, so the door
waits for it rather than shut out a company about to pay. Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

#: ``entity_module_subscription.phase`` values (subscription-api's).
PHASE_TRIAL = "trial"
PHASE_SCHEDULED_CANCEL = "scheduled_cancel"
PHASE_EXPIRED = "expired"


@dataclass(frozen=True)
class ModuleRow:
    """One ``entity_module_subscription`` row of a company - the columns the rule reads."""

    function_code: str
    phase: str
    trial_end: datetime | None = None
    first_billed_at: datetime | None = None
    payer_user_id: object | None = None


def _due(row: ModuleRow, now: datetime) -> bool:
    return row.trial_end is not None and row.trial_end <= now


def trial_lapsed(rows: Iterable[ModuleRow], function_code: str, now: datetime) -> bool:
    """True when ``function_code``'s trial is past its end and the next ``close-trials`` pass will
    expire it. ``rows`` = all of ONE company's rows (the pass bills a company's due trials as one,
    so a sibling's payer keeps this one waiting too)."""
    rows = list(rows)
    row = next((r for r in rows if str(r.function_code).upper() == function_code.upper()), None)
    if row is None or not _due(row, now):
        return False
    if row.phase == PHASE_SCHEDULED_CANCEL:
        return row.first_billed_at is None
    if row.phase != PHASE_TRIAL:
        return False
    return not any(r.payer_user_id for r in rows if r.phase == PHASE_TRIAL and _due(r, now))


def trial_ended(rows: Iterable[ModuleRow], function_code: str, now: datetime) -> bool:
    """True when ``function_code`` is off because its free trial ended: already expired by the
    pass (only a trial ends ``expired``), or :func:`trial_lapsed`."""
    rows = list(rows)
    row = next((r for r in rows if str(r.function_code).upper() == function_code.upper()), None)
    if row is not None and row.phase == PHASE_EXPIRED:
        return True
    return trial_lapsed(rows, function_code, now)
