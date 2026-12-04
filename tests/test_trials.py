"""minty_shared.trials: a trial is over at ``trial_end`` only when the hourly pass will expire it."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from minty_shared.trials import ModuleRow, trial_ended, trial_lapsed

NOW = datetime(2026, 12, 2, 6, 0, tzinfo=UTC)
PAST = NOW - timedelta(minutes=47)
FUTURE = NOW + timedelta(days=1)
PAYER = "5b0c6a3e-0000-0000-0000-000000000001"


def row(code="PETTY_CASH", phase="trial", trial_end=PAST, first_billed_at=None, payer=None):
    return ModuleRow(code, phase, trial_end, first_billed_at, payer)


def test_a_payerless_trial_past_its_end_has_lapsed():
    assert trial_lapsed([row()], "PETTY_CASH", NOW)


def test_a_trial_still_running_has_not_lapsed():
    assert not trial_lapsed([row(trial_end=FUTURE)], "PETTY_CASH", NOW)


def test_the_end_itself_is_the_cut():
    assert trial_lapsed([row(trial_end=NOW)], "PETTY_CASH", NOW)


def test_a_trial_with_a_payer_waits_for_the_pass_it_may_convert():
    assert not trial_lapsed([row(payer=PAYER)], "PETTY_CASH", NOW)


def test_a_due_sibling_with_a_payer_keeps_the_company_s_trials_waiting():
    rows = [row(), row("PAYMENT_REQUEST", payer=PAYER)]
    assert not trial_lapsed(rows, "PETTY_CASH", NOW)


def test_a_sibling_still_running_does_not_speak_for_a_due_trial():
    rows = [row(), row("PAYMENT_REQUEST", trial_end=FUTURE, payer=PAYER)]
    assert trial_lapsed(rows, "PETTY_CASH", NOW)


def test_a_cancelled_trial_past_its_end_has_lapsed_even_with_a_payer():
    assert trial_lapsed([row(phase="scheduled_cancel", payer=PAYER)], "PETTY_CASH", NOW)


def test_a_cancelled_paid_module_is_not_a_trial():
    assert not trial_lapsed(
        [row(phase="scheduled_cancel", first_billed_at=PAST)], "PETTY_CASH", NOW
    )


def test_paid_phases_and_missing_rows_never_lapse():
    assert not trial_lapsed([row(phase="active")], "PETTY_CASH", NOW)
    assert not trial_lapsed([row(trial_end=None)], "PETTY_CASH", NOW)
    assert not trial_lapsed([], "PETTY_CASH", NOW)
    assert not trial_lapsed([row("PAYMENT_REQUEST")], "PETTY_CASH", NOW)


def test_an_expired_row_is_a_trial_that_ended():
    assert trial_ended([row(phase="expired")], "PETTY_CASH", NOW)
    assert trial_ended([row()], "petty_cash", NOW)


def test_a_cancelled_or_absent_module_did_not_end_by_trial():
    assert not trial_ended([row(phase="cancelled")], "PETTY_CASH", NOW)
    assert not trial_ended([], "PETTY_CASH", NOW)
