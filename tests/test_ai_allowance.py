"""The allowance's rules - parsing, grants and where a company stands. Pure: the database half
(reserve, the default grant, charging a grant, the per-company lock) is tested in the APIs against
a real Postgres."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from minty_shared import ai
from minty_shared.django.ai_allowance import (
    READER_INVOICE,
    READER_RECEIPT,
    SOURCE_CREDIT,
    SOURCE_CYCLE,
    SOURCE_MANUAL,
    SOURCE_TRIAL,
    GrantPlan,
    GrantSpec,
    GrantUsage,
    ModuleTerm,
    Policy,
    PolicyError,
    Subscription,
    charge_order,
    parse_grant,
    parse_policy,
    plan_grants,
    read_cost_hkd,
    summarise,
    user_rate,
)

NOW = datetime(2026, 11, 18, 9, 0, tzinfo=UTC)
#: ai_policy.hkd_per_usd as the database holds it (Google's rate, 2026-11-26).
RATE = Decimal("7.8455")
#: ai_policy.model_prices as the database holds it (the user, 2026-11-24).
PRICES = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50, "cached_input": 0.03},
    "gemini-3.5-flash": {"input": 1.50, "output": 9.00, "cached_input": 0.15},
}


def grant(tokens=None, reads=None, *, used_tokens=0, used_reads=0, expires=None, gid="g1"):
    return GrantUsage(
        id=gid,
        tokens_total=tokens,
        reads_total=reads,
        expires_at=expires,
        tokens_used=used_tokens,
        reads_used=used_reads,
    )


# --- parsing ---------------------------------------------------------------------------------


def test_a_top_up_parses_and_none_means_no_grant():
    assert parse_grant({"tokens": 10000}) == GrantSpec(tokens=10000)
    assert parse_grant({"tokens": 50000, "reads": 10, "days": 30}) == GrantSpec(50000, 10, 30)
    assert parse_grant(None) is None


@pytest.mark.parametrize(
    "raw, says",
    [
        ([10000], "must be an object"),
        ({"tokens": 10000, "credits": 5}, "unknown keys"),
        ({"days": 30}, "gives nothing"),
        ({"tokens": 0}, "at least 1"),
        ({"tokens": 10000, "days": 0}, "days must be"),
    ],
)
def test_a_grant_that_cannot_be_used_is_refused_with_its_reason(raw, says):
    with pytest.raises(PolicyError, match=says):
        parse_grant(raw)


def test_the_models_are_primary_then_backup():
    policy = parse_policy(
        "gemini-3.5-flash-lite", " gemini-3.5-flash ", None, PRICES, hkd_per_usd=RATE
    )
    assert policy.models == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    assert parse_policy("gemini-3.5-flash", "", None, PRICES, hkd_per_usd=RATE).models == [
        "gemini-3.5-flash"
    ]


def test_a_policy_without_a_primary_model_is_refused():
    with pytest.raises(PolicyError, match="primary_model"):
        parse_policy("  ", None, hkd_per_usd=RATE)


# --- each model's price (the user, 2026-11-24: ai_policy.model_prices) -------------------------


def test_every_reader_carries_each_model_s_price():
    reader = parse_policy("gemini-3.5-flash-lite", None, None, PRICES, hkd_per_usd=RATE).reader(
        READER_RECEIPT
    )
    assert reader.prices["gemini-3.5-flash-lite"] == ai.ModelPrice(0.30, 2.50, 0.03)
    assert reader.prices["gemini-3.5-flash"] == ai.ModelPrice(1.50, 9.00, 0.15)


@pytest.mark.parametrize(
    "primary, backup, prices, says",
    [
        ("gemini-3.8-flash", None, PRICES, "no price for gemini-3.8-flash"),
        ("gemini-3.5-flash", "gemini-3.8-flash", PRICES, "no price for gemini-3.8-flash"),
        ("gemini-3.5-flash", None, None, "must be an object"),
        ("gemini-3.5-flash", None, [], "must be an object"),
        ("gemini-3.5-flash", None, {"gemini-3.5-flash": {"input": 1.5, "output": 9}}, "exactly"),
        (
            "gemini-3.5-flash",
            None,
            {"gemini-3.5-flash": {"input": -1, "output": 9, "cached_input": 0.15}},
            "at least 0",
        ),
        (
            "gemini-3.5-flash",
            None,
            {"gemini-3.5-flash": {"input": "1.5", "output": 9, "cached_input": 0.15}},
            "at least 0",
        ),
    ],
)
def test_a_policy_whose_cost_cannot_be_worked_out_is_refused(primary, backup, prices, says):
    with pytest.raises(PolicyError, match=says):
        parse_policy(primary, backup, None, prices, hkd_per_usd=RATE)


# --- the readers' settings (owner, 2026-11-20: ai_policy, not the environment) ----------------


def test_each_reader_gets_its_own_switch_and_the_shared_settings():
    settings = {
        "receipt_reader_on": True,
        "invoice_reader_on": False,
        "timeout_s": 40,
        "max_output_tokens": 6000,
        "thinking_level": "medium",
        "max_file_mb": 8,
    }
    policy = parse_policy("gemini-3.5-flash", None, settings, PRICES, hkd_per_usd=RATE)
    receipt, invoice = policy.reader(READER_RECEIPT), policy.reader(READER_INVOICE)
    assert receipt.enabled is True and invoice.enabled is False
    assert (receipt.label, invoice.label) == ("receipt_ai", "invoice_ai")
    assert receipt.timeout_seconds == 40 and receipt.max_output_tokens == 6000
    assert receipt.thinking_level == "medium" and receipt.max_file_bytes == 8 * 1024 * 1024
    assert invoice.timeout_seconds == 40


def test_a_reader_ships_dark_and_keeps_the_columns_defaults():
    reader = parse_policy("gemini-3.5-flash", None, None, PRICES, hkd_per_usd=RATE).reader(
        READER_INVOICE
    )
    assert reader.enabled is False
    assert (reader.timeout_seconds, reader.max_output_tokens, reader.thinking_level) == (
        25,
        4096,
        "low",
    )
    assert reader.max_file_mb == 10


def test_an_unknown_reader_is_refused():
    with pytest.raises(ValueError, match="unknown reader"):
        parse_policy("gemini-3.5-flash", None, None, PRICES, hkd_per_usd=RATE).reader("sales")


@pytest.mark.parametrize(
    "raw, says",
    [
        ({"timeout_s": 4}, "timeout_s"),
        ({"timeout_s": 121}, "at most 120"),
        ({"max_output_tokens": 100}, "max_output_tokens"),
        ({"max_file_mb": 21}, "at most 20"),
        ({"max_file_mb": "10"}, "whole number"),
        ({"thinking_level": "extreme"}, "thinking_level"),
        ({"receipt_reader_on": "yes"}, "true or false"),
        ({"temperature": 1}, "unknown reader settings"),
        # owner, 2026-11-23: no region setting - every read is on Vertex's global endpoint
        ({"location": "global"}, "unknown reader settings"),
    ],
)
def test_a_setting_out_of_its_range_is_refused_with_its_reason(raw, says):
    with pytest.raises(PolicyError, match=says):
        parse_policy("gemini-3.5-flash", None, raw, PRICES, hkd_per_usd=RATE)


@pytest.mark.parametrize("on, expected", [(True, True), (False, False)])
def test_the_page_s_reader_follows_the_reader_s_switch(monkeypatch, on, expected):
    from minty_shared.django import ai_allowance

    policy = parse_policy(
        "gemini-3.5-flash", None, {"receipt_reader_on": on}, PRICES, hkd_per_usd=RATE
    )
    monkeypatch.setattr(ai_allowance, "load_policy", lambda: policy)
    monkeypatch.setattr(
        ai_allowance, "status", lambda entity_id, p: summarise([grant(tokens=100)], NOW)
    )
    status = ai_allowance.reader_status(READER_RECEIPT, "ent-1")
    assert status["enabled"] is expected
    assert ("percent_left" in status) is expected
    assert ai_allowance.reader_status(READER_INVOICE, "ent-1") == {"enabled": False}


def test_the_page_s_reader_says_when_this_person_first_read(monkeypatch):
    """The user, 2026-11-26: the large reading cat for a person's first day, the small one after."""
    from minty_shared.django import ai_allowance

    policy = parse_policy(
        "gemini-3.5-flash", None, {"receipt_reader_on": True}, PRICES, hkd_per_usd=RATE
    )
    monkeypatch.setattr(ai_allowance, "load_policy", lambda: policy)
    monkeypatch.setattr(
        ai_allowance, "status", lambda entity_id, p: summarise([grant(tokens=100)], NOW)
    )
    asked = []
    monkeypatch.setattr(
        ai_allowance,
        "first_read_at",
        lambda user_id: asked.append(user_id) or "2026-11-25T03:00:00+00:00",
    )
    status = ai_allowance.reader_status(READER_RECEIPT, "ent-1", "user-1")
    assert status["first_read_at"] == "2026-11-25T03:00:00+00:00" and asked == ["user-1"]
    # a switched-off reader sends nothing about the person
    assert ai_allowance.reader_status(READER_INVOICE, "ent-1", "user-1") == {"enabled": False}


def test_no_one_signed_in_has_no_first_read():
    from minty_shared.django import ai_allowance

    assert ai_allowance.first_read_at(None) is None


def test_no_usable_policy_means_no_reader(monkeypatch):
    from minty_shared.django import ai_allowance

    monkeypatch.setattr(ai_allowance, "load_policy", lambda: None)
    assert ai_allowance.reader_status(READER_RECEIPT, "ent-1") == {"enabled": False}


# --- a company's grants ----------------------------------------------------------------------


def test_a_fresh_grant_is_all_left():
    allowance = summarise([grant(tokens=10000)], NOW)
    assert (allowance.percent_left, allowance.blocked) == (100, False)
    assert allowance.reads_left is None  # nothing counts reads


def test_the_percent_left_is_of_the_tokens():
    allowance = summarise([grant(tokens=10000, used_tokens=4482)], NOW)
    assert allowance.percent_left == 56 and not allowance.blocked


def test_anything_left_never_reads_zero_percent():
    assert summarise([grant(tokens=10000, used_tokens=9990)], NOW).percent_left == 1


def test_a_used_up_grant_stops_reading_for_good():
    allowance = summarise([grant(tokens=10000, used_tokens=10450)], NOW)
    assert allowance.blocked and allowance.percent_left == 0 and allowance.resumes_at is None


def test_a_top_up_adds_to_what_is_left():
    used_up = grant(tokens=10000, used_tokens=10450, gid="first")
    top_up = grant(tokens=40000, gid="second")
    allowance = summarise([used_up, top_up], NOW)
    assert not allowance.blocked and allowance.percent_left == 100  # the spent grant is not counted


def test_an_expired_grant_no_longer_counts():
    expired = grant(tokens=10000, expires=NOW - timedelta(seconds=1))
    assert summarise([expired], NOW).blocked
    later = grant(tokens=10000, expires=NOW + timedelta(days=1))
    assert not summarise([later], NOW).blocked


def test_no_grant_and_no_default_cannot_read():
    allowance = summarise([], NOW)
    assert allowance.blocked and allowance.percent_left == 0


def test_a_reads_only_grant_counts_reads():
    allowance = summarise([grant(reads=10, used_reads=3)], NOW)
    assert (allowance.percent_left, allowance.reads_left, allowance.reads_limit) == (70, 7, 10)


def test_a_grant_with_both_caps_stops_at_the_first_used_up():
    both = grant(tokens=50000, reads=10, used_tokens=20000, used_reads=10)
    allowance = summarise([both], NOW)
    assert allowance.blocked and allowance.percent_left == 0


# --- the extra caps over every company -------------------------------------------------------


# --- HKD 20 with the subscription: its module trial, then each billing period (the user, 2026-12-02)

HKD20 = Decimal("20.00")
CYCLES = Policy("gemini-3.5-flash-lite", None, cycle_hkd=HKD20)
ANCHOR = datetime(2026, 10, 1, 4, 0, tzinfo=UTC)  # periods run from the 1st, 04:00 UTC
PERIOD_END = datetime(2026, 12, 1, 4, 0, tzinfo=UTC)  # the period 1 Nov - 1 Dec


def at(month, day):
    return datetime(2026, month, day, tzinfo=UTC)


def given(
    source, hkd, expires, *, created=NOW - timedelta(days=1), used="0", gid=None, tokens=None
):
    return GrantUsage(
        id=gid or source,
        tokens_total=tokens,
        reads_total=None,
        expires_at=expires,
        source=source,
        created_at=created,
        hkd_total=None if hkd is None else Decimal(hkd),
        hkd_used=Decimal(used),
    )


#: the AI trial a company was given on 2026-11-27, still running: charged, never given again
OLD_TRIAL = given(SOURCE_TRIAL, None, at(12, 27), created=at(11, 27), tokens=280000)


def paying(phase="active", *, first_billed=ANCHOR, until=None):
    return ModuleTerm(
        phase=phase,
        created_at=ANCHOR - timedelta(days=30),
        first_billed_at=first_billed,
        app_access_until=until,
        activated=True,
    )


def trialling(started, *, days=30, activated=False):
    return ModuleTerm(
        phase="trial",
        created_at=started,
        trial_end=started + timedelta(days=days),
        activated=activated,
    )


def subscription(*modules, paid_through=PERIOD_END):
    return Subscription(
        modules=modules, anchor_at=ANCHOR, paid_through=paid_through, past_due_days=15
    )


def test_a_module_trial_brings_hkd_20_that_ends_with_the_trial():
    started = NOW - timedelta(days=4)
    plan = plan_grants([], Subscription(modules=(trialling(started),)), CYCLES, NOW)
    assert [(d.source, d.hkd, d.expires_at) for d in plan.due] == [
        (SOURCE_CYCLE, HKD20, started + timedelta(days=30))
    ]
    assert plan.next_grant_at is None  # not activated: nothing follows the trial by itself


def test_an_activated_trial_hands_over_to_the_billing_periods_at_its_end():
    started = NOW - timedelta(days=4)
    sub = Subscription(modules=(trialling(started, activated=True),))
    assert plan_grants([], sub, CYCLES, NOW).next_grant_at == started + timedelta(days=30)


def test_only_the_first_module_s_trial_brings_it_and_it_ends_with_that_trial():
    """The user, 2026-12-03: the trial allowance runs the FIRST module's 30-day trial; a second
    module's trial (later) neither extends it nor brings another."""
    first, second = NOW - timedelta(days=10), NOW - timedelta(days=2)
    sub = Subscription(modules=(trialling(first), trialling(second)))
    plan = plan_grants([], sub, CYCLES, NOW)
    assert [d.expires_at for d in plan.due] == [first + timedelta(days=30)]  # the first's end
    held = given(SOURCE_CYCLE, "20", first + timedelta(days=30), created=NOW - timedelta(days=5))
    assert plan_grants([held], sub, CYCLES, NOW).due == ()


def test_a_later_module_s_trial_brings_nothing_more():
    lapsed = ModuleTerm(
        phase="expired", created_at=NOW - timedelta(days=90), trial_end=NOW - timedelta(days=60)
    )
    later = trialling(NOW - timedelta(days=3))
    spent = given(SOURCE_CYCLE, "20", NOW - timedelta(days=60), created=NOW - timedelta(days=80))
    sub = Subscription(modules=(lapsed, later))
    assert plan_grants([spent], sub, CYCLES, NOW).due == ()
    # even with nothing ever given: the first module's trial is over
    assert plan_grants([], sub, CYCLES, NOW).due == ()


def test_nothing_while_being_set_up_the_hkd_20_comes_with_the_first_trial():
    """The user, 2026-12-03: the HKD 20 is given only once the trials are created (the end of
    onboarding) - a company with no module row yet gets nothing."""
    assert plan_grants([], Subscription(), CYCLES, NOW) == GrantPlan()
    started = trialling(NOW - timedelta(minutes=5))
    plan = plan_grants([], Subscription(modules=(started,)), CYCLES, NOW)
    assert [(d.hkd, d.expires_at) for d in plan.due] == [(HKD20, started.trial_end)]


def test_bought_straight_away_the_company_gets_its_period_s_hkd_from_its_first_charge():
    charged = datetime(2026, 11, 3, 4, 0, tzinfo=UTC)  # 28 of the period's 30 days left
    bought = paying(first_billed=charged)  # paid straight away, no trial
    plan = plan_grants([], subscription(bought), CYCLES, at(11, 20))
    assert [d.hkd for d in plan.due] == [Decimal("18.67")]


def test_a_company_without_a_module_gets_nothing():
    assert plan_grants([], Subscription(), CYCLES, NOW) == GrantPlan()


def test_the_page_says_why_a_company_cannot_read():
    from minty_shared.django.ai_allowance import grant_allowance

    lapsed = Subscription(
        modules=(
            ModuleTerm(
                phase="expired",
                created_at=NOW - timedelta(days=40),
                trial_end=NOW - timedelta(days=10),
            ),
        )
    )
    assert grant_allowance([], CYCLES, lapsed, NOW).why == "no_subscription"
    spent = given(SOURCE_CYCLE, "20", NOW + timedelta(days=5), used="20")
    trial = Subscription(modules=(trialling(NOW - timedelta(days=25)),))
    assert grant_allowance([spent], CYCLES, trial, NOW).why == "used_up"
    assert grant_allowance([], CYCLES, trial, NOW).why is None  # it can read


def test_the_old_ai_trial_does_not_stand_in_for_the_hkd_20():
    plan = plan_grants([OLD_TRIAL], subscription(paying()), CYCLES, at(11, 30))
    assert [d.hkd for d in plan.due] == [HKD20]


def test_no_grant_without_a_running_module():
    assert plan_grants([], Subscription(), CYCLES, NOW).due == ()
    lapsed = Subscription(
        modules=(ModuleTerm(phase="expired", created_at=NOW - timedelta(days=45)),)
    )
    assert plan_grants([], lapsed, CYCLES, NOW).due == ()
    over = Subscription(modules=(trialling(NOW - timedelta(days=31)),))
    assert plan_grants([], over, CYCLES, NOW).due == ()


def test_a_full_period_gets_hkd_20_and_one_given_in_it_is_not_given_again():
    sub = subscription(paying())
    plan = plan_grants([], sub, CYCLES, at(11, 20))
    assert [(d.source, d.hkd, d.expires_at) for d in plan.due] == [
        (SOURCE_CYCLE, HKD20, PERIOD_END)
    ]
    assert plan.next_grant_at == PERIOD_END
    this_period = given(SOURCE_CYCLE, "20", PERIOD_END, created=at(11, 3))
    assert plan_grants([this_period], sub, CYCLES, at(11, 20)).due == ()
    ended_early = given(SOURCE_CYCLE, "20", at(11, 10), created=at(11, 3))
    assert plan_grants([ended_early], sub, CYCLES, at(11, 20)).due == ()


def test_last_period_s_grant_does_not_count_for_this_one():
    last = given(SOURCE_CYCLE, "20", datetime(2026, 11, 1, 4, 0, tzinfo=UTC), created=at(10, 5))
    assert [d.hkd for d in plan_grants([last], subscription(paying()), CYCLES, at(11, 20)).due] == [
        HKD20
    ]


def test_the_first_period_is_prorated_like_billing_in_whole_cents():
    # the period is 1 Nov - 1 Dec (30 days); the first charge 12 days in: 18 of 30 days are left
    joined = paying(first_billed=datetime(2026, 11, 13, 4, 0, tzinfo=UTC))
    assert [d.hkd for d in plan_grants([], subscription(joined), CYCLES, at(11, 20)).due] == [
        Decimal("12.00")
    ]
    # 5 of December's 31 days: 20 x 5/31 = 3.2258 -> HKD 3.23
    december = datetime(2027, 1, 1, 4, 0, tzinfo=UTC)
    late = paying(first_billed=datetime(2026, 12, 27, 4, 0, tzinfo=UTC))
    sub = Subscription(modules=(late,), anchor_at=ANCHOR, paid_through=december)
    assert [d.hkd for d in plan_grants([], sub, CYCLES, at(12, 28)).due] == [Decimal("3.23")]


def test_a_trial_s_grant_earlier_in_the_period_is_not_the_period_s():
    # the trial ended on 13 Nov and turned into a paid module: its grant (made 5 Nov) ran to then
    converted = paying(first_billed=datetime(2026, 11, 13, 4, 0, tzinfo=UTC))
    trial_grant = given(SOURCE_CYCLE, "20", converted.first_billed_at, created=at(11, 5))
    plan = plan_grants([trial_grant], subscription(converted), CYCLES, at(11, 20))
    assert [d.hkd for d in plan.due] == [Decimal("12.00")]


def test_paying_wins_over_a_second_module_s_trial():
    sub = subscription(paying(), trialling(at(11, 15)))
    assert [d.expires_at for d in plan_grants([], sub, CYCLES, at(11, 20)).due] == [PERIOD_END]


def test_past_due_keeps_period_grants_through_the_grace_then_none():
    late = subscription(paying("past_due"), paid_through=datetime(2026, 11, 1, 4, 0, tzinfo=UTC))
    in_grace = plan_grants([], late, CYCLES, at(11, 10))
    assert [d.hkd for d in in_grace.due] == [HKD20]
    assert in_grace.next_grant_at is None  # no renewal to count on while past due
    assert plan_grants([], late, CYCLES, at(11, 17)).due == ()  # grace over


def test_a_finished_subscription_gets_no_period_grant():
    for phase in ("cancelled", "expired"):
        assert plan_grants([], subscription(paying(phase)), CYCLES, at(11, 20)).due == ()
    no_anchor = Subscription(modules=(paying(),), paid_through=PERIOD_END)
    assert plan_grants([], no_anchor, CYCLES, at(11, 20)).due == ()


def test_a_paid_cancellation_keeps_grants_until_its_access_ends():
    leaving = subscription(paying("scheduled_cancel", until=at(12, 15)))
    plan = plan_grants([], leaving, CYCLES, at(11, 20))
    assert [d.hkd for d in plan.due] == [HKD20]
    assert plan.next_grant_at == PERIOD_END  # its access runs past the period's end
    ending = subscription(paying("scheduled_cancel", until=at(11, 25)))
    assert plan_grants([], ending, CYCLES, at(11, 20)).next_grant_at is None


def test_no_cycle_hkd_means_no_grants():
    off = Policy("gemini-3.5-flash-lite", None)
    assert plan_grants([], subscription(paying()), off, at(11, 20)) == GrantPlan()
    assert plan_grants([], Subscription(modules=(trialling(NOW),)), off, NOW) == GrantPlan()


def test_a_used_up_period_grant_resumes_at_the_next_period():
    spent = given(SOURCE_CYCLE, "20", NOW + timedelta(days=12), used="20.004")
    allowance = summarise([spent], NOW, next_grant_at=NOW + timedelta(days=12))
    assert allowance.blocked and allowance.resumes_at == NOW + timedelta(days=12)
    assert summarise([spent], NOW).resumes_at is None  # nothing follows: used up for good


def test_hkd_left_and_the_percent_are_of_the_hkd_grants():
    period = given(SOURCE_CYCLE, "20", NOW + timedelta(days=12), used="15", gid="period")
    credit = given(SOURCE_CREDIT, "5", None, gid="credit")
    allowance = summarise([period, credit], NOW)
    assert allowance.hkd_left == Decimal("10") and allowance.percent_left == 40
    assert allowance.as_dict()["hkd_left"] == "10"
    assert summarise([grant(tokens=100)], NOW).hkd_left is None


def test_a_grant_with_any_hkd_left_still_has_room():
    nearly = given(SOURCE_CYCLE, "20", None, used="19.999999")
    assert nearly.has_room(NOW) and not summarise([nearly], NOW).blocked
    assert summarise([nearly], NOW).percent_left == 1  # anything left never reads 0%


def test_the_grant_expiring_soonest_is_charged_first_and_credits_last():
    credit = given(SOURCE_CREDIT, "5", None, created=NOW - timedelta(days=20), gid="credit")
    top_up = given(
        SOURCE_MANUAL, None, None, created=NOW - timedelta(days=30), gid="top-up", tokens=50000
    )
    period = given(SOURCE_CYCLE, "20", NOW + timedelta(days=12), gid="period")
    trial = given(SOURCE_TRIAL, None, NOW + timedelta(days=2), gid="trial", tokens=280000)
    assert min([credit, top_up, period, trial], key=charge_order).id == "trial"
    assert min([credit, top_up, period], key=charge_order).id == "period"
    # no end date on either: the older (grants_of lists oldest first)
    assert min([top_up, credit], key=charge_order).id == "top-up"


def test_a_read_s_cost_is_charged_in_hkd_at_the_policy_s_rate():
    assert read_cost_hkd(0.001, CYCLES) == Decimal("0.007846")  # 0.001 x 7.8455, half up
    assert read_cost_hkd(None, CYCLES) is None
    dearer = Policy("gemini-3.5-flash-lite", None, hkd_per_usd=Decimal("8"))
    assert read_cost_hkd(Decimal("0.0025"), dearer) == Decimal("0.020000")


def test_the_policy_reads_cycle_hkd_and_the_rate_and_refuses_nonsense():
    policy = parse_policy("gemini-3.5-flash-lite", None, None, PRICES, 20, hkd_per_usd="7.8455")
    assert policy.cycle_hkd == HKD20 and policy.hkd_per_usd == Decimal("7.8455")
    assert (
        parse_policy("gemini-3.5-flash-lite", None, None, PRICES, hkd_per_usd=RATE).cycle_hkd
        is None
    )
    for size in (0, -1, "20.001", True, "abc"):
        with pytest.raises(PolicyError, match="cycle_hkd"):
            parse_policy("gemini-3.5-flash-lite", None, None, PRICES, size, hkd_per_usd=RATE)
    for rate in (0, None, "x", False):
        with pytest.raises(PolicyError, match="hkd_per_usd"):
            parse_policy("gemini-3.5-flash-lite", None, None, PRICES, hkd_per_usd=rate)


def test_credits_are_hkd_alone_to_the_cent():
    assert parse_grant({"hkd": 20}) == GrantSpec(hkd=Decimal("20.00"))
    assert parse_grant({"hkd": "5.5", "days": 30}) == GrantSpec(days=30, hkd=Decimal("5.50"))
    assert parse_grant({"hkd": 20.1}).hkd == Decimal("20.10")
    for raw, says in (
        ({"hkd": 0}, "more than 0"),
        ({"hkd": "1.005"}, "whole cents"),
        ({"hkd": 5, "tokens": 100}, "not both"),
        ({"hkd": "NaN"}, "more than 0"),
        ({"hkd": "100000000"}, "at most"),
    ):
        with pytest.raises(PolicyError, match=says):
            parse_grant(raw)


# --- one person's speed limit (the user, 2026-12-02: 10 reads a minute) ------------------------


def test_the_tenth_read_in_a_minute_stops_the_eleventh_until_the_oldest_leaves():
    times = [NOW - timedelta(seconds=s) for s in (50, 40, 30, 20, 10, 9, 8, 7, 6, 5)]
    assert user_rate(times[:9], 10, NOW) == (False, None)
    stopped, resumes = user_rate(times, 10, NOW)
    assert stopped and resumes == NOW + timedelta(seconds=10)  # the read 50 s ago leaves then
    assert user_rate(times, 10, NOW + timedelta(seconds=11)) == (False, None)


def test_reads_older_than_a_minute_do_not_count_and_none_is_no_cap():
    old = [NOW - timedelta(seconds=61)] * 20
    assert user_rate(old, 10, NOW) == (False, None)
    assert user_rate([NOW] * 50, None, NOW) == (False, None)
    stopped, resumes = user_rate([NOW - timedelta(seconds=30)] * 3, 2, NOW)
    assert stopped and resumes == NOW + timedelta(seconds=30)


def test_the_policy_reads_the_speed_limit_and_refuses_nonsense():
    policy = parse_policy(
        "gemini-3.5-flash-lite", None, None, PRICES, hkd_per_usd=RATE, user_reads_per_minute=10
    )
    assert policy.user_reads_per_minute == 10
    assert (
        parse_policy(
            "gemini-3.5-flash-lite", None, None, PRICES, hkd_per_usd=RATE
        ).user_reads_per_minute
        is None
    )
    for bad in (0, -1, "10", True):
        with pytest.raises(PolicyError, match="user_reads_per_minute"):
            parse_policy(
                "gemini-3.5-flash-lite",
                None,
                None,
                PRICES,
                hkd_per_usd=RATE,
                user_reads_per_minute=bad,
            )


def test_a_speed_limited_read_says_so_on_its_allowance():
    allowance = summarise([grant(tokens=100)], NOW)
    assert allowance.as_dict()["rate_limited"] is False


def test_the_start_allowance_ends_at_the_first_charge_when_that_comes_before_the_trial_end():
    early = datetime(2026, 11, 3, 4, 0, tzinfo=UTC)
    paid_early = ModuleTerm(
        phase="cancelled", created_at=at(11, 1), trial_end=at(12, 1), first_billed_at=early
    )
    assert Subscription(modules=(paid_early,)).start_ends_at() == early
    assert plan_grants([], Subscription(modules=(paid_early,)), CYCLES, at(11, 20)).due == ()


# --- what the AI answered and what the person saved (the user, 2026-12-23) ------------------------


def _answer_row(**over):
    from minty_shared.django.ai_allowance import AnswerRow

    base = {
        "entity_id": "e1",
        "user_id": "u1",
        "module": "petty_cash",
        "record_id": None,
        "submitted": False,
    }
    return AnswerRow(**{**base, **over})


def _refusal(row, **over):
    from minty_shared.django.ai_allowance import link_refusal

    asked = {"entity_id": "e1", "user_id": "u1", "module": "petty_cash", "record_id": "line1"}
    return link_refusal(row, **{**asked, **over})


def test_the_reader_s_own_reading_links_to_its_record_and_again_to_the_same_one():
    assert _refusal(_answer_row()) is None
    assert _refusal(_answer_row(record_id="line1", submitted=True)) is None


@pytest.mark.parametrize(
    "row, asked, says",
    [
        (None, {}, "no answer"),
        ({"entity_id": "e2"}, {}, "another company"),
        ({"module": "payment_request"}, {}, "another module"),
        ({"user_id": "u2"}, {}, "another person"),
        ({"user_id": None}, {}, "another person"),
        ({}, {"user_id": None}, "another person"),
        ({"record_id": "line9"}, {}, "another record"),
    ],
)
def test_a_reading_that_is_not_this_person_s_for_this_record_is_not_linked(row, asked, says):
    found = None if row is None else _answer_row(**row)
    assert says in _refusal(found, **asked)


def test_ids_compare_as_text_so_a_uuid_matches_its_string():
    import uuid

    company, person = uuid.uuid4(), uuid.uuid4()
    row = _answer_row(entity_id=company, user_id=person)
    assert _refusal(row, entity_id=str(company), user_id=str(person)) is None


def test_an_answer_needs_a_known_module_and_the_suggestions_object():
    from minty_shared.django.ai_allowance import (
        ANSWER_RECORD,
        link_answer,
        record_answer,
        stamp_submitted,
    )

    assert ANSWER_RECORD == {"petty_cash": "report_expense_id", "payment_request": "bill_id"}
    with pytest.raises(ValueError, match="unknown module"):
        record_answer("r", "e", "u", "tracker", {})
    with pytest.raises(TypeError, match="suggestions"):
        record_answer("r", "e", "u", "petty_cash", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown module"):
        link_answer("r", entity_id="e", user_id="u", module="tracker", record_id="x")
    with pytest.raises(ValueError, match="unknown module"):
        stamp_submitted(entity_id="e", module="tracker", record_id="x", submitted={})


def test_an_answer_is_kept_as_the_browser_gets_it():
    from datetime import date

    from minty_shared.django.ai_allowance import as_json

    kept = as_json(
        {"amount": {"value": Decimal("12.50")}, "document_date": {"value": date(2026, 12, 23)}}
    )
    assert kept == {"amount": {"value": "12.50"}, "document_date": {"value": "2026-12-23"}}


def test_a_saved_exchange_compares_key_for_key_with_the_reading_s():
    from minty_shared import fx
    from minty_shared.django.ai_allowance import EXCHANGE_KEYS, submitted_exchange

    assert set(EXCHANGE_KEYS) == set(fx.COLUMNS)
    columns = dict.fromkeys(fx.COLUMNS)
    assert submitted_exchange(columns) is None
    columns.update(
        original_currency="USD", original_amount=Decimal("10.00"), exchange_rate=Decimal("7.8")
    )
    assert submitted_exchange(columns) == {
        "original_currency": "USD",
        "original_amount": Decimal("10.00"),
        "rate": Decimal("7.8"),
        "rate_date": None,
        "date_basis": None,
        "source": None,
    }
