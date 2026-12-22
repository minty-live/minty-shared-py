"""minty_shared.staff: Minty's own team are invisible to customers (the owner, 2026-12-21)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from minty_shared.staff import SUPPORT_LABEL, hides, is_staff, is_staff_address, shown_person

TEAM = SimpleNamespace(
    email="jo@oliveandvinehk.com", username="jo@oliveandvinehk.com", xero_email=None
)
CUSTOMER = SimpleNamespace(email="amy@shop.hk", username="amy@shop.hk", xero_email=None)


@pytest.mark.parametrize(
    "address",
    ["jo@oliveandvinehk.com", "Jo@DailyMinty.com", " jo@dailyminty.com ", "a.b+c@DAILYMINTY.COM"],
)
def test_the_two_domains_are_the_team_whatever_the_case(address):
    assert is_staff_address(address)


@pytest.mark.parametrize(
    "address",
    [
        "jo@sub.dailyminty.com",
        "jo@dailyminty.com.hk",
        "jo@notdailyminty.com",
        "dailyminty.com",
        "",
        None,
        7,
    ],
)
def test_anything_else_is_not(address):
    assert not is_staff_address(address)


@pytest.mark.parametrize("field", ["email", "username", "xero_email"])
def test_any_address_of_the_person_counts(field):
    person = {
        "email": "amy@shop.hk",
        "username": "amy@shop.hk",
        "xero_email": None,
        field: "x@dailyminty.com",
    }
    assert is_staff(person) and is_staff(SimpleNamespace(**person))


def test_nobody_is_not_the_team():
    assert not is_staff(None) and not is_staff(SimpleNamespace())


def test_only_a_customer_looking_at_the_team_is_hidden():
    assert hides(CUSTOMER, TEAM)
    assert hides(None, TEAM)  # a share link or an email to a customer
    assert not hides(TEAM, TEAM)
    assert not hides(TEAM, CUSTOMER)
    assert not hides(CUSTOMER, CUSTOMER)


def test_a_customer_sees_minty_support_with_no_email():
    assert shown_person(CUSTOMER, TEAM, "Jo Chan", "jo@oliveandvinehk.com") == (SUPPORT_LABEL, "")
    assert SUPPORT_LABEL == "Minty Support"


def test_the_team_and_other_people_are_shown_as_they_are():
    assert shown_person(TEAM, TEAM, "Jo Chan", "jo@oliveandvinehk.com") == (
        "Jo Chan",
        "jo@oliveandvinehk.com",
    )
    assert shown_person(CUSTOMER, CUSTOMER, "Amy", "amy@shop.hk") == ("Amy", "amy@shop.hk")


def test_the_query_matches_each_address_of_each_domain():
    pytest.importorskip("django")
    from minty_shared.django.staff import staff_q

    q = staff_q("user__")
    lookups = {child for child in q.children}
    assert ("user__email__iendswith", "@dailyminty.com") in lookups
    assert ("user__xero_email__iendswith", "@oliveandvinehk.com") in lookups
    assert len(lookups) == 6 and q.connector == "OR"
    assert {c[0] for c in staff_q(fields=("email",)).children} == {"email__iendswith"}


# --- the entity's subscriber is shown (the owner, 2026-12-22) ----------------------------------
SUBSCRIBER_ID = "5b0c6a3e-0000-0000-0000-00000000000a"
TEAM_SUBSCRIBER = SimpleNamespace(
    id=SUBSCRIBER_ID, email="sam@dailyminty.com", username="sam@dailyminty.com", xero_email=None
)


def test_a_team_member_holding_the_subscription_is_shown_to_that_entity():
    assert not hides(CUSTOMER, TEAM_SUBSCRIBER, subscriber=SUBSCRIBER_ID)
    assert not hides(None, TEAM_SUBSCRIBER, subscriber=SUBSCRIBER_ID)
    assert shown_person(
        CUSTOMER, TEAM_SUBSCRIBER, "Sam Lee", "sam@dailyminty.com", subscriber=SUBSCRIBER_ID
    ) == ("Sam Lee", "sam@dailyminty.com")


def test_only_the_subscriber_is_shown_and_only_while_subscriber():
    assert hides(CUSTOMER, TEAM_SUBSCRIBER, subscriber="another-id")
    assert hides(CUSTOMER, TEAM_SUBSCRIBER, subscriber=None)
    assert hides(CUSTOMER, TEAM_SUBSCRIBER, subscriber="")
    assert hides(CUSTOMER, TEAM, subscriber=SUBSCRIBER_ID)  # TEAM has no id: never the subscriber
    assert hides(CUSTOMER, {**vars(TEAM_SUBSCRIBER), "id": "other"}, subscriber=SUBSCRIBER_ID)


def test_the_subscriber_is_matched_by_id_as_text():
    import uuid

    assert not hides(CUSTOMER, TEAM_SUBSCRIBER, subscriber=uuid.UUID(SUBSCRIBER_ID))
    assert not hides(
        CUSTOMER,
        {**vars(TEAM_SUBSCRIBER), "id": uuid.UUID(SUBSCRIBER_ID)},
        subscriber=SUBSCRIBER_ID,
    )


def test_the_hidden_query_keeps_the_subscriber():
    pytest.importorskip("django")
    from minty_shared.django.staff import hidden_q, staff_q

    assert str(hidden_q("user__")) == str(staff_q("user__"))
    q = hidden_q("user__", subscriber=SUBSCRIBER_ID)
    assert q.connector == "AND" and ("user__id", SUBSCRIBER_ID) in q.children[-1].children
    assert q.children[-1].negated
