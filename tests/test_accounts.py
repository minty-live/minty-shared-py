"""minty_shared.accounts: a company's account rules (owner, 2026-11-12), lifted from
minty-onboarding-api's accounting service so the hub's Settings checks the same."""

import pytest

from minty_shared import accounts


def test_the_next_code_follows_the_types_highest_and_skips_a_taken_one():
    rows = [("400", "expense"), ("401", "expense"), ("200", "sales"), ("402", "sales")]
    assert accounts.next_code(rows, "expense") == "403"  # 402 is taken by a sales account
    assert accounts.next_code(rows, "overheads") == "403"  # starts at 400, 400-402 taken
    assert accounts.next_code([], "depreciation") == "416"
    assert accounts.next_code([("ABC", "fixed")], "fixed") == "700"


# Minty's chart (accounting's Aggregate sheet, 14 Dec 2026): expenses run 6101..6912, with the
# catch-alls 6998 Cash over/shortage and 6999 Other Expense at the end (owner, 2026-12-21: the next
# expense code is 6913, not 7000).
CHART = [
    ("1011", "bank"),
    ("1021", "bank"),
    ("2100", "current_liability"),
    ("3001", "equity"),
    ("3002", "equity"),
    ("4011", "sales"),
    ("4022", "sales"),
    ("5001", "direct_costs"),
    ("6101", "expense"),
    ("6912", "expense"),
    ("6998", "expense"),
    ("6999", "expense"),
]


def test_the_catch_all_codes_do_not_move_the_next_code():
    assert accounts.next_code(CHART, "expense") == "6913"
    assert accounts.next_code(CHART + [("6913", "expense")], "expense") == "6914"
    assert accounts.next_code(CHART, "bank") == "1022"
    assert accounts.next_code(CHART, "sales") == "4023"
    assert accounts.next_code(CHART, "direct_costs") == "5002"
    assert accounts.next_code(CHART, "equity") == "3003"
    assert accounts.next_code(CHART, "current_liability") == "2101"


def test_a_catch_all_is_still_skipped_as_taken():
    assert accounts.next_code(CHART + [("6997", "expense")], "expense") == "7000"


def test_a_type_the_company_has_none_of_starts_after_mintys_chart():
    # 2026-12-21: after the chart's last code of the type, so a later Auto Fill never clashes
    assert accounts.next_code([], "expense") == "6913"
    assert accounts.next_code([("6998", "expense")], "expense") == "6913"  # a catch-all only
    assert accounts.next_code([], "sales") == "4023"
    assert accounts.next_code([], "direct_costs") == "5002"
    assert accounts.next_code([], "bank") == "1022"
    assert accounts.next_code([], "current_liability") == "2101"
    assert accounts.next_code([("ABC", "equity")], "equity") == "3003"


def test_the_old_chart_still_follows_its_highest():
    assert accounts.next_code([("6020", "expense"), ("6900", "expense")], "expense") == "6901"


def test_a_clean_account_passes():
    clean, fields = accounts.check_fields(
        {"code": " 469 ", "name": "Rent  and   rates", "type": "expense"}
    )
    assert fields == {}
    assert clean == {
        "code": "469",
        "name": "Rent and rates",
        "type": "expense",
        "description": None,
    }


@pytest.mark.parametrize(
    "payload, field, sentence",
    [
        ({"code": "1", "name": "X"}, "type", "Choose the account type to continue."),
        (
            {"name": "X", "type": "expense"},
            "code",
            "The code is still empty. Add a code to continue.",
        ),
        (
            {"code": "1" * 11, "name": "X", "type": "expense"},
            "code",
            "The code can be up to 10 characters. Shorten it to continue.",
        ),
        (
            {"code": "4 0", "name": "X", "type": "expense"},
            "code",
            "The code can use letters, numbers, dots and dashes. Remove the other characters.",
        ),
        (
            {"code": "1", "type": "expense"},
            "name",
            "The name is still empty. Add a name to continue.",
        ),
        (
            {"code": "1", "name": "n" * 81, "type": "expense"},
            "name",
            "The name can be up to 80 characters. Shorten it to continue.",
        ),
        (
            {"code": "1", "name": "X", "type": "expense", "description": "d" * 256},
            "description",
            "The description can be up to 255 characters. Shorten it to continue.",
        ),
    ],
)
def test_each_field_says_its_own_rule(payload, field, sentence):
    assert accounts.check_fields(payload)[1][field] == sentence


def test_a_bank_account_may_go_without_a_code():
    assert accounts.check_fields({"name": "HSBC", "type": "bank"})[1] == {}


def test_a_taken_code_or_name_names_its_holder():
    assert accounts.clash_fields("469", "Rent", "Rent") == {
        "code": "The code 469 is already used by Rent. Choose another code.",
        "name": "Another account is already called Rent. Choose another name.",
    }
    assert accounts.clash_fields("469", None, None) == {}
