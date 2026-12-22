"""minty_shared.errorinfo: the scrubber, where it broke, and the fingerprint."""

import pytest

from minty_shared import errorinfo


@pytest.mark.parametrize(
    ("raw", "kept"),
    [
        (
            "Xero returned 429 for tenant 7c7fa1d7-abad-4033-92be-7828735585b4",
            "Xero returned <n> for tenant <uuid>",
        ),
        ("Charge of HKD 1,234.50 failed for olive@vine.hk", "Charge of HKD <n> failed for <email>"),
        ("GET https://api.xero.com/x?tenant=1 timed out", "GET <url> timed out"),
        ("Contact 'Wellcome Supermarket' is archived", "Contact <value> is archived"),
        ('Key (name)=("Olive Wong") already exists', "Key (name)=(<value>) already exists"),
        ("token abcdefghij0123456789KLMNOP rejected", "token <token> rejected"),
        ("first line\nDETAIL: Key (email)=(a@b.c)", "first line"),
        ("", None),
        (None, None),
        ("   \n  ", None),
    ],
)
def test_scrub(raw, kept):
    assert errorinfo.scrub(raw) == kept


def test_scrub_cuts_to_300():
    assert len(errorinfo.scrub("word " * 200)) == 300


def _inner():
    raise KeyError("x")


def _outer():
    _inner()


def test_location_is_our_innermost_frame_and_the_hash_ignores_lines():
    try:
        _outer()
    except KeyError as exc:
        assert errorinfo.location(exc).startswith("tests.test_errorinfo:_inner:")
        first = errorinfo.stack_hash(exc)
        assert len(first) == 16
    try:
        _outer()
    except KeyError as exc:
        assert errorinfo.stack_hash(exc) == first


def test_a_library_frame_is_never_the_location():
    import json

    try:
        json.loads("{bad")
    except ValueError as exc:
        assert errorinfo.location(exc).startswith("tests.test_errorinfo:")


def test_the_storm_counts_and_carries():
    clock = [0.0]
    storm = errorinfo.Storm(limit=2, clock=lambda: clock[0])
    assert [storm.admit("k") for _ in range(4)] == [
        (True, None),
        (True, None),
        (False, None),
        (False, None),
    ]
    clock[0] = 60.0
    assert storm.admit("k") == (True, 2)
    assert storm.admit("other") == (True, None)
