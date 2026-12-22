"""minty_shared.django.ui_events: api_error and job_error rows (no database here: ``write`` is
replaced; the INSERT itself is tested against Postgres in minty-accounts-api)."""

import uuid

import pytest

pytest.importorskip("django")


@pytest.fixture
def rows(monkeypatch):
    from minty_shared.django import ui_events

    ui_events.storm.reset()
    written = []
    monkeypatch.setattr(ui_events, "write", written.append)
    return written


@pytest.fixture
def client():
    from django.test import Client

    return Client(raise_request_exception=False)


def test_an_unhandled_error_is_a_full_row(client, rows):
    sent = uuid.uuid4()
    resp = client.get(f"/api/reports/{uuid.uuid4()}/publish", headers={"X-Request-ID": str(sent)})
    assert resp.status_code == 500
    assert resp["X-Request-ID"] == sent.hex
    (row,) = rows
    assert (
        row["event_type"] == "api_error" and row["app"] == "api" and row["service"] == "shared-test"
    )
    assert row["endpoint"] == "/api/reports/{report_id}/publish"
    assert row["http_method"] == "GET" and row["http_status"] == 500
    assert row["error_class"] == "RuntimeError"
    assert row["error_location"].startswith("tests.djangoapp.urls:publish:")
    assert len(row["stack_hash"]) == 16
    assert row["error_message"] == "publish fell over"
    assert row["request_id"] == sent
    assert row["user_id"] == uuid.UUID(int=1) and row["entity_id"] == uuid.UUID(int=2)
    assert row["duration_ms"] is not None and row["duration_ms"] >= 0


def test_a_request_without_an_id_gets_one_and_the_row_carries_it(client, rows):
    resp = client.get("/api/boom")
    assert uuid.UUID(resp["X-Request-ID"]) == rows[0]["request_id"]


def test_refusals_403_409_422_are_rows_named_by_class_without_their_sentence(client, rows):
    assert (
        client.post("/api/items", {"payee_name": "x"}, content_type="application/json").status_code
        == 422
    )
    assert client.get("/api/refused").status_code == 409
    assert client.get("/api/status").status_code == 402
    assert client.get("/api/forbidden").status_code == 403
    assert [r["error_class"] for r in rows] == [
        "ValidationError",
        "ApiRefusal",
        "StatusError",
        "AuthorizationError",
    ]
    assert [r["http_status"] for r in rows] == [422, 409, 402, 403]
    assert all(r["error_message"] is None for r in rows)


@pytest.mark.parametrize("path", ["/api/private", "/api/missing", "/api/http", "/nowhere"])
def test_401_and_404_write_nothing(client, rows, path):
    assert client.get(path).status_code in (401, 404)
    assert rows == []


def test_success_writes_nothing(client, rows):
    assert client.get("/api/items").status_code == 200
    assert rows == []


def test_a_body_code_is_kept(client, rows):
    assert client.get("/api/coded").status_code == 502
    assert rows[0]["error_code"] == "XERO_TIMEOUT"


def test_the_tab_header_is_kept_only_when_it_is_a_uuid(client, rows):
    sid = uuid.uuid4()
    client.get("/api/boom", headers={"X-Minty-Session": str(sid)})
    client.get("/api/boom", headers={"X-Minty-Session": "not-a-uuid; drop table"})
    assert rows[0]["session_id"] == sid
    assert rows[1]["session_id"] is None


def test_a_plain_django_view_is_named_by_process_exception(client, rows):
    assert client.get("/plain/7/boom").status_code == 500
    assert rows[-1]["error_class"] == "ValueError"
    assert rows[-1]["endpoint"] == "/plain/{n}/boom"


def test_a_failed_write_never_changes_the_answer(client, monkeypatch, caplog):
    from minty_shared.django import ui_events

    def broken(row):
        raise RuntimeError("database gone")

    monkeypatch.setattr(ui_events, "write", broken)
    monkeypatch.setattr(ui_events, "_last_failure_log", 0.0)
    assert client.get("/api/coded").status_code == 502
    assert client.get("/api/coded").status_code == 502
    assert caplog.text.count("ui_event api_error row not written") == 1  # once a minute


def test_a_storm_writes_twenty_a_minute_then_counts(client, rows, monkeypatch):
    from minty_shared import errorinfo
    from minty_shared.django import ui_events

    clock = [0.0]
    monkeypatch.setattr(ui_events, "storm", errorinfo.Storm(limit=20, clock=lambda: clock[0]))
    for _ in range(25):
        client.get("/api/boom")
    assert len(rows) == 20
    clock[0] = 61.0
    client.get("/api/boom")
    assert len(rows) == 21 and rows[-1]["props"] == {"repeat_count": 5}


def test_one_exception_in_two_jobs_or_with_two_codes_is_two_storms(rows, monkeypatch):
    from minty_shared import errorinfo
    from minty_shared.django import ui_events

    monkeypatch.setattr(ui_events, "storm", errorinfo.Storm(limit=1, clock=lambda: 0.0))
    exc = ValueError("x")  # never raised: no frames, so one stack_hash for all four
    ui_events.record_job_error("email_sign_in_code", exc)
    ui_events.record_job_error("email_invitation", exc)
    ui_events.record_job_error("xero_sync", exc, error_code="XERO_HTTP_500")
    ui_events.record_job_error("xero_sync", exc, error_code="XERO_HTTP_503")
    ui_events.record_job_error("xero_sync", exc, error_code="XERO_HTTP_503")  # the storm
    assert [(r["job_name"], r["error_code"]) for r in rows] == [
        ("email_sign_in_code", None),
        ("email_invitation", None),
        ("xero_sync", "XERO_HTTP_500"),
        ("xero_sync", "XERO_HTTP_503"),
    ]


def test_a_skipped_route_writes_nothing(rows):
    from django.http import HttpResponse
    from django.test import RequestFactory

    from minty_shared.django.ui_events import ApiErrorEventMiddleware, skip

    def view(request):
        skip(request)
        return HttpResponse(status=429)

    ApiErrorEventMiddleware(view)(RequestFactory().post("/api/v1/ui-events"))
    assert rows == []


def test_note_errors_of_names_what_a_ninja_api_answers():
    from django.test import RequestFactory
    from ninja import NinjaAPI

    from minty_shared.django.ui_events import _NOTED_CODE, _NOTED_EXC, note_errors_of

    class DuplicateBillError(Exception):
        code = "DUPLICATE_BILL"

    api = NinjaAPI(urls_namespace="note-test")

    @api.exception_handler(DuplicateBillError)
    def dup(request, exc):
        return api.create_response(request, {"error": "Already there."}, status=409)

    note_errors_of(api)
    request = RequestFactory().get("/x")
    assert api.on_exception(request, DuplicateBillError()).status_code == 409
    assert type(getattr(request, _NOTED_EXC)).__name__ == "DuplicateBillError"
    assert getattr(request, _NOTED_CODE) == "DUPLICATE_BILL"


# ---- job_error ----------------------------------------------------------------------------------


def _fail_publish():
    raise ConnectionError("Xero returned 429 for tenant 7c7fa1d7-abad-4033-92be-7828735585b4")


def test_a_job_failure_is_recorded_and_re_raised(rows):
    from minty_shared.django.ui_events import job

    company = uuid.uuid4()
    with pytest.raises(ConnectionError), job("xero_publish_report", entity_id=company, attempt=2):
        _fail_publish()
    (row,) = rows
    assert row["event_type"] == "job_error" and row["job_name"] == "xero_publish_report"
    assert row["error_class"] == "ConnectionError"
    assert row["error_location"].startswith("tests.test_ui_events:_fail_publish:")
    assert row["error_message"] == "Xero returned <n> for tenant <uuid>"
    assert row["entity_id"] == company and row["props"] == {"attempt": 2}
    assert row["endpoint"] is None and row["http_status"] is None


def test_record_job_error_never_raises(monkeypatch, caplog):
    from minty_shared.django import ui_events

    def broken(row):
        raise RuntimeError("no db")

    monkeypatch.setattr(ui_events, "write", broken)
    monkeypatch.setattr(ui_events, "_last_failure_log", 0.0)
    ui_events.record_job_error("email_trial_reminder", ValueError("x"))
    ui_events.record_job_error("Not A Job Name", ValueError("x"))
    assert "ui_event job_error row not written" in caplog.text


def test_the_insert_qualifies_every_table():
    from minty_shared.django.ui_events import _insert_sql

    sql = _insert_sql("pettycashv3")
    for table in ("ui_event", '"user"', "user_entity", "entities", "entity_module_subscription"):
        assert f"pettycashv3.{table}" in sql
    assert "ON CONFLICT (client_event_id) DO NOTHING" in sql


def test_missing_or_bad_settings_refuse_to_start(settings):
    from django.core.exceptions import ImproperlyConfigured

    from minty_shared.django.ui_events import ApiErrorEventMiddleware

    settings.MINTY_UI_EVENT_MODULE = "BILLING"
    with pytest.raises(ImproperlyConfigured):
        ApiErrorEventMiddleware(lambda r: r)
    settings.MINTY_UI_EVENT_MODULE = "PETTY_CASH"
    ApiErrorEventMiddleware(lambda r: r)
    del settings.MINTY_UI_EVENT_SERVICE
    with pytest.raises(ImproperlyConfigured):
        ApiErrorEventMiddleware(lambda r: r)


def test_records():
    from minty_shared.django.ui_events import records

    statuses = (200, 302, 400, 401, 403, 404, 409, 422, 429, 500, 503)
    assert [s for s in statuses if records(s)] == [400, 403, 409, 422, 429, 500, 503]
