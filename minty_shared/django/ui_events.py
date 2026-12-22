"""Error rows in ``ui_event``, written by every service itself (the user, 2026-12-22): one place to
find what broke without opening Render.

**api_error** - :class:`ApiErrorEventMiddleware`: one row for every answer with status 500+ and
every 4xx except 401 and 404 (400, 403, 409, 422, 429 ...). It holds the route TEMPLATE
(``/api/v1/reports/{report_id}/publish``), the method, status and request time, our error code
(:func:`note_error`, the body's ``code``), the exception's class, where in our code it broke
(``module:function:line``), a ``stack_hash`` to group identical errors, the scrubbed message (5xx
only - a 4xx's sentence is a refusal worded for the customer, so its code and class say enough),
the ``request_id`` (the trace: the front end's ``X-Request-ID``, or one made here), and the user,
company and tab (``X-Minty-Session``) when known.

**job_error** - :func:`record_job_error` / :func:`job`: background work that failed (Xero sync and
publish, emails, Stripe webhooks, scheduled jobs), with the job's name, the same error columns, the
company when known and ``props.attempt`` for a retry.

Both read ``is_internal``, ``entity_role``, ``xero_connected`` and ``plan_phase`` in the same
INSERT. **Writing a row never fails the request or the job**: it runs in a savepoint, and a failure
is logged (at most once a minute) and dropped. **Storms**: more than 20 rows a minute for one
``stack_hash`` from one process are counted instead, and the next row carries
``props.repeat_count``.

Settings: ``DB_SCHEMA`` (required), ``MINTY_UI_EVENT_SERVICE`` (required: ``accounts-api``,
``petty-cash-api`` ...), ``MINTY_UI_EVENT_MODULE`` (optional: ``PETTY_CASH`` / ``PAYMENT_REQUEST``).
``app_version`` is Render's ``RENDER_GIT_COMMIT`` (12 characters) when set.

Install the middleware right after the request-logging middleware, and call
:func:`note_errors_of` once per django-ninja API.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.db import connection, transaction
from django.http import HttpRequest, HttpResponse

from minty_shared import errorinfo, logctx
from minty_shared.staff import STAFF_DOMAINS

logger = logging.getLogger("minty_shared.ui_events")

#: The statuses that are a normal answer, not an error worth a row.
QUIET_STATUSES = frozenset({401, 404})
SESSION_HEADER = "X-Minty-Session"
SESSION_META = "HTTP_X_MINTY_SESSION"
MODULES = frozenset({"PETTY_CASH", "PAYMENT_REQUEST"})

_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_.:\-]{0,63}")
_JOB = re.compile(r"[a-z][a-z0-9_]{0,47}")
_CONVERTER = re.compile(r"<(?:[A-Za-z_][A-Za-z0-9_]*:)?([A-Za-z_][A-Za-z0-9_]*)>")
_NOTED_CODE = "_minty_error_code"
_NOTED_EXC = "_minty_error_exc"
_SKIP = "_minty_no_api_error"
_STARTED = "_minty_started"

storm = errorinfo.Storm(limit=20)


def records(status: int) -> bool:
    """Whether an answer with ``status`` gets an ``api_error`` row."""
    return status >= 500 or (400 <= status < 500 and status not in QUIET_STATUSES)


def note_error(request: HttpRequest, exc: BaseException | str) -> None:
    """Name the error behind the answer: the exception (class, place, stack) or a code of the
    API's own. django-ninja answers inside the view, so its handlers call this (see
    :func:`note_errors_of`); a plain view's exception reaches the middleware itself."""
    if isinstance(exc, str):
        if _IDENT.fullmatch(exc):
            setattr(request, _NOTED_CODE, exc)
        return
    setattr(request, _NOTED_EXC, exc)
    code = getattr(exc, "code", None)
    if isinstance(code, str) and _IDENT.fullmatch(code) and not hasattr(request, _NOTED_CODE):
        setattr(request, _NOTED_CODE, code)


def skip(request: HttpRequest) -> None:
    """No row for this answer: a route whose refusals are cheap to provoke and would turn a flood
    into writes (minty-accounts-api's own ``/api/v1/ui-events``)."""
    setattr(request, _SKIP, True)


def note_errors_of(api: Any) -> None:
    """Name every exception a django-ninja ``api`` answers (its ``on_exception`` is where each
    operation sends one): call it once, after the handlers are registered."""
    dispatch = api.on_exception

    def on_exception(request: HttpRequest, exc: Exception) -> HttpResponse:
        note_error(request, exc)
        return dispatch(request, exc)

    api.on_exception = on_exception


def endpoint_of(request: HttpRequest) -> str:
    """The route template: ``api/v1/reports/<uuid:report_id>/publish`` ->
    ``/api/v1/reports/{report_id}/publish``. A request no route matched reads ``(unresolved)``."""
    match = getattr(request, "resolver_match", None)
    route = getattr(match, "route", None) if match else None
    if not route:
        return "(unresolved)"
    template = "/" + _CONVERTER.sub(r"{\1}", route.lstrip("^").rstrip("$")).lstrip("/")
    return template[:120]


def _body_code(response: HttpResponse) -> str | None:
    if "json" not in (response.get("Content-Type") or "") or getattr(response, "streaming", False):
        return None
    try:
        body = json.loads(response.content)
    except ValueError:
        return None
    code = body.get("code") if isinstance(body, dict) else None
    return code if isinstance(code, str) and _IDENT.fullmatch(code) else None


def _uuid(value: object) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError):
        return None


def _setting(name: str, *, required: bool, pattern: str) -> str | None:
    value = getattr(settings, name, None)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ImproperlyConfigured(f"{name} is not set to a valid value (ui_event error rows).")
    return value


def _schema() -> str:
    return _setting("DB_SCHEMA", required=True, pattern=r"[a-z_][a-z0-9_]*") or ""


def _service() -> str:
    return _setting("MINTY_UI_EVENT_SERVICE", required=True, pattern=r"[a-z][a-z0-9\-]{0,23}") or ""


def _module() -> str | None:
    module = _setting("MINTY_UI_EVENT_MODULE", required=False, pattern=r"[A-Z_]+")
    if module is not None and module not in MODULES:
        raise ImproperlyConfigured(f"MINTY_UI_EVENT_MODULE must be one of {sorted(MODULES)}.")
    return module


def _version() -> str | None:
    commit = os.environ.get("RENDER_GIT_COMMIT", "").strip()
    return commit[:12] or None


def check_settings() -> None:
    """Refuse to start without what the rows need."""
    _schema()
    _service()
    _module()


# ---- the row -------------------------------------------------------------------------------------

COLUMNS = (
    "client_event_id", "app", "service", "module_code", "user_id", "entity_id", "session_id",
    "request_id", "event_type", "duration_ms", "error_code", "error_class", "error_location",
    "stack_hash", "error_message", "endpoint", "http_method", "http_status", "job_name",
    "app_version", "props",
)  # fmt: skip


def _insert_sql(schema: str) -> str:
    staff = " OR ".join(
        f"lower(btrim(u.{field})) LIKE %(staff_{i})s"
        for i, _ in enumerate(STAFF_DOMAINS)
        for field in ("email", "username", "xero_email")
    )
    placeholders = ", ".join(
        f"%({c})s::{schema}.module_code" if c == "module_code" else f"%({c})s" for c in COLUMNS
    )
    return f"""
INSERT INTO {schema}.ui_event
  (occurred_at, {", ".join(COLUMNS)}, is_internal, entity_role, xero_connected, plan_phase)
SELECT now(), {placeholders},
       COALESCE((SELECT {staff} FROM {schema}."user" u WHERE u.id = %(user_id)s), false),
       (SELECT ue.role FROM {schema}.user_entity ue
         WHERE ue.user_id = %(user_id)s AND ue.entity_id = %(entity_id)s LIMIT 1),
       (SELECT e.xero_org_id IS NOT NULL AND e.status <> 'disconnected'
          FROM {schema}.entities e WHERE e.id = %(entity_id)s),
       (SELECT s.phase FROM {schema}.entity_module_subscription s
         WHERE s.entity_id = %(entity_id)s AND s.function_code = %(module_code)s::{schema}.module_code)
ON CONFLICT (client_event_id) DO NOTHING
"""


def _error_columns(exc: BaseException | None, *, message: bool) -> dict[str, Any]:
    if exc is None:
        return {
            "error_class": None,
            "error_location": None,
            "stack_hash": None,
            "error_message": None,
        }
    return {
        "error_class": errorinfo.error_class(exc),
        "error_location": errorinfo.location(exc),
        "stack_hash": errorinfo.stack_hash(exc),
        "error_message": errorinfo.scrub(exc) if message else None,
    }


def _base(event_type: str) -> dict[str, Any]:
    bound = logctx.current()
    return {
        "client_event_id": uuid.uuid4(),
        "app": "api",
        "service": _service(),
        "module_code": _module(),
        "user_id": _uuid(bound["user"]),
        "entity_id": _uuid(bound["entity"]),
        "session_id": None,
        "request_id": logctx.request_uuid(),
        "event_type": event_type,
        "duration_ms": None,
        "error_code": None,
        "endpoint": None,
        "http_method": None,
        "http_status": None,
        "job_name": None,
        "app_version": _version(),
        "props": None,
    }


def api_row(request: HttpRequest, response: HttpResponse) -> dict[str, Any]:
    """The parameters of an api_error row (no SQL): what the tests and the INSERT read."""
    exc = getattr(request, _NOTED_EXC, None)
    started = getattr(request, _STARTED, None)
    row = _base("api_error")
    row.update(_error_columns(exc, message=response.status_code >= 500))
    row.update(
        session_id=_uuid(request.META.get(SESSION_META)),
        error_code=getattr(request, _NOTED_CODE, None) or _body_code(response),
        endpoint=endpoint_of(request),
        http_method=(request.method or "")[:8] or None,
        http_status=response.status_code,
        duration_ms=min(3_600_000, int((time.monotonic() - started) * 1000)) if started else None,
    )
    return row


def job_row(
    job_name: str,
    exc: BaseException,
    *,
    entity_id: object = None,
    user_id: object = None,
    attempt: int | None = None,
    error_code: str | None = None,
) -> dict[str, Any]:
    if not _JOB.fullmatch(job_name):
        raise ValueError(
            f"job_name {job_name!r} is not a lower_snake name of at most 48 characters"
        )
    row = _base("job_error")
    row.update(_error_columns(exc, message=True))
    code = error_code or getattr(exc, "code", None)
    row.update(
        job_name=job_name,
        entity_id=_uuid(entity_id) if entity_id is not None else row["entity_id"],
        user_id=_uuid(user_id) if user_id is not None else row["user_id"],
        error_code=code if isinstance(code, str) and _IDENT.fullmatch(code) else None,
        props={"attempt": attempt} if isinstance(attempt, int) and attempt >= 0 else None,
    )
    return row


# ---- writing (never fails its caller) ------------------------------------------------------------

_last_failure_log = 0.0
_failure_lock = threading.Lock()


def _log_failure(what: str) -> None:
    global _last_failure_log
    with _failure_lock:
        now = time.monotonic()
        if _last_failure_log and now - _last_failure_log < 60:
            return
        _last_failure_log = now
    logger.exception("ui_event %s row not written (logged at most once a minute)", what)


def write(row: dict[str, Any]) -> None:
    """Insert one row on the default connection, in a savepoint (inside a caller's or a test's
    transaction, a failed row rolls back alone)."""
    params = dict(row)
    if params.get("props") is not None:
        params["props"] = json.dumps(params["props"])
    for i, domain in enumerate(STAFF_DOMAINS):
        params[f"staff_{i}"] = f"%@{domain}"
    with transaction.atomic():  # pyright: ignore[reportGeneralTypeIssues] - Django has no stubs
        with connection.cursor() as cursor:
            cursor.execute(_insert_sql(_schema()), params)


def _admit(row: dict[str, Any]) -> bool:
    # One storm is one failure in one place: the same exception in two jobs, or one exception with
    # two codes, are two storms.
    what = ":".join(str(row[k] or "") for k in ("job_name", "endpoint", "stack_hash", "error_code"))
    admitted, repeated = storm.admit(f"{row['service']}:{row['event_type']}:{what}")
    if admitted and repeated:
        row["props"] = {**(row["props"] or {}), "repeat_count": repeated}
    return admitted


def record_job_error(
    job_name: str,
    exc: BaseException,
    *,
    entity_id: object = None,
    user_id: object = None,
    attempt: int | None = None,
    error_code: str | None = None,
) -> None:
    """One job_error row for ``exc`` (call it in the job's ``except``, then re-raise or carry on
    as the job did before). Never raises."""
    try:
        row = job_row(
            job_name,
            exc,
            entity_id=entity_id,
            user_id=user_id,
            attempt=attempt,
            error_code=error_code,
        )
        if _admit(row):
            write(row)
    except Exception:
        _log_failure("job_error")


@contextmanager
def job(
    job_name: str, *, entity_id: object = None, user_id: object = None, attempt: int | None = None
) -> Generator[None]:
    """``with job("xero_publish_report", entity_id=...):`` - a failure inside is recorded as a
    job_error and re-raised unchanged."""
    try:
        yield
    except Exception as exc:
        record_job_error(job_name, exc, entity_id=entity_id, user_id=user_id, attempt=attempt)
        raise


class ApiErrorEventMiddleware:
    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]):
        self.get_response = get_response
        check_settings()

    def __call__(self, request: HttpRequest) -> HttpResponse:
        setattr(request, _STARTED, time.monotonic())
        response = self.get_response(request)
        if records(response.status_code) and not getattr(request, _SKIP, False):
            try:
                row = api_row(request, response)
                if _admit(row):
                    write(row)
            except Exception:
                _log_failure("api_error")
        return response

    def process_exception(self, request: HttpRequest, exception: Exception) -> None:
        note_error(request, exception)
        return None
