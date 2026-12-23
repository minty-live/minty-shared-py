"""The AI readers' allowance and settings (owner, 2026-11-18): each company reads against its own
GRANTS, Petty Cash and Payment Request together, all held in the database so they change with an
UPDATE (or a command), never a release.

``ai_policy`` (one row) holds the models every read tries - ``primary_model``, then
``backup_model`` - the readers' settings (owner, 2026-11-20; once each service's environment):
``receipt_reader_on`` and ``invoice_reader_on`` (Petty Cash's and Payment Request's switches),
``timeout_s``, ``max_output_tokens``, ``thinking_level`` and ``max_file_mb`` (no region: every read
is on Vertex's global endpoint, owner 2026-11-23), which ``Policy.reader`` turns into the ``minty_shared.ai.ReaderConfig`` a read uses - each model's price
(``model_prices``, the user 2026-11-24: ``{"<model>": {"input": n, "output": n, "cached_input": n}}``,
USD per 1M tokens; every model the policy names must have one, else reading is OFF) - and the
allowance settings. The allowance is in Hong Kong dollars and comes with the subscription, never
billed (the user, 2026-12-02; AI is no longer its own product - no separate AI trial):

* ``cycle_hkd`` - one grant (``source='cycle'``, ``hkd_total``) for each stretch of the company's
  subscription: its START (one per company, ever - the user, 2026-12-03: given when its trials are
  created, i.e. its FIRST module's 30-day trial, and ending with that trial or its first charge,
  whichever comes first; nothing while it is still being set up; a later module's trial or a
  lapsed company gets nothing more), then each BILLING PERIOD while it pays (the period from the payer's anchor,
  ``minty_shared.periods``, billing's own arithmetic), expiring at the period's end, no rollover.
  A period's grant is prorated like billing (elapsed seconds, whole cents, half away from zero)
  from the company's first charge when that falls inside the period. A period grant only while
  some module is paid for and its access stands (subscription-api's ``access_end``:
  ``app_access_until``, else ``paid_through``, plus the past-due window when past due). Each is
  written at the first read inside its stretch. NULL = none. Live: HKD 20.
* ``hkd_per_usd`` - a read's cost (``ai_read.estimated_cost``, USD from ``model_prices``) to the
  HKD it is charged: ``finish`` keeps it as ``ai_read.cost_hkd``, so a later rate never alters past
  use. Live: 7.8455 (Google's rate for the HKD billing account).
* ``user_reads_per_minute`` - one PERSON's speed limit (the user, 2026-12-02): at most this many
  counted reads (answered, or in flight) in any rolling minute, receipts and invoices together,
  every company; ``reserve`` refuses the next with ``rate_limited`` until the oldest leaves the
  minute. NULL = no cap. Live: 10.

Each limit is a column of its own (the user, 2026-12-03: the ``limit_rules`` list of extra caps over
every company was dropped in minty-db v0.24, with ``default_grant`` and ``cycle_tokens``).

``ai_grant`` is one allowance given to one company (``hkd_total``, or ``tokens_total`` and/or
``reads_total``; an optional ``expires_at``): a module trial's or a period's grant (``cycle``), HKD
credits Minty support gives (``credit``), a top-up in tokens or reads given by hand (``manual``),
and - still charged, never given again - the AI trial of 2026-11-27 (``trial``) and the one-time
``default`` grant before it. ``ai_read`` has one row per read a person asks for, CHARGED TO
ONE GRANT - the live one with room that expires soonest (no expiry last, then the oldest), so
credits and top-ups carry over. The trial's and periods' grants are given at the read, under the
lock, never by a scheduler; until then ``status`` counts them as due, so a page is right before
the first read. ``reserve`` writes the read ``pending`` before
the model is called, under a per-company lock (two clicks with room for one: one passes), and
``finish`` marks it ``ok`` (a model answered with a valid reply) or ``failed``. What counts against
a grant (and the speed limit):

* a READ is an ``ok`` row, or a ``pending`` one younger than ``PENDING_COUNTS_FOR`` (a read in
  flight; a worker that died mid-read stops holding one after that). A failed read never counts;
* TOKENS are input + output + thinking tokens; HKD is the read's ``cost_hkd``. A GRANT is charged
  only the HKD and tokens of reads a model answered - a failed read uses none of the company's
  allowance (owner's rule). A grant is used up once its HKD (or tokens, or reads) reach its total;
  the read that crosses it is allowed to finish.

The page shows ``percent_left`` - how much of the company's live grants is left - and, used up, a
disabled button with the reason.

FAIL CLOSED: no policy row, or one that does not parse, logs an error and turns reading off; it
never falls back to a guessed limit. The models come through ``django.apps`` by name
(``minty_db.AiPolicy``, ``.AiGrant``, ``.AiRead``, and the subscription's
``.EntityModuleSubscription``, ``.UserStripeCustomer``, ``.EntityBillingGroup``,
``.SubscriptionTransfer``, ``.BillingPolicy`` - read only, the same rows subscription-api decides
access from), so this module needs ``minty_db`` installed in the service but does not import it.
Extra ``django``.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from django.apps import apps
from django.core.serializers.json import DjangoJSONEncoder
from django.db import connection, transaction
from django.db.models import Count, F, Min, Q, Sum
from django.utils import timezone

from minty_shared import ai
from minty_shared.periods import period_containing, prorate

logger = logging.getLogger("minty-shared.ai")

#: ``ai_grant.source``: a module trial's or billing period's grant, HKD credits and a top-up in
#: tokens or reads given by hand; the AI trial (2026-11-27) and the one-time grant before it are
#: still charged, never given.
SOURCE_CYCLE = "cycle"
SOURCE_CREDIT = "credit"
SOURCE_MANUAL = "manual"
SOURCE_TRIAL = "trial"
SOURCE_DEFAULT = "default"

#: HKD to the cent on a grant, to six places on a read (``ai_read.cost_hkd``).
CENT = Decimal("0.01")
READ_COST_PLACES = Decimal("0.000001")
#: Most HKD one grant may hold (``ai_grant.hkd_total`` is NUMERIC(10,2)).
MAX_HKD = Decimal("99999999.99")

#: Who the automatic grants are given by (``ai_grant.granted_by``).
GRANTED_BY_POLICY = "ai_policy"

MODULE_PETTY_CASH = "petty_cash"
MODULE_PAYMENT_REQUEST = "payment_request"
MODULES = (MODULE_PETTY_CASH, MODULE_PAYMENT_REQUEST)

#: The two readers, by their ``ai_policy`` switch: Petty Cash's receipts, Payment Request's invoices.
READER_RECEIPT = "receipt"
READER_INVOICE = "invoice"
READERS = (READER_RECEIPT, READER_INVOICE)

#: A reserved read still counts while it may be in flight: two model calls of at most ~25 s each.
PENDING_COUNTS_FOR = timedelta(minutes=5)

#: The per-person speed limit's window (the user, 2026-12-02: ``ai_policy.user_reads_per_minute``).
USER_WINDOW = timedelta(minutes=1)

_GRANT_KEYS = frozenset({"tokens", "reads", "hkd", "days"})
_PRICE_KEYS = frozenset({"input", "output", "cached_input"})


class PolicyError(ValueError):
    """``ai_policy`` (or a grant being given) holds something the readers cannot use."""


@dataclass(frozen=True)
class GrantSpec:
    """A grant's size before it is given: HKD (credits) or tokens and/or reads (a top-up), and
    days until it expires."""

    tokens: int | None = None
    reads: int | None = None
    days: int | None = None
    hkd: Decimal | None = None


@dataclass(frozen=True)
class ReaderSettings:
    """``ai_policy``'s reader columns. The defaults are the columns' own."""

    receipt_reader_on: bool = False
    invoice_reader_on: bool = False
    timeout_s: int = 25
    max_output_tokens: int = 4096
    thinking_level: str = "low"
    max_file_mb: int = 10


#: The reader columns, in order - what ``load_policy`` reads and ``parse_settings`` accepts.
SETTING_FIELDS = tuple(ReaderSettings.__dataclass_fields__)

#: Each number's allowed range - the columns' CHECKs, so a bad value is named before the database
#: refuses it.
SETTING_RANGES = {"timeout_s": (5, 120), "max_output_tokens": (256, 65536), "max_file_mb": (1, 20)}


@dataclass(frozen=True)
class Policy:
    primary_model: str
    backup_model: str | None
    settings: ReaderSettings = ReaderSettings()
    prices: tuple[tuple[str, ai.ModelPrice], ...] = ()
    cycle_hkd: Decimal | None = None
    hkd_per_usd: Decimal = Decimal("7.8455")  # the column's default
    user_reads_per_minute: int | None = None  # None = no cap (the column's default is 10)

    @property
    def models(self) -> list[str]:
        """The models a read tries, in order."""
        return [self.primary_model] + ([self.backup_model] if self.backup_model else [])

    def reader(self, name: str) -> ai.ReaderConfig:
        """``name``'s (``READER_RECEIPT`` / ``READER_INVOICE``) settings for ``minty_shared.ai``."""
        if name not in READERS:
            raise ValueError(f"unknown reader {name!r}")
        s = self.settings
        return ai.ReaderConfig(
            label=f"{name}_ai",
            enabled=s.receipt_reader_on if name == READER_RECEIPT else s.invoice_reader_on,
            timeout_seconds=s.timeout_s,
            max_output_tokens=s.max_output_tokens,
            thinking_level=s.thinking_level,
            max_file_mb=s.max_file_mb,
            prices=dict(self.prices),
        )


@dataclass(frozen=True)
class GrantUsage:
    """One grant and what has been charged to it. ``id`` None = a grant due but not given yet (the
    trial or this period's, given at the next read)."""

    id: Any
    tokens_total: int | None
    reads_total: int | None
    expires_at: datetime | None = None
    tokens_used: int = 0
    reads_used: int = 0
    source: str = SOURCE_MANUAL
    created_at: datetime | None = None
    hkd_total: Decimal | None = None
    hkd_used: Decimal = Decimal(0)

    def live(self, now: datetime) -> bool:
        return self.expires_at is None or self.expires_at > now

    def has_room(self, now: datetime) -> bool:
        return (
            self.live(now)
            and (self.tokens_total is None or self.tokens_used < self.tokens_total)
            and (self.reads_total is None or self.reads_used < self.reads_total)
            and (self.hkd_total is None or self.hkd_used < self.hkd_total)
        )

    @property
    def hkd_left(self) -> Decimal | None:
        return None if self.hkd_total is None else max(Decimal(0), self.hkd_total - self.hkd_used)


@dataclass(frozen=True)
class Allowance:
    """Where a company stands. ``percent_left`` is how much of its open grants (live, with room) is
    left (by HKD when they have HKD caps, else tokens, else reads); ``hkd_left`` the HKD its open
    HKD grants still hold (None when none is in HKD); ``reads_limit``/``reads_left`` come
    from the open grants' read caps, None when none counts reads. ``blocked`` = no live grant has
    room; ``resumes_at`` is when reading comes back by itself - the next billing period's grant,
    or an activated module trial handing over to the period grants - (None = not blocked, or
    blocked until someone gives a grant)."""

    reads_used: int | None
    reads_limit: int | None
    reads_left: int | None
    blocked: bool
    resumes_at: datetime | None
    percent_left: int | None = None
    hkd_left: Decimal | None = None
    #: The person's own speed limit stopped this read (``reserve`` only; never the page's status).
    rate_limited: bool = False
    #: Why it can't read (the page's word, the user 2026-12-03): ``"used_up"`` - it had an
    #: allowance and used it; ``"no_subscription"`` - nothing comes with its subscription now (its
    #: first trial ended unpaid, or it has none); None when it can read.
    why: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "hkd_left": None if self.hkd_left is None else str(self.hkd_left),
            "rate_limited": self.rate_limited,
            "why": self.why,
            "reads_used": self.reads_used,
            "reads_limit": self.reads_limit,
            "reads_left": self.reads_left,
            "percent_left": self.percent_left,
            "blocked": self.blocked,
            "resumes_at": self.resumes_at.isoformat() if self.resumes_at else None,
        }


# --------------------------------------------------------------------------- the subscription

#: ``entity_module_subscription.phase`` values the allowance reads (subscription-api's).
PHASE_ACTIVE = "active"
PHASE_TRIAL = "trial"
PHASE_PAST_DUE = "past_due"
PHASE_SCHEDULED_CANCEL = "scheduled_cancel"


@dataclass(frozen=True)
class ModuleTerm:
    """One module's subscription row (``entity_module_subscription``), the parts that matter here."""

    phase: str
    created_at: datetime
    trial_end: datetime | None = None
    app_access_until: datetime | None = None
    first_billed_at: datetime | None = None
    activated: bool = False  # it has a payer: a trial turns into a paid module at its end

    def trialling(self, now: datetime) -> bool:
        """On its free trial now (subscription-api's ``trial`` phase, before ``trial_end``)."""
        return self.phase == PHASE_TRIAL and self.trial_end is not None and self.trial_end > now

    @property
    def paying(self) -> bool:
        """Billed - not a trial, not finished: subscription-api's ``is_paid_module``."""
        return self.phase in (PHASE_ACTIVE, PHASE_PAST_DUE) or (
            self.phase == PHASE_SCHEDULED_CANCEL and self.first_billed_at is not None
        )


@dataclass(frozen=True)
class Subscription:
    """What a company's subscription says about its periods: its module rows, the payer's anchor
    (every period is derived from it), and what the company is paid through (its billing
    account's ``paid_through``, or a handover's parked ``collect_at`` when later)."""

    modules: tuple[ModuleTerm, ...] = ()
    anchor_at: datetime | None = None
    paid_through: datetime | None = None
    past_due_days: int = 0

    @property
    def first_module(self) -> ModuleTerm | None:
        """The company's first module row - the one whose trial the start allowance runs to."""
        return min(self.modules, key=lambda m: m.created_at) if self.modules else None

    def start_ends_at(self) -> datetime | None:
        """When the company's start allowance ends: its first module's trial end or its first
        charge, whichever comes first (bought without a trial: the charge), else that row's start.
        None = no module yet."""
        first = self.first_module
        if first is None:
            return None
        ends = [t for t in (first.trial_end, first.first_billed_at) if t is not None]
        return min(ends) if ends else first.created_at

    def access_until(self, module: ModuleTerm) -> datetime | None:
        """When a paid module's access ends: subscription-api's ``access.access_end`` for the
        paying phases."""
        if module.app_access_until is not None:
            return module.app_access_until
        if self.paid_through is None:
            return None
        if module.phase == PHASE_PAST_DUE:
            return self.paid_through + timedelta(days=self.past_due_days)
        return self.paid_through

    def paid_access(self) -> tuple[datetime | None, bool]:
        """``(when the last paid module's access ends, whether one renews by itself)`` - renews =
        active with no end of its own, so its access moves on at each renewal."""
        paying = [m for m in self.modules if m.paying]
        ends = [end for end in (self.access_until(m) for m in paying) if end is not None]
        renews = any(m.phase == PHASE_ACTIVE and m.app_access_until is None for m in paying)
        return (max(ends) if ends else None), renews

    @property
    def first_billed_at(self) -> datetime | None:
        """The company's first charge, over the modules it pays for."""
        billed = [m.first_billed_at for m in self.modules if m.paying and m.first_billed_at]
        return min(billed) if billed else None


@dataclass(frozen=True)
class DueGrant:
    """A grant the company is due now but has not been given: its module trial's or this
    period's, in HKD."""

    source: str
    hkd: Decimal
    expires_at: datetime

    def usage(self) -> GrantUsage:
        return GrantUsage(
            id=None,
            tokens_total=None,
            reads_total=None,
            expires_at=self.expires_at,
            source=self.source,
            hkd_total=self.hkd,
        )


@dataclass(frozen=True)
class GrantPlan:
    """The grants due now, and when the next one comes by itself (None = none will)."""

    due: tuple[DueGrant, ...] = ()
    next_grant_at: datetime | None = None


def plan_grants(
    grants: list[GrantUsage], subscription: Subscription, policy: Policy, now: datetime
) -> GrantPlan:
    """What ``grants`` (the company's, as given) lack now under ``policy``, and when the next
    automatic grant comes. Pure. Nothing without ``cycle_hkd``.

    * PAYING (an anchor, and a paid module whose access is still running): this billing period's
      grant, expiring at its end. One per period - one created inside it (after the company's
      first charge) counts, ended early or not - prorated in whole cents from that first charge
      when it falls in the period.
    * Before paying, ONE START ALLOWANCE per company, ever (the user, 2026-12-03): full size, given
      while its FIRST module's 30-day trial runs (created with the trials at the end of
      onboarding) and ending with that trial or its first charge, whichever comes first. Nothing
      before a module exists; a later module's trial, or a company whose first trial ended unpaid,
      gets nothing more. Any 'cycle' grant made before the company's first charge is the start
      allowance. An activated first trial (a payer set) hands over to the period grants at its end.
    """
    size = policy.cycle_hkd
    if not size:
        return GrantPlan()

    def given(start: datetime, end: datetime) -> bool:
        return any(
            g.source == SOURCE_CYCLE and g.created_at is not None and start <= g.created_at < end
            for g in grants
        )

    billed = subscription.first_billed_at
    start_grants = [
        g
        for g in grants
        if g.source == SOURCE_CYCLE
        and (billed is None or (g.created_at is not None and g.created_at < billed))
    ]
    start_end = subscription.start_ends_at()

    until, renews = subscription.paid_access()
    if subscription.anchor_at is not None and until is not None and until > now:
        period = period_containing(subscription.anchor_at, now)
        start = period.start
        if subscription.first_billed_at is not None:
            start = max(start, subscription.first_billed_at)
        cents = prorate(int(size / CENT), period, start)
        due: tuple[DueGrant, ...] = ()
        # from the first charge: a trial's grant made earlier in this period is not this period's
        if cents > 0 and not given(start, period.end):
            due = (DueGrant(SOURCE_CYCLE, Decimal(cents) * CENT, period.end),)
        return GrantPlan(due, period.end if renews or until > period.end else None)

    first = subscription.first_module
    if first is None or start_end is None:
        return GrantPlan()
    hands_over = start_end if first.trialling(now) and first.activated else None
    if start_grants or start_end <= now:
        return GrantPlan((), hands_over)
    return GrantPlan((DueGrant(SOURCE_CYCLE, size, start_end),), hands_over)


# --------------------------------------------------------------------------- the policy


def _whole(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PolicyError(f"{name} must be a whole number of at least {minimum}, not {value!r}")
    return value


def _hkd(value: Any, name: str) -> Decimal:
    """A positive HKD amount to the cent, or ``PolicyError``. A float is read by its text, so 20.1
    is 20.10, never 20.0999..."""
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal | str):
        raise PolicyError(f"{name} must be an amount in HKD, not {value!r}")
    try:
        amount = Decimal(str(value).strip())
    except ArithmeticError:
        raise PolicyError(f"{name} must be an amount in HKD, not {value!r}") from None
    if not amount.is_finite() or amount <= 0 or amount > MAX_HKD:
        raise PolicyError(f"{name} must be more than 0 and at most {MAX_HKD}, not {value!r}")
    if amount != amount.quantize(CENT):
        raise PolicyError(f"{name} must be whole cents, not {value!r}")
    return amount.quantize(CENT)


def parse_grant(raw: Any, where: str = "grant") -> GrantSpec | None:
    """A grant's size (one being given), or ``PolicyError``: HKD (credits) alone, or tokens and/or
    reads (a top-up); ``days`` optional."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise PolicyError(f'{where} must be an object like {{"hkd": 20}} or {{"tokens": 10000}}')
    unknown = set(raw) - _GRANT_KEYS
    if unknown:
        raise PolicyError(f"{where} has unknown keys {sorted(unknown)}")
    hkd, tokens, reads = raw.get("hkd"), raw.get("tokens"), raw.get("reads")
    if hkd is None and tokens is None and reads is None:
        raise PolicyError(f"{where} gives nothing: give it hkd, or tokens, reads or both")
    if hkd is not None and (tokens is not None or reads is not None):
        raise PolicyError(f"{where} is either hkd (credits) or tokens and reads, not both")
    return GrantSpec(
        tokens=None if tokens is None else _whole(tokens, "tokens", 1),
        reads=None if reads is None else _whole(reads, "reads", 1),
        days=None if raw.get("days") is None else _whole(raw["days"], "days", 1),
        hkd=None if hkd is None else _hkd(hkd, "hkd"),
    )


def parse_settings(raw: dict[str, Any] | None) -> ReaderSettings:
    """``ai_policy``'s reader columns as ``ReaderSettings``, or ``PolicyError``. A key not given
    keeps the column's default."""
    raw = dict(raw or {})
    unknown = set(raw) - set(SETTING_FIELDS)
    if unknown:
        raise PolicyError(f"unknown reader settings {sorted(unknown)}")
    values: dict[str, Any] = {}
    for key in ("receipt_reader_on", "invoice_reader_on"):
        if key in raw:
            if not isinstance(raw[key], bool):
                raise PolicyError(f"{key} must be true or false, not {raw[key]!r}")
            values[key] = raw[key]
    for key, (low, high) in SETTING_RANGES.items():
        if key in raw:
            value = _whole(raw[key], key, low)
            if value > high:
                raise PolicyError(f"{key} must be at most {high}, not {value}")
            values[key] = value
    if "thinking_level" in raw:
        level = raw["thinking_level"]
        if level not in ai.THINKING_LEVELS:
            raise PolicyError(
                f"thinking_level must be one of {', '.join(ai.THINKING_LEVELS)}, not {level!r}"
            )
        values["thinking_level"] = level
    return ReaderSettings(**values)


def _price(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal) or value < 0:
        raise PolicyError(
            f"{where} must be a price of at least 0 (USD per 1M tokens), not {value!r}"
        )
    return float(value)


def parse_prices(raw: Any, models: list[str]) -> dict[str, ai.ModelPrice]:
    """``model_prices`` as each model's ``ai.ModelPrice``, or ``PolicyError`` - also when one of
    ``models`` (the policy's) has no price, so a read's cost is never left out silently."""
    if not isinstance(raw, dict):
        raise PolicyError(
            'model_prices must be an object like {"<model>": {"input": 0.3, "output": 2.5, '
            '"cached_input": 0.03}}'
        )
    prices = {}
    for model, entry in raw.items():
        where = f"model_prices[{model!r}]"
        if not isinstance(entry, dict) or set(entry) != _PRICE_KEYS:
            raise PolicyError(f"{where} must have exactly {sorted(_PRICE_KEYS)}")
        prices[model] = ai.ModelPrice(
            input=_price(entry["input"], f"{where}.input"),
            output=_price(entry["output"], f"{where}.output"),
            cached_input=_price(entry["cached_input"], f"{where}.cached_input"),
        )
    missing = [model for model in models if model not in prices]
    if missing:
        raise PolicyError(f"model_prices has no price for {', '.join(missing)}")
    return prices


def parse_rate(value: Any) -> Decimal:
    """``ai_policy.hkd_per_usd``, or ``PolicyError``."""
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal | str):
        raise PolicyError(f"hkd_per_usd must be a rate above 0, not {value!r}")
    try:
        rate = Decimal(str(value).strip())
    except ArithmeticError:
        raise PolicyError(f"hkd_per_usd must be a rate above 0, not {value!r}") from None
    if not rate.is_finite() or rate <= 0:
        raise PolicyError(f"hkd_per_usd must be a rate above 0, not {value!r}")
    return rate


def parse_policy(
    primary_model: Any,
    backup_model: Any,
    settings: dict[str, Any] | None = None,
    model_prices: Any = None,
    cycle_hkd: Any = None,
    *,
    hkd_per_usd: Any,
    user_reads_per_minute: Any = None,
) -> Policy:
    if not isinstance(primary_model, str) or not primary_model.strip():
        raise PolicyError("primary_model is empty")
    backup = (
        backup_model.strip() if isinstance(backup_model, str) and backup_model.strip() else None
    )
    models = [primary_model.strip()] + ([backup] if backup else [])
    return Policy(
        primary_model.strip(),
        backup,
        parse_settings(settings),
        tuple(parse_prices(model_prices, models).items()),
        None if cycle_hkd is None else _hkd(cycle_hkd, "cycle_hkd"),
        parse_rate(hkd_per_usd),
        None
        if user_reads_per_minute is None
        else _whole(user_reads_per_minute, "user_reads_per_minute", 1),
    )


def load_policy() -> Policy | None:
    """The policy row, read on every call (an UPDATE takes effect on the next read). None - and an
    error in the log - when there is no usable row: reading is then off."""
    row = (
        apps.get_model("minty_db", "AiPolicy")
        .objects.filter(id=1)
        .values(
            "primary_model",
            "backup_model",
            "model_prices",
            "cycle_hkd",
            "hkd_per_usd",
            "user_reads_per_minute",
            *SETTING_FIELDS,
        )
        .first()
    )
    if row is None:
        logger.error(
            "ai: ai_policy has no row - AI reading is OFF until it has one "
            "(seed_catalogue.sql, or minty-db's 2026-11-18_ai_policy_and_reads.sql)"
        )
        return None
    try:
        return parse_policy(
            row["primary_model"],
            row["backup_model"],
            {key: row[key] for key in SETTING_FIELDS},
            row["model_prices"],
            row["cycle_hkd"],
            hkd_per_usd=row["hkd_per_usd"],
            user_reads_per_minute=row["user_reads_per_minute"],
        )
    except PolicyError as exc:
        logger.error("ai: ai_policy is unusable (%s) - AI reading is OFF until it is fixed", exc)
        return None


# --------------------------------------------------------------------------- where a company stands


def _percent(remaining: int, total: int) -> int:
    """Rounded UP, so a grant with anything left never reads 0%."""
    if total <= 0 or remaining <= 0:
        return 0
    return min(100, math.ceil(100 * remaining / total))


def _percent_of(remaining: Decimal, total: Decimal) -> int:
    """``_percent`` for HKD."""
    if total <= 0 or remaining <= 0:
        return 0
    return min(100, math.ceil(100 * remaining / total))


def summarise(
    grants: list[GrantUsage],
    now: datetime,
    next_grant_at: datetime | None = None,
) -> Allowance:
    """The allowance from the company's grants (the ones due but not given yet included, with id
    None). ``next_grant_at`` is when the next automatic grant comes (``GrantPlan``): a company with
    no grant room reads again then. Pure."""
    tightest: tuple[int, int, int] | None = None  # (left, limit, used) of the open read caps
    # what is left is measured over the grants that still have room: a used-up grant is spent, so a
    # top-up after it reads 100%, not a share of everything ever given
    open_grants = [g for g in grants if g.has_room(now)]
    no_grant_room = not open_grants
    by_hkd = [g for g in open_grants if g.hkd_total is not None]
    by_tokens = [g for g in open_grants if g.tokens_total is not None]
    by_reads = [g for g in open_grants if g.reads_total is not None]
    percent = 0
    hkd_left = sum((g.hkd_left or Decimal(0) for g in by_hkd), Decimal(0)) if by_hkd else None
    if by_hkd:
        total_hkd = sum((g.hkd_total or Decimal(0) for g in by_hkd), Decimal(0))
        percent = _percent_of(hkd_left or Decimal(0), total_hkd)
    elif by_tokens:
        total = sum(g.tokens_total or 0 for g in by_tokens)
        remaining = sum(max(0, (g.tokens_total or 0) - g.tokens_used) for g in by_tokens)
        percent = _percent(remaining, total)
    elif by_reads:
        total = sum(g.reads_total or 0 for g in by_reads)
        remaining = sum(max(0, (g.reads_total or 0) - g.reads_used) for g in by_reads)
        percent = _percent(remaining, total)
    if no_grant_room:
        percent = 0
    if tightest is None and by_reads:
        limit = sum(g.reads_total or 0 for g in by_reads)
        used = sum(g.reads_used for g in by_reads)
        tightest = (max(0, limit - used), limit, used)

    # with no grant room, reading comes back by itself when the next automatic grant comes
    resumes_at = next_grant_at if no_grant_room else None
    return Allowance(
        reads_used=tightest[2] if tightest else None,
        reads_limit=tightest[1] if tightest else None,
        reads_left=tightest[0] if tightest else None,
        blocked=no_grant_room,
        resumes_at=resumes_at,
        percent_left=percent,
        hkd_left=hkd_left,
    )


def _counted(now: datetime) -> Q:
    counted: Q = Q(status="ok") | Q(status="pending", created_at__gt=now - PENDING_COUNTS_FOR)  # pyright: ignore[reportAssignmentType] - Django has no stubs
    return counted


def grants_of(entity_id: Any, now: datetime | None = None) -> list[GrantUsage]:
    """The company's grants, oldest first, with what has been charged to each (``charge_order``
    picks the one a read uses)."""
    return grants_of_many([entity_id], now).get(str(entity_id), [])


def grants_of_many(
    entity_ids: list[Any], now: datetime | None = None
) -> dict[str, list[GrantUsage]]:
    """Several companies' grants at once - two queries, whatever the count (a superuser's list).
    Keyed by the company id as text; a company with no grant is absent."""
    now = now or timezone.now()
    rows = list(
        apps.get_model("minty_db", "AiGrant")
        .objects.filter(entity_id__in=list(entity_ids))
        .order_by("created_at", "id")
        .values(
            "id",
            "entity_id",
            "tokens_total",
            "reads_total",
            "hkd_total",
            "expires_at",
            "source",
            "created_at",
        )
    )
    if not rows:
        return {}
    charged = {
        row["grant_id"]: row
        for row in apps.get_model("minty_db", "AiRead")
        .objects.filter(grant_id__in=[r["id"] for r in rows])
        .values("grant_id")
        .annotate(
            reads=Count("id", filter=_counted(now)),
            # only reads a model answered are charged to the company's grant
            tokens=Sum(
                F("tokens_in") + F("tokens_out") + F("tokens_thought"), filter=Q(status="ok")
            ),
            hkd=Sum("cost_hkd", filter=Q(status="ok")),
        )
    }
    out: dict[str, list[GrantUsage]] = {}
    for r in rows:
        used = charged.get(r["id"]) or {}
        out.setdefault(str(r["entity_id"]), []).append(
            GrantUsage(
                id=r["id"],
                tokens_total=r["tokens_total"],
                reads_total=r["reads_total"],
                expires_at=r["expires_at"],
                tokens_used=int(used.get("tokens") or 0),
                reads_used=int(used.get("reads") or 0),
                source=r["source"],
                created_at=r["created_at"],
                hkd_total=r["hkd_total"],
                # to six places, as a read is kept (SQLite sums NUMERIC to long decimals)
                hkd_used=Decimal(0)
                if used.get("hkd") is None
                else Decimal(used["hkd"]).quantize(READ_COST_PLACES),
            )
        )
    return out


def subscription_of(entity_id: Any) -> Subscription:
    """``entity_id``'s ``Subscription`` (an empty one when it has no module row)."""
    return subscriptions_of_many([entity_id]).get(str(entity_id), Subscription())


def subscriptions_of_many(entity_ids: list[Any]) -> dict[str, Subscription]:
    """Several companies' subscriptions at once - at most five queries, whatever the count. Keyed by the
    company id as text; a company with no module row is absent. Read the way subscription-api
    reads them: one payer per company (its rows' ``payer_user_id``), the anchor on the payer's
    ``user_stripe_customer``, ``paid_through`` on the company's billing account for that payer -
    or a handover's parked ``collect_at`` when later (``store.paid_through_for_entity``)."""
    ids = [str(e) for e in entity_ids]
    rows = list(
        apps.get_model("minty_db", "EntityModuleSubscription")
        .objects.filter(entity_id__in=ids)
        .values(
            "entity_id",
            "phase",
            "created_at",
            "trial_end",
            "app_access_until",
            "first_billed_at",
            "payer_user_id",
        )
    )
    if not rows:
        return {}
    modules: dict[str, list[ModuleTerm]] = {}
    payer: dict[str, Any] = {}
    for r in rows:
        key = str(r["entity_id"])
        modules.setdefault(key, []).append(
            ModuleTerm(
                phase=str(r["phase"]),
                created_at=r["created_at"],
                trial_end=r["trial_end"],
                app_access_until=r["app_access_until"],
                first_billed_at=r["first_billed_at"],
                activated=r["payer_user_id"] is not None,
            )
        )
        if r["payer_user_id"] is not None:
            payer[key] = r["payer_user_id"]
    payers = set(payer.values())
    anchors: dict[str, datetime | None] = {}
    paid: dict[str, datetime | None] = {}
    if payers:
        anchors = {
            str(user): anchor
            for user, anchor in apps.get_model("minty_db", "UserStripeCustomer")
            .objects.filter(user_id__in=payers)
            .values_list("user_id", "anchor_at")
        }
        for entity, user, through in (
            apps.get_model("minty_db", "EntityBillingGroup")
            .objects.filter(entity_id__in=list(payer), payer_user_id__in=payers)
            .values_list("entity_id", "payer_user_id", "billing_group__paid_through")
        ):
            if payer.get(str(entity)) == user:
                paid[str(entity)] = through
        for entity, user, collect in (
            apps.get_model("minty_db", "SubscriptionTransfer")
            .objects.filter(
                entity_id__in=list(payer), to_user_id__in=payers, collect_at__isnull=False
            )
            .values_list("entity_id", "to_user_id", "collect_at")
        ):
            key = str(entity)
            if payer.get(key) == user and (paid.get(key) is None or collect > paid[key]):
                paid[key] = collect
    window = 0
    if any(t.phase == PHASE_PAST_DUE for terms in modules.values() for t in terms):
        # only a past-due module's access needs the window (subscription-api's past_due_window_days)
        found = (
            apps.get_model("minty_db", "BillingPolicy")
            .objects.filter(id=1)
            .values_list("past_due_window_days", flat=True)
            .first()
        )
        if found is None:
            logger.error(
                "ai: billing_policy has no row - a past-due company gets no AI grace "
                "(seed_catalogue.sql)"
            )
        window = int(found or 0)
    return {
        key: Subscription(
            modules=tuple(terms),
            anchor_at=anchors.get(str(payer[key])) if key in payer else None,
            paid_through=paid.get(key),
            past_due_days=int(window),
        )
        for key, terms in modules.items()
    }


def charge_order(grant: GrantUsage) -> tuple[bool, datetime]:
    """The order a read picks among grants with room: the soonest to expire first, no expiry last
    (``min`` keeps the oldest among equals: ``grants_of`` lists oldest first)."""
    return grant.expires_at is None, grant.expires_at or datetime.max.replace(tzinfo=UTC)


def with_due(
    grants: list[GrantUsage], policy: Policy, subscription: Subscription, now: datetime
) -> tuple[list[GrantUsage], GrantPlan]:
    """``grants`` and the grants due now but not given yet (counted as if given: the next read
    gives them), with the plan they came from."""
    plan = plan_grants(grants, subscription, policy, now)
    return grants + [d.usage() for d in plan.due], plan


def why_not(allowance: Allowance, subscription: Subscription, now: datetime) -> str | None:
    """``Allowance.why``: None when it can read; ``no_subscription`` when nothing comes with its
    subscription now - not paying, not on its first module's trial (still being set up, or that
    trial ended unpaid) - and nothing is left; else ``used_up``."""
    if not allowance.blocked:
        return None
    until, _ = subscription.paid_access()
    start_end = subscription.start_ends_at()
    standing = (subscription.anchor_at is not None and until is not None and until > now) or (
        start_end is not None and start_end > now
    )
    return "used_up" if standing else "no_subscription"


def grant_allowance(
    grants: list[GrantUsage],
    policy: Policy,
    subscription: Subscription,
    now: datetime | None = None,
) -> Allowance:
    """Where a company stands on its grants alone (no extra caps) - the superuser list's figure,
    from ``grants_of_many`` and ``subscriptions_of_many``. A grant due but not given yet counts."""
    now = now or timezone.now()
    counted, plan = with_due(grants, policy, subscription, now)
    allowance = summarise(counted, now, plan.next_grant_at)
    return replace(allowance, why=why_not(allowance, subscription, now))


def status(entity_id: Any, policy: Policy) -> Allowance:
    """Where ``entity_id`` stands now under ``policy``: its grants (the ones due counted) and its
    subscription."""
    now = timezone.now()
    subscription = subscription_of(entity_id)
    counted, plan = with_due(grants_of(entity_id, now), policy, subscription, now)
    allowance = summarise(counted, now, plan.next_grant_at)
    return replace(allowance, why=why_not(allowance, subscription, now))


def reader_status(reader: str, entity_id: Any, user_id: Any = None) -> dict[str, Any]:
    """What a page needs to draw the read button: ``enabled`` (a usable policy AND ``reader``'s
    switch in it) and the allowance. A switched-off reader sends no numbers. With ``user_id`` (the
    signed-in person, from their verified token - never the client's word) also ``first_read_at``,
    which sizes the reading cat (the user, 2026-11-26)."""
    policy = load_policy()
    if policy is None or not policy.reader(reader).enabled:
        return {"enabled": False}
    answer = {"enabled": True, **status(entity_id, policy).as_dict()}
    if user_id is not None:
        answer["first_read_at"] = first_read_at(user_id)
    return answer


def first_read_at(user_id: Any) -> str | None:
    """When this person's first read was answered - any company, either reader - as ISO, or None
    (never read, or nobody signed in). The page shows the large reading cat for 24 hours from it,
    the small one after (the user, 2026-11-26: worked out from ``ai_read``, no column of its own).
    ``ai_read`` has no ``user_id`` index; a few hundred rows today, so the plain query is fine -
    an index is a schema change, asked for when the table grows."""
    if user_id is None:
        return None
    first = (
        apps.get_model("minty_db", "AiRead")
        .objects.filter(user_id=user_id, status="ok")
        .aggregate(first=Min("created_at"))["first"]
    )
    return first.isoformat() if first else None


# --------------------------------------------------------------------------- grants and reads


def give_grant(
    entity_id: Any,
    spec: GrantSpec,
    *,
    granted_by: str | None = None,
    note: str | None = None,
) -> Any:
    """Give ``entity_id`` an allowance by hand: HKD credits (``credit``) or a top-up in tokens or
    reads (``manual``), by ``spec`` (``parse_grant``'s). The new ``ai_grant`` id. It adds to
    whatever the company still has."""
    if spec.hkd is not None and (spec.tokens is not None or spec.reads is not None):
        raise PolicyError("a grant is either hkd (credits) or tokens and reads, not both")
    expires = timezone.now() + timedelta(days=spec.days) if spec.days else None
    row = apps.get_model("minty_db", "AiGrant").objects.create(
        entity_id=entity_id,
        tokens_total=spec.tokens,
        reads_total=spec.reads,
        hkd_total=spec.hkd,
        expires_at=expires,
        source=SOURCE_MANUAL if spec.hkd is None else SOURCE_CREDIT,
        granted_by=granted_by,
        note=note,
    )
    return row.id


def _lock(key: str) -> None:
    """A Postgres advisory lock on ``key``, held to the end of the transaction."""
    if connection.vendor == "postgresql":
        with connection.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", [key])


def user_rate(
    read_times: list[datetime], limit: int | None, now: datetime
) -> tuple[bool, datetime | None]:
    """``(stopped, when the next read may start)`` for one person whose counted reads started at
    ``read_times``: stopped once ``limit`` of them fall in the last ``USER_WINDOW``; the next may
    start when the oldest of those leaves it. ``limit`` None = no cap. Pure."""
    if limit is None:
        return False, None
    recent = sorted(t for t in read_times if t > now - USER_WINDOW)
    if len(recent) < limit:
        return False, None
    return True, recent[len(recent) - limit] + USER_WINDOW


def _user_reads(user_id: Any, now: datetime) -> list[datetime]:
    """When this person's counted reads (answered, or in flight) of the last minute started - any
    company, either reader (``idx_ai_read_user_created``)."""
    return list(
        apps.get_model("minty_db", "AiRead")
        .objects.filter(user_id=user_id, created_at__gt=now - USER_WINDOW)
        .filter(_counted(now))
        .values_list("created_at", flat=True)
    )


def reserve(
    entity_id: Any, user_id: Any, module: str, policy: Policy
) -> tuple[uuid.UUID | None, Allowance]:
    """Hold one read for ``entity_id`` before the model is called: ``(read id, allowance after
    it)``, or ``(None, allowance)`` when no grant has room - or, with
    ``allowance.rate_limited``, when ``user_id`` has started ``policy.user_reads_per_minute`` counted
    reads in the last minute (the user, 2026-12-02: receipts and invoices together, every company;
    ``resumes_at`` = when the next may start). The grant due now (the module trial's, or this
    period's) is given first. Serialised per person, then per company (Postgres advisory locks, held
    to the end of the transaction, always taken in that order), across both services."""
    if module not in MODULES:
        raise ValueError(f"unknown module {module!r}")
    read_model = apps.get_model("minty_db", "AiRead")
    grant_model = apps.get_model("minty_db", "AiGrant")
    with transaction.atomic():  # pyright: ignore[reportGeneralTypeIssues] - Django has no stubs
        capped = user_id is not None and policy.user_reads_per_minute is not None
        if capped:
            _lock(f"ai_user:{user_id}")
        _lock(f"ai_read:{entity_id}")
        now = timezone.now()
        if capped:
            stopped, resumes = user_rate(
                _user_reads(user_id, now), policy.user_reads_per_minute, now
            )
            if stopped:
                allowance = status(entity_id, policy)
                return None, replace(allowance, rate_limited=True, resumes_at=resumes)
        plan = plan_grants(grants_of(entity_id, now), subscription_of(entity_id), policy, now)
        for due in plan.due:
            grant_model.objects.create(
                entity_id=entity_id,
                hkd_total=due.hkd,
                expires_at=due.expires_at,
                source=due.source,
                granted_by=GRANTED_BY_POLICY,
            )
        before = status(entity_id, policy)
        if before.blocked:
            return None, before
        charge = min((g for g in grants_of(entity_id, now) if g.has_room(now)), key=charge_order)
        row = read_model.objects.create(
            entity_id=entity_id,
            grant_id=charge.id,
            user_id=user_id,
            module=module,
            status="pending",
        )
        return row.id, status(entity_id, policy)


def read_cost_hkd(cost_usd: Any, policy: Policy) -> Decimal | None:
    """A read's USD ``estimated_cost`` in HKD at the policy's rate, to six places (half away
    from zero); None when the cost is unknown."""
    if cost_usd is None:
        return None
    return (Decimal(str(cost_usd)) * policy.hkd_per_usd).quantize(READ_COST_PLACES, ROUND_HALF_UP)


def finish(read_id: uuid.UUID, extraction: Any, policy: Policy) -> None:
    """Record how a reserved read ended, from ``minty_shared.ai.Extraction``: ``ok`` when a model
    answered (it then counts), else ``failed`` (it never does); tokens of every attempt, and their
    cost in USD and in HKD at ``policy``'s rate (what a grant is charged)."""
    audit = extraction.audit
    cost = audit.get("estimated_cost")
    apps.get_model("minty_db", "AiRead").objects.filter(id=read_id).update(
        status="ok" if extraction.answered else "failed",
        reason=(extraction.reason or None) and str(extraction.reason)[:40],
        model_answered=audit.get("model_answered"),
        attempts=extraction.attempts_text()[:400] or None,
        tokens_in=int(audit.get("input_tokens") or 0),
        tokens_out=int(audit.get("output_tokens") or 0),
        tokens_thought=int(audit.get("thought_tokens") or 0),
        tokens_cached=int(audit.get("cached_tokens") or 0),
        estimated_cost=None if cost is None else Decimal(str(cost)),
        cost_hkd=read_cost_hkd(cost, policy),
        latency_ms=audit.get("latency_ms"),
        finished_at=timezone.now(),
    )


# --- what the AI answered, and what the person saved (ai_read_answer, the user 2026-12-23) -------

#: The record a module's reading becomes: Petty Cash's expense line, Payment Request's bill.
ANSWER_RECORD = {MODULE_PETTY_CASH: "report_expense_id", MODULE_PAYMENT_REQUEST: "bill_id"}


def record_answer(
    read_id: uuid.UUID, entity_id: Any, user_id: Any, module: str, answer: dict
) -> None:
    """Keep what the AI answered on ``read_id`` - the suggestions exactly as the browser gets them -
    so it can later be compared with what the person saved. Values read off the document, on
    purpose (the user, 2026-12-23); never put them in a log line."""
    if module not in MODULES:
        raise ValueError(f"unknown module {module!r}")
    if not isinstance(answer, dict):
        raise TypeError("answer must be the suggestions object")
    apps.get_model("minty_db", "AiReadAnswer").objects.create(
        ai_read_id=read_id,
        entity_id=entity_id,
        user_id=user_id,
        module=module,
        answer=as_json(answer),
    )


def stamp_submitted(*, entity_id: Any, module: str, record_id: Any, submitted: dict) -> bool:
    """The record was submitted (a Payment Request draft sent, perhaps by a colleague of the one who
    read it): stamp ``submitted`` on the reading already linked to it, unless one is there. The
    person was checked when the reading was linked (``link_answer``). True when stamped; a record
    with no reading is nothing to do."""
    if module not in MODULES:
        raise ValueError(f"unknown module {module!r}")
    column = ANSWER_RECORD[module]
    stamped = (
        apps.get_model("minty_db", "AiReadAnswer")
        .objects.filter(
            entity_id=entity_id, module=module, submitted_at__isnull=True, **{column: record_id}
        )
        .update(submitted=as_json(submitted), submitted_at=timezone.now())
    )
    return bool(stamped)


#: A record's six exchange columns (``fx.COLUMNS``) by the keys of a reading's ``exchange``.
EXCHANGE_KEYS = {
    "original_currency": "original_currency",
    "original_amount": "original_amount",
    "exchange_rate": "rate",
    "exchange_rate_date": "rate_date",
    "exchange_rate_basis": "date_basis",
    "exchange_rate_source": "source",
}


def submitted_exchange(columns: dict) -> dict | None:
    """A saved record's exchange columns under the keys a reading's ``exchange`` uses, so the two
    compare key for key; None when the record was not converted."""
    if not columns.get("original_currency"):
        return None
    return {key: columns.get(column) for column, key in EXCHANGE_KEYS.items()}


def as_json(values: dict) -> dict:
    """``values`` as the browser gets them: decimals and dates as text (Django's JSON encoder)."""
    return json.loads(json.dumps(values, cls=DjangoJSONEncoder))


@dataclass(frozen=True)
class AnswerRow:
    """The parts of an ai_read_answer row that decide whether a save may link it."""

    entity_id: Any
    user_id: Any
    module: str
    record_id: Any
    submitted: bool


def link_refusal(
    row: AnswerRow | None, *, entity_id: Any, user_id: Any, module: str, record_id: Any
) -> str | None:
    """Why a save may not link this reading (a short reason for the log), or None when it may: the
    reading must exist and be this company's, this person's and this module's, and not already
    belong to another record."""
    if row is None:
        return "no answer for this read"
    if str(row.entity_id) != str(entity_id):
        return "another company's read"
    if row.module != module:
        return "another module's read"
    if user_id is None or row.user_id is None or str(row.user_id) != str(user_id):
        return "another person's read"
    if row.record_id is not None and str(row.record_id) != str(record_id):
        return "read already belongs to another record"
    return None


def link_answer(
    read_id: uuid.UUID,
    *,
    entity_id: Any,
    user_id: Any,
    module: str,
    record_id: Any,
    submitted: dict | None = None,
) -> bool:
    """Link the reading ``read_id`` to the record it became (an expense line or a bill) and, given
    ``submitted`` (the values the person saved, same keys as the answer), stamp the first
    submission; a later one leaves it. Call it inside the save's transaction.

    One reading per record: when the record already has another reading that was never submitted
    (a Payment Request draft read again before submitting), that one is unlinked; one already
    submitted is kept and this one is not linked. A reading that may not be linked
    (``link_refusal``) is logged with its id only and the save goes on: True when linked."""
    if module not in MODULES:
        raise ValueError(f"unknown module {module!r}")
    column = ANSWER_RECORD[module]
    model = apps.get_model("minty_db", "AiReadAnswer")
    with transaction.atomic():  # pyright: ignore[reportGeneralTypeIssues] - Django has no stubs
        found = model.objects.select_for_update().filter(ai_read_id=read_id).first()
        row = (
            None
            if found is None
            else AnswerRow(
                entity_id=found.entity_id,
                user_id=found.user_id,
                module=found.module,
                record_id=getattr(found, column),
                submitted=found.submitted_at is not None,
            )
        )
        why = link_refusal(
            row, entity_id=entity_id, user_id=user_id, module=module, record_id=record_id
        )
        if why:
            logger.warning("ai: answer not linked (%s) read=%s", why, read_id)
            return False
        assert found is not None
        if getattr(found, column) is None:
            other = (
                model.objects.select_for_update()
                .filter(**{column: record_id})
                .exclude(id=found.id)
                .first()
            )
            if other is not None and other.submitted_at is not None:
                logger.info(
                    "ai: answer not linked (record already has a submitted read) read=%s", read_id
                )
                return False
            if other is not None:
                model.objects.filter(id=other.id).update(**{column: None})
        changes: dict[str, Any] = {column: record_id}
        if submitted is not None and found.submitted_at is None:
            changes.update(submitted=as_json(submitted), submitted_at=timezone.now())
        model.objects.filter(id=found.id).update(**changes)
        return True
