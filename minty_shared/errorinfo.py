"""What an error row may say about an exception (the user, 2026-12-22): where in OUR code it broke,
a fingerprint to group identical errors, and a scrubbed message - nothing a customer typed.

* :func:`scrub` - the message's first line with numbers, emails, UUIDs, URLs, tokens and quoted
  values replaced by placeholders, at most 300 characters; ``None`` when nothing is left.
* :func:`location` - the innermost frame in our own code, ``module:function:line`` (160 max).
* :func:`stack_hash` - 16 hex digits over our frames' ``module:function`` (no line numbers, so a
  deploy that only moves lines keeps the group).
* :class:`Storm` - at most 20 rows a minute per key; the rest are counted, and the key's next row
  carries the count (``repeat_count``).

"Our own code" is any frame outside the standard library and site-packages, plus minty_shared and
minty_db wherever they are installed. Standard library only.
"""

from __future__ import annotations

import hashlib
import re
import sysconfig
import threading
import time
from types import TracebackType

MAX_MESSAGE = 300
MAX_LOCATION = 160
OUR_PACKAGES = frozenset({"minty_shared", "minty_db"})

_PATHS = tuple(
    p.replace("\\", "/").lower()
    for p in {
        sysconfig.get_paths().get(k, "") for k in ("stdlib", "platstdlib", "purelib", "platlib")
    }
    if p
)

_SCRUB = [
    (re.compile(r"https?://\S+|www\.\S+", re.I), "<url>"),
    (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "<email>"),
    (
        re.compile(r"\b[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}\b", re.I),
        "<uuid>",
    ),
    (re.compile(r"'[^']*'|\"[^\"]*\"|`[^`]*`|“[^”]*”|‘[^’]*’"), "<value>"),
    (re.compile(r"\b(?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{20,}\b"), "<token>"),
    (re.compile(r"\d+(?:[.,:/-]\d+)*"), "<n>"),
]


def scrub(message: object) -> str | None:
    """The message safe to store, or None. First line only; then URLs, emails, UUIDs, quoted
    values, long tokens and every number become placeholders; whitespace is collapsed and the
    result cut to 300 characters."""
    if message is None:
        return None
    text = str(message).strip().splitlines()[0] if str(message).strip() else ""
    for pattern, placeholder in _SCRUB:
        text = pattern.sub(placeholder, text)
    text = " ".join(text.split())[:MAX_MESSAGE]
    return text or None


def _ours(filename: str, module: str) -> bool:
    if module.split(".", 1)[0] in OUR_PACKAGES:
        return True
    path = filename.replace("\\", "/").lower()
    if path.startswith("<"):  # <frozen ...>, <string>
        return False
    return not any(path.startswith(p) for p in _PATHS) and "site-packages" not in path


def _frames(tb: TracebackType | None) -> list[tuple[str, str, int, bool]]:
    """(module, function, line, ours) from the outermost frame to the innermost."""
    out = []
    while tb is not None:
        frame = tb.tb_frame
        module = str(frame.f_globals.get("__name__", "?"))
        out.append(
            (module, frame.f_code.co_name, tb.tb_lineno, _ours(frame.f_code.co_filename, module))
        )
        tb = tb.tb_next
    return out


def _chain(exc: BaseException) -> list[tuple[str, str, int, bool]]:
    frames = _frames(exc.__traceback__)
    cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    # A wrapper raised in our code over a library's error: the library's frames say little, ours
    # in the cause may say more - keep ours from both.
    if cause is not None and cause is not exc:
        frames = [f for f in _frames(cause.__traceback__) if f[3]] + frames
    return frames


def location(exc: BaseException) -> str | None:
    """``module:function:line`` of the innermost frame in our own code (else the innermost)."""
    frames = _chain(exc)
    if not frames:
        return None
    ours = [f for f in frames if f[3]]
    module, function, line, _ = (ours or frames)[-1]
    return f"{module}:{function}:{line}"[:MAX_LOCATION]


def stack_hash(exc: BaseException) -> str:
    """16 hex digits over the class and our frames' ``module:function`` (all frames when none
    are ours)."""
    frames = _chain(exc)
    ours = [f for f in frames if f[3]] or frames
    key = type(exc).__qualname__ + "|" + "|".join(f"{m}:{fn}" for m, fn, _, _ in ours)
    return hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:16]


def error_class(exc: BaseException) -> str:
    return type(exc).__name__[:80]


class Storm:
    """At most ``limit`` rows a minute per key (a service's ``stack_hash``). :meth:`admit` says
    whether to write this one and, on the first row of a new minute after a suppressed stretch,
    how many were left out (``repeat_count``)."""

    def __init__(self, limit: int = 20, clock=time.monotonic) -> None:
        self.limit = limit
        self._clock = clock
        self._lock = threading.Lock()
        self._seen: dict[str, list[int]] = {}  # key -> [minute, written, suppressed]

    def admit(self, key: str) -> tuple[bool, int | None]:
        minute = int(self._clock() // 60)
        with self._lock:
            entry = self._seen.get(key)
            carried = None
            if entry is None or entry[0] != minute:
                carried = entry[2] if entry and entry[2] else None
                entry = [minute, 0, 0]
                self._seen[key] = entry
                if len(self._seen) > 10_000:
                    self._seen = {key: entry}
            if entry[1] >= self.limit:
                entry[2] += 1
                return False, None
            entry[1] += 1
            return True, carried

    def reset(self) -> None:
        with self._lock:
            self._seen.clear()
