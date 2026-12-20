"""Structured logging with credential redaction.

Two sinks:

* a Rich handler for humans on the console;
* an optional JSON-lines file (default ``<output>/zbatch.log``) for machines.

A :class:`RedactionFilter` is attached to *every* handler and scrubs known
secret values plus common secret-shaped patterns from every message, so a
credential can never reach a log file or the console even by accident.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from rich.logging import RichHandler

REDACTED = "<redacted>"

# Generic patterns as a second line of defence (exact secret values are
# replaced first, see RedactionFilter.register_secrets).
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\b((?:api[_-]?key|access[_-]?token|auth[_-]?token|authtoken|secret|password)\s*[=:]\s*)\S+"),
    re.compile(r"(?i)\b(token=)[A-Za-z0-9._~+/=-]{8,}"),  # query-string tokens
)


class RedactionFilter(logging.Filter):
    """Scrubs registered secret values and secret-shaped patterns from records.

    Covers the log message *and* exception tracebacks: the exception chain
    (``exc_info`` and any cached ``exc_text``) is rewritten so every exception
    message — including ``__cause__``/``__context__`` links — is scrubbed.
    Traceback frames are kept (source lines never contain runtime secrets),
    so both the stdlib formatter and RichHandler render redacted text.
    """

    _MAX_CHAIN_DEPTH = 10

    def __init__(self) -> None:
        super().__init__()
        self._secrets: list[str] = []

    def register_secrets(self, values: Iterable[str]) -> None:
        for value in values:
            if value and len(value) >= 6:
                self._secrets.append(value)

    def filter(self, record: logging.LogRecord) -> bool:
        # Format first (so %-style args are included), then scrub the final
        # message and drop args so handlers cannot re-format unredacted text.
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed log call
            message = str(record.msg)
        record.msg = self._scrub(message)
        record.args = None
        self._scrub_record_exception(record)
        return True

    def _scrub(self, text: str) -> str:
        for secret in self._secrets:
            if secret in text:
                text = text.replace(secret, REDACTED)
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
        return text

    def _scrub_record_exception(self, record: logging.LogRecord) -> None:
        if record.exc_text:
            record.exc_text = self._scrub(record.exc_text)
        if not record.exc_info:
            return
        exc_type, exc_value, exc_tb = record.exc_info
        try:
            new_value = self._scrub_exception(exc_value, 0)
        except Exception:  # pragma: no cover - defensive
            new_value = None
        if new_value is not None:
            record.exc_info = (exc_type, new_value, exc_tb)

    def _scrub_exception(self, exc: BaseException | None, depth: int):
        if exc is None or depth > self._MAX_CHAIN_DEPTH:
            return None
        try:
            message = self._scrub(str(exc))
        except Exception:  # pragma: no cover - hostile __str__
            message = "<unprintable exception>"
        try:
            new_exc = type(exc)(message)
        except Exception:
            new_exc = RuntimeError(message)
        new_exc.__cause__ = self._scrub_exception(
            exc.__cause__, depth + 1  # type: ignore[arg-type]
        )
        new_exc.__context__ = self._scrub_exception(
            exc.__context__, depth + 1  # type: ignore[arg-type]
        )
        new_exc.__traceback__ = exc.__traceback__
        new_exc.__suppress_context__ = exc.__suppress_context__
        return new_exc


class JsonLineFormatter(logging.Formatter):
    """One JSON object per line, UTC ISO timestamps."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(
    *,
    log_file: Path | None = None,
    secrets: Iterable[str] = (),
    console_level: int = logging.INFO,
) -> RedactionFilter:
    """Configure logging for zbatch *and* third-party libraries.

    Returns the redaction filter so callers can register more secrets later
    (e.g. once credentials are loaded).
    """
    root = logging.getLogger("zbatch")
    root.setLevel(logging.DEBUG)
    root.handlers.clear()
    root.propagate = False

    redaction = RedactionFilter()
    redaction.register_secrets(secrets)

    console = RichHandler(
        rich_tracebacks=True,
        show_path=False,
        log_time_format="[%H:%M:%S]",
    )
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter("%(message)s"))
    console.addFilter(redaction)
    root.addHandler(console)

    file_handler: logging.FileHandler | None = None
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(JsonLineFormatter())
        file_handler.addFilter(redaction)
        root.addHandler(file_handler)

    # Third-party loggers (httpx, httpcore, uvicorn, ...) propagate to the
    # *true* root logger, which does NOT pass through the "zbatch" handlers.
    # Attach the same redaction filter (and sinks) there so their messages —
    # which may embed request URLs — are redacted and captured too.  This
    # holds for uvicorn only because LocalImageServer builds its uvicorn
    # Config with log_config=None (uvicorn would otherwise install its own
    # handlers and set propagate=False, bypassing this filter).
    true_root = logging.getLogger()
    true_root.setLevel(logging.WARNING)
    true_root.handlers.clear()
    true_root.addFilter(redaction)
    true_root.addHandler(console)
    if file_handler is not None:
        true_root.addHandler(file_handler)

    return redaction
