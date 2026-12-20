"""Redaction filter regressions (verification finding ZB-01, ZB-05).

The guarantee under test: a credential can never reach a log file or the
console — not in the message, not in an exception traceback, not in an
exception chain, and not via third-party library logs.
"""

from __future__ import annotations

import json
import logging

import pytest

from zbatch.logsetup import setup_logging

SECRET = "super-secret-value-1234567890"


@pytest.fixture
def log_file(tmp_path):
    path = tmp_path / "test.log"
    setup_logging(log_file=path, secrets=[SECRET])
    yield path
    # restore a clean-ish state for other tests
    for logger_name in ("zbatch", ""):
        lg = logging.getLogger(logger_name)
        lg.handlers.clear()


def _last_record(path) -> dict:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return json.loads(lines[-1])


def test_message_secret_is_scrubbed(log_file):
    logging.getLogger("zbatch.test").info("using %s for requests", SECRET)
    text = log_file.read_text()
    assert SECRET not in text
    assert "<redacted>" in text


def test_traceback_secret_is_scrubbed(log_file):
    """ZB-01 regression: exception tracebacks must be scrubbed too."""
    logger = logging.getLogger("zbatch.test.tb")
    try:
        raise RuntimeError(f"failed with {SECRET}")
    except RuntimeError:
        logger.exception("job failed")
    text = log_file.read_text()
    assert SECRET not in text
    record = _last_record(log_file)
    assert "exception" in record  # traceback was rendered...
    assert SECRET not in record["exception"]  # ...but scrubbed
    assert "<redacted>" in record["exception"]


def test_exception_chain_secret_is_scrubbed(log_file):
    """__cause__ messages are scrubbed as well."""
    logger = logging.getLogger("zbatch.test.chain")
    try:
        try:
            raise ValueError(f"inner cause has {SECRET}")
        except ValueError as inner:
            raise RuntimeError("outer failure") from inner
    except RuntimeError:
        logger.exception("chain failure")
    text = log_file.read_text()
    assert SECRET not in text


def test_third_party_logger_is_scrubbed(log_file):
    """ZB-05 regression: httpx & co propagate to the true root, which must
    also redact."""
    logging.getLogger("httpx").warning("request failed with %s", SECRET)
    text = log_file.read_text()
    assert SECRET not in text
    assert "<redacted>" in text


def test_generic_patterns_scrub_without_registered_secrets(tmp_path):
    """Even with no secrets registered, secret-shaped patterns are scrubbed."""
    path = tmp_path / "generic.log"
    setup_logging(log_file=path, secrets=[])
    logging.getLogger("zbatch.test.generic").info(
        "auth failed: Bearer abcdefghijklmnop and token=abcdefghij123456"
    )
    text = path.read_text()
    assert "abcdefghijklmnop" not in text
    assert "abcdefghij123456" not in text
    # pin the rendering (the '=' is preserved), mirroring sanitize_error
    assert "token=<redacted>" in text
