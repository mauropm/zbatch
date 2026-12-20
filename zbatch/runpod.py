"""Async client for RunPod's hosted Z-Image Turbo Model API.

Contract (https://docs.runpod.io/model-apis/models/z-image-turbo, read
2026-12-18; response envelope confirmed against the RunPod serverless invoke
contract):

* ``POST {base}/runsync`` with ``{"input": {...}}`` and
  ``Authorization: Bearer <RUNPOD_API_KEY>``.
* ``input`` fields — ``prompt`` (required), ``image`` (URL; switches the
  endpoint into image-to-image mode), ``size``, ``strength``, ``seed``,
  ``output_format``, ``enable_safety_checker``.  Only documented fields are
  ever sent.
* The response envelope carries ``id``, ``status`` (``IN_QUEUE`` /
  ``IN_PROGRESS`` / ``COMPLETED`` / ``FAILED`` / ``CANCELLED``), ``delayTime``,
  ``executionTime``, ``workerId`` and ``output``.
* ``/runsync`` waits for the job but may return before it finishes (cold
  starts); a non-terminal status with a job ``id`` means we must poll
  ``GET {base}/status/{id}`` until a terminal status.
* On ``COMPLETED``, ``output`` holds the generated image URL and the cost in
  USD.  The docs show ``output.result``; some RunPod image endpoints use
  ``output.image_url``.  Both are accepted (``result`` first); no other field
  is assumed.  Image URLs expire after 7 days, so results are downloaded
  immediately.

Reliability: transient failures (transport errors, 408/409/425/429, 5xx) are
retried with equal-jitter exponential backoff, honouring ``Retry-After``;
client errors (400/401/403/404/422) fail fast.  Credentials are never logged:
error messages pass through :func:`sanitize_error`.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from .config import (
    DEFAULT_FORMAT,
    DEFAULT_SEED,
    DEFAULT_SIZE,
    DEFAULT_STRENGTH,
    RUNPOD_BASE_URL,
)

logger = logging.getLogger("zbatch.runpod")

DEFAULT_REQUEST_TIMEOUT = 180.0  # seconds; /runsync may hold the connection
DEFAULT_JOB_TIMEOUT = 600.0  # seconds; total budget per generation job
DEFAULT_POLL_INTERVAL = 2.0
BACKOFF_BASE = 1.0
BACKOFF_CAP = 30.0
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
TERMINAL_OK = "COMPLETED"
TERMINAL_BAD = ("FAILED", "CANCELLED", "TIMEOUT")

_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")
_KEYVALUE_RE = re.compile(
    r"(?i)\b((?:api[_-]?key|access[_-]?token|auth[_-]?token|authtoken|secret|password)\s*[=:]\s*)\S+"
)
# Bare query-string tokens (e.g. the per-run image-server token in a source
# URL).  Kept in sync with logsetup._SECRET_PATTERNS so an error message that
# ever embeds a source URL cannot leak the token into the manifest.  The `\b`
# prevents matching inside access_token=/auth_token= (already covered above).
_TOKEN_RE = re.compile(r"(?i)\b(token=)[A-Za-z0-9._~+/=-]{8,}")


class RunPodError(RuntimeError):
    """Transient or permanent failure talking to RunPod."""


class RunPodJobError(RunPodError):
    """The generation job itself failed (status FAILED/CANCELLED/TIMEOUT)."""

    def __init__(
        self,
        message: str,
        *,
        job_id: str | None = None,
        status: str | None = None,
    ) -> None:
        super().__init__(message)
        self.job_id = job_id
        self.status = status


def sanitize_error(text: str) -> str:
    """Strip anything that could leak credentials from an error message."""
    text = _BEARER_RE.sub(lambda m: m.group(0).split()[0] + " <redacted>", text)
    text = _KEYVALUE_RE.sub(lambda m: m.group(1) + "<redacted>", text)
    text = _TOKEN_RE.sub(lambda m: m.group(1) + "<redacted>", text)
    return text


def backoff_delay(
    attempt: int,
    *,
    base: float = BACKOFF_BASE,
    cap: float = BACKOFF_CAP,
    rng: random.Random | None = None,
) -> float:
    """Equal-jitter exponential backoff: half fixed ceiling, half random."""
    rng = rng or random
    ceiling = min(cap, base * (2**attempt))
    return ceiling / 2 + rng.random() * (ceiling / 2)


def _unwrap_output(output: object) -> dict | None:
    """Normalise ``output`` (dict, or list-of-dicts on some endpoints)."""
    payload = output
    if isinstance(payload, list):
        payload = next(
            (item for item in payload if isinstance(item, dict)), None
        )
    return payload if isinstance(payload, dict) else None


def extract_image_url(output: object) -> str | None:
    """Pull the generated-image URL out of a COMPLETED job's ``output``.

    Only documented/observed keys are considered: ``result`` (docs), then
    ``image_url`` / ``url`` (seen on other RunPod image endpoints).  The value
    must be an http(s) URL.
    """
    payload = _unwrap_output(output)
    if payload is None:
        return None
    for key in ("result", "image_url", "url"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            parsed = urlparse(value)
            if parsed.scheme in ("http", "https") and parsed.netloc:
                logger.debug("generated image URL found in output.%s", key)
                return value
    return None


def extract_cost(output: object) -> float | None:
    """Pull ``output.cost`` (USD) out of a COMPLETED job, if present."""
    payload = _unwrap_output(output)
    if payload is None:
        return None
    cost = payload.get("cost")
    if isinstance(cost, bool):
        return None
    if isinstance(cost, (int, float)):
        return float(cost)
    return None


def job_error_message(data: dict) -> str:
    """Best-effort human explanation for a FAILED/CANCELLED job."""
    output = data.get("output")
    payload = _unwrap_output(output)
    if payload:
        for key in ("error", "error_message", "message", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return sanitize_error(value)
    for key in ("error", "detail", "message"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return sanitize_error(value)
    return f"job ended with status {data.get('status')!r}"


@dataclass(frozen=True)
class GenerationResult:
    """Everything the manifest needs from one successful generation."""

    job_id: str
    image_url: str
    cost_usd: float | None
    delay_time_ms: int | None
    execution_time_ms: int | None
    worker_id: str | None


class RunPodClient:
    """Thin, retrying async wrapper around the z-image-turbo endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = RUNPOD_BASE_URL,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        job_timeout: float = DEFAULT_JOB_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        max_retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise RunPodError("RunPod API key is empty")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.job_timeout = job_timeout
        self.poll_interval = poll_interval
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(request_timeout, connect=15.0),
            transport=transport,
            follow_redirects=False,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _safe(self, text: str) -> str:
        """Sanitize an error message AND scrub this client's own API key.

        ``sanitize_error`` catches credential-shaped patterns; a hostile or
        buggy server could still echo the bare key back in an error body, so
        the exact key value is replaced unconditionally.
        """
        return sanitize_error(text).replace(self._api_key, "<redacted>")

    async def __aenter__(self) -> "RunPodClient":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def generate(
        self,
        *,
        prompt: str,
        image_url: str,
        size: str = DEFAULT_SIZE,
        strength: float = DEFAULT_STRENGTH,
        seed: int = DEFAULT_SEED,
        output_format: str = DEFAULT_FORMAT,
        enable_safety_checker: bool = True,
    ) -> GenerationResult:
        """Run one image-to-image generation and return its result.

        Raises :class:`RunPodJobError` when the job fails and
        :class:`RunPodError` for transport/protocol problems.
        """
        payload = {
            "input": {
                "prompt": prompt,
                "image": image_url,
                "size": size,
                "strength": strength,
                "seed": seed,
                "output_format": output_format,
                "enable_safety_checker": enable_safety_checker,
            }
        }
        deadline = time.monotonic() + self.job_timeout
        submitted = await self._request_with_retries("POST", "/runsync", json=payload)
        return await self._await_completion(submitted, deadline)

    # -- internals ---------------------------------------------------------

    async def _await_completion(self, data: dict, deadline: float) -> GenerationResult:
        status = data.get("status")
        job_id = data.get("id")
        if status == TERMINAL_OK:
            return self._parse_result(data)
        if status in ("IN_QUEUE", "IN_PROGRESS"):
            if not isinstance(job_id, str) or not job_id:
                raise RunPodError(
                    self._safe(
                        f"/runsync returned non-terminal status {status!r} "
                        "without a job id"
                    )
                )
            logger.info("job %s not finished synchronously (%s); polling status", job_id, status)
            return await self._poll_status(job_id, deadline)
        if status in TERMINAL_BAD:
            raise RunPodJobError(
                self._safe(job_error_message(data)),
                job_id=job_id if isinstance(job_id, str) else None,
                status=str(status),
            )
        raise RunPodError(self._safe(f"unexpected job status: {status!r}"))

    async def _poll_status(self, job_id: str, deadline: float) -> GenerationResult:
        delay = self.poll_interval
        while True:
            if time.monotonic() >= deadline:
                raise RunPodError(
                    self._safe(
                        f"job {job_id} did not finish within {self.job_timeout:.0f}s"
                    )
                )
            await asyncio.sleep(delay)
            data = await self._request_with_retries(
                "GET", f"/status/{job_id}", deadline=deadline
            )
            status = data.get("status")
            if status == TERMINAL_OK:
                return self._parse_result(data)
            if status in ("IN_QUEUE", "IN_PROGRESS"):
                delay = min(delay * 1.5, 10.0)  # back off gently while queued
                continue
            if status in TERMINAL_BAD:
                raise RunPodJobError(
                    self._safe(job_error_message(data)),
                    job_id=job_id,
                    status=str(status),
                )
            raise RunPodError(
                self._safe(
                    f"unexpected job status {status!r} while polling job {job_id}"
                )
            )

    def _parse_result(self, data: dict) -> GenerationResult:
        job_id = data.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise RunPodError("COMPLETED response is missing the job id")
        output = data.get("output")
        image_url = extract_image_url(output)
        if image_url is None:
            payload = _unwrap_output(output)
            keys = sorted(payload.keys()) if payload else type(output).__name__
            raise RunPodError(
                self._safe(
                    f"job {job_id} completed but the response contained no image URL "
                    f"(output keys: {keys})"
                )
            )
        return GenerationResult(
            job_id=job_id,
            image_url=image_url,
            cost_usd=extract_cost(output),
            delay_time_ms=_as_int(data.get("delayTime")),
            execution_time_ms=_as_int(data.get("executionTime")),
            worker_id=data.get("workerId") if isinstance(data.get("workerId"), str) else None,
        )

    async def _request_with_retries(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        deadline: float | None = None,
    ) -> dict:
        attempts = self.max_retries + 1
        last_error: RunPodError | None = None
        for attempt in range(attempts):
            if deadline is not None and time.monotonic() >= deadline:
                raise RunPodError("timed out waiting for the job to finish")
            try:
                response = await self._client.request(method, path, json=json)
            except httpx.TimeoutException:
                last_error = RunPodError(
                    self._safe(
                        f"request to {path} timed out "
                        f"(attempt {attempt + 1}/{attempts})"
                    )
                )
            except httpx.HTTPError as exc:
                last_error = RunPodError(
                    self._safe(f"transport error calling {path}: {exc!r}")
                )
            else:
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        raise RunPodError(
                            self._safe(f"RunPod returned a non-JSON response for {path}")
                        ) from None
                    if not isinstance(data, dict):
                        raise RunPodError(
                            self._safe(
                                f"RunPod returned an unexpected response shape for {path}"
                            )
                        )
                    return data
                if response.status_code in RETRYABLE_STATUS:
                    last_error = RunPodError(
                        f"HTTP {response.status_code} from {path}: "
                        f"{self._safe(response.text[:300])}"
                    )
                    retry_after = _parse_retry_after(response)
                    if attempt < attempts - 1:
                        wait = backoff_delay(attempt)
                        if retry_after is not None:
                            wait = max(wait, retry_after)
                        logger.warning(
                            "%s %s -> HTTP %d; retrying in %.1fs (attempt %d/%d)",
                            method,
                            path,
                            response.status_code,
                            wait,
                            attempt + 1,
                            attempts,
                        )
                        await asyncio.sleep(wait)
                        continue
                else:
                    raise RunPodError(
                        f"HTTP {response.status_code} from {path}: "
                        f"{self._safe(response.text[:300])}"
                    )
            if attempt < attempts - 1:
                await asyncio.sleep(backoff_delay(attempt))
        raise last_error or RunPodError(self._safe(f"request to {path} failed"))


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _parse_retry_after(response: httpx.Response) -> float | None:
    header = response.headers.get("retry-after")
    if not header:
        return None
    try:
        return max(0.0, min(float(header), 120.0))
    except ValueError:
        return None


async def download_image(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
) -> bytes:
    """Download a generated image, validating scheme, type and size.

    RunPod image URLs expire (7 days per the docs), so this runs immediately
    after a COMPLETED job.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RunPodError(f"refusing to download from non-HTTP(S) URL")
    try:
        response = await client.get(url, timeout=120.0, follow_redirects=True)
    except httpx.HTTPError as exc:
        raise RunPodError(sanitize_error(f"failed to download generated image: {exc!r}")) from exc
    if response.status_code != 200:
        raise RunPodError(
            f"generated image download failed with HTTP {response.status_code}"
        )
    content_type = response.headers.get("content-type", "")
    if not content_type.lower().startswith("image/"):
        raise RunPodError(
            f"generated image URL returned content-type {content_type!r}, not an image"
        )
    if len(response.content) > max_bytes:
        raise RunPodError(
            f"generated image exceeds {max_bytes} bytes — refusing to save"
        )
    if not response.content:
        raise RunPodError("generated image download was empty")
    return response.content
