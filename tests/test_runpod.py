"""RunPod client: request contract, retries/backoff, polling, parsing, redaction.

All HTTP goes through httpx.MockTransport — no real RunPod calls in tests.
"""

from __future__ import annotations

import json

import httpx
import pytest

from zbatch.runpod import (
    GenerationResult,
    RunPodClient,
    RunPodError,
    RunPodJobError,
    backoff_delay,
    download_image,
    extract_cost,
    extract_image_url,
    sanitize_error,
)

API_KEY = "rk-unit-test-key-0123456789"

COMPLETED_BODY = {
    "id": "sync-abc123",
    "status": "COMPLETED",
    "delayTime": 120,
    "executionTime": 3400,
    "workerId": "worker-1",
    "output": {"result": "https://image.runpod.ai/z-image-turbo/abc/output.png", "cost": 0.005},
}


def make_client(handler, **kwargs) -> RunPodClient:
    kwargs.setdefault("poll_interval", 0.01)
    kwargs.setdefault("max_retries", 2)
    return RunPodClient(API_KEY, transport=httpx.MockTransport(handler), **kwargs)


@pytest.fixture
def no_sleep(monkeypatch):
    """Record (and skip) real sleeps so retry tests stay fast."""
    delays: list[float] = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("zbatch.runpod.asyncio.sleep", fake_sleep)
    return delays


# -- happy path ------------------------------------------------------------------


async def test_generate_completed_immediately(no_sleep):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=COMPLETED_BODY)

    async with make_client(handler) as client:
        result = await client.generate(prompt="make it watercolor", image_url="https://example.com/a.png?token=x")

    assert isinstance(result, GenerationResult)
    assert result.job_id == "sync-abc123"
    assert result.image_url == "https://image.runpod.ai/z-image-turbo/abc/output.png"
    assert result.cost_usd == 0.005
    assert result.delay_time_ms == 120
    assert result.execution_time_ms == 3400
    assert result.worker_id == "worker-1"

    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/v2/z-image-turbo/runsync"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    body = json.loads(request.content)
    # only documented fields are ever sent
    assert set(body["input"].keys()) == {
        "prompt", "image", "size", "strength", "seed", "output_format",
        "enable_safety_checker",
    }
    assert body["input"]["prompt"] == "make it watercolor"
    assert body["input"]["image"] == "https://example.com/a.png?token=x"


async def test_generate_accepts_image_url_alias(no_sleep):
    body = {
        "id": "sync-x",
        "status": "COMPLETED",
        "output": {"image_url": "https://image.runpod.ai/x.png", "cost": 0.005},
    }

    async with make_client(lambda request: httpx.Response(200, json=body)) as client:
        result = await client.generate(prompt="p", image_url="https://e/i.png")
    assert result.image_url == "https://image.runpod.ai/x.png"


async def test_generate_accepts_list_output(no_sleep):
    body = {
        "id": "sync-x",
        "status": "COMPLETED",
        "output": [{"result": "https://image.runpod.ai/x.png", "cost": 0.005}],
    }

    async with make_client(lambda request: httpx.Response(200, json=body)) as client:
        result = await client.generate(prompt="p", image_url="https://e/i.png")
    assert result.image_url == "https://image.runpod.ai/x.png"


async def test_completed_without_url_raises(no_sleep):
    body = {"id": "sync-x", "status": "COMPLETED", "output": {"something": 1}}

    async with make_client(lambda request: httpx.Response(200, json=body)) as client:
        with pytest.raises(RunPodError, match="no image URL"):
            await client.generate(prompt="p", image_url="https://e/i.png")


# -- async job polling -------------------------------------------------------------


async def test_generate_polls_until_completed(no_sleep):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.method == "POST":
            return httpx.Response(200, json={"id": "job-1", "status": "IN_QUEUE"})
        # first poll: still running; second: done
        if calls.count(request.url.path) == 1:
            return httpx.Response(200, json={"id": "job-1", "status": "IN_PROGRESS"})
        return httpx.Response(200, json=COMPLETED_BODY)

    async with make_client(handler) as client:
        result = await client.generate(prompt="p", image_url="https://e/i.png")

    assert result.job_id == "sync-abc123"
    assert calls[0] == "/v2/z-image-turbo/runsync"
    assert all(path == "/v2/z-image-turbo/status/job-1" for path in calls[1:])
    assert len(calls) >= 3


async def test_generate_failed_job_raises_job_error(no_sleep):
    body = {
        "id": "job-bad",
        "status": "FAILED",
        "output": {"error": "safety checker rejected the input"},
    }

    async with make_client(lambda request: httpx.Response(200, json=body)) as client:
        with pytest.raises(RunPodJobError, match="safety checker") as exc_info:
            await client.generate(prompt="p", image_url="https://e/i.png")
    assert exc_info.value.job_id == "job-bad"
    assert exc_info.value.status == "FAILED"


async def test_generate_unexpected_status_raises(no_sleep):
    body = {"id": "job-x", "status": "WEIRD_STATE"}

    async with make_client(lambda request: httpx.Response(200, json=body)) as client:
        with pytest.raises(RunPodError, match="unexpected job status"):
            await client.generate(prompt="p", image_url="https://e/i.png")


# -- retries and backoff -------------------------------------------------------------


async def test_retries_on_429_then_succeeds(no_sleep):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limited"})
        return httpx.Response(200, json=COMPLETED_BODY)

    async with make_client(handler, max_retries=3) as client:
        result = await client.generate(prompt="p", image_url="https://e/i.png")
    assert result.job_id == "sync-abc123"
    assert attempts["n"] == 2
    assert len(no_sleep) == 1  # one backoff sleep between attempts


async def test_retries_on_5xx_then_succeeds(no_sleep):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json=COMPLETED_BODY)

    async with make_client(handler, max_retries=3) as client:
        await client.generate(prompt="p", image_url="https://e/i.png")
    assert attempts["n"] == 3


async def test_retries_on_transport_error(no_sleep):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ConnectError("connection reset")
        return httpx.Response(200, json=COMPLETED_BODY)

    async with make_client(handler, max_retries=3) as client:
        await client.generate(prompt="p", image_url="https://e/i.png")
    assert attempts["n"] == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_client_errors_are_not_retried(no_sleep, status):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(status, json={"error": "bad request"})

    async with make_client(handler, max_retries=3) as client:
        with pytest.raises(RunPodError, match=f"HTTP {status}"):
            await client.generate(prompt="p", image_url="https://e/i.png")
    assert attempts["n"] == 1  # failed fast, no retry


async def test_retries_exhausted_raises(no_sleep):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(500, json={"error": "boom"})

    async with make_client(handler, max_retries=2) as client:
        with pytest.raises(RunPodError, match="HTTP 500"):
            await client.generate(prompt="p", image_url="https://e/i.png")
    assert attempts["n"] == 3  # initial + 2 retries


def test_backoff_delay_is_bounded_and_growing():
    import random

    rng = random.Random(42)
    previous = 0.0
    for attempt in range(6):
        delay = backoff_delay(attempt, rng=rng)
        ceiling = min(30.0, 1.0 * (2**attempt))
        assert ceiling / 2 <= delay <= ceiling
        previous = delay
    assert backoff_delay(10, rng=rng) <= 30.0  # capped


# -- output parsing helpers -----------------------------------------------------------


def test_extract_image_url_variants():
    assert extract_image_url({"result": "https://a/x.png"}) == "https://a/x.png"
    assert extract_image_url({"image_url": "https://a/x.png"}) == "https://a/x.png"
    assert extract_image_url({"url": "https://a/x.png"}) == "https://a/x.png"
    assert extract_image_url({"result": "ftp://a/x.png"}) is None  # scheme check
    assert extract_image_url({"other": 1}) is None
    assert extract_image_url(None) is None
    assert extract_image_url("string") is None
    assert extract_image_url([{"result": "https://a/x.png"}]) == "https://a/x.png"


def test_extract_cost():
    assert extract_cost({"cost": 0.005}) == 0.005
    assert extract_cost({"cost": 0}) == 0.0
    assert extract_cost({"cost": "0.005"}) is None
    assert extract_cost({"cost": True}) is None
    assert extract_cost(None) is None


# -- redaction ---------------------------------------------------------------------------


def test_sanitize_error_redacts_bearer_and_key_values():
    text = f"failed with Authorization: Bearer {API_KEY} and api_key={API_KEY}"
    cleaned = sanitize_error(text)
    assert API_KEY not in cleaned
    assert "<redacted>" in cleaned


def test_sanitize_error_redacts_bare_query_token():
    """The per-run image-server token appears in source URLs as ``?token=…``.

    ``record.error`` in the manifest goes through ``sanitize_error``, so if an
    exception message ever embeds a source URL the token must not survive into
    the manifest.  This mirrors logsetup's generic ``token=`` pattern.
    """
    source_url = "http://127.0.0.1:8123/images/photo.png?token=abcdefghij1234567890"
    cleaned = sanitize_error(f"failed to fetch {source_url}")
    assert "abcdefghij1234567890" not in cleaned
    assert "token=<redacted>" in cleaned
    # access_token=/auth_token= forms are handled by _KEYVALUE_RE, not the
    # bare-token pattern (no double-processing, no boundary match inside them)
    assert sanitize_error("access_token=abcdefghij1234567890") == "access_token=<redacted>"


async def test_error_messages_never_contain_the_api_key(no_sleep):
    def handler(request: httpx.Request) -> httpx.Response:
        # a hostile server echoing the Authorization header back at us
        auth = request.headers.get("Authorization", "")
        return httpx.Response(400, json={"error": f"bad auth: {auth}"})

    async with make_client(handler) as client:
        with pytest.raises(RunPodError) as exc_info:
            await client.generate(prompt="p", image_url="https://e/i.png")
    assert API_KEY not in str(exc_info.value)


async def test_client_scrubs_bare_key_echoed_by_server(no_sleep):
    """ZB-03 regression: a server echoing the *bare* key (no Bearer context)
    must still not leak it — the client scrubs its own key unconditionally."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": f"invalid key {API_KEY}"})

    async with make_client(handler) as client:
        with pytest.raises(RunPodError) as exc_info:
            await client.generate(prompt="p", image_url="https://e/i.png")
    assert API_KEY not in str(exc_info.value)
    assert "<redacted>" in str(exc_info.value)


async def test_failed_job_error_scrubs_bare_key(no_sleep):
    """The key must be scrubbed from FAILED-job error messages too."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "job-x",
                "status": "FAILED",
                "output": {"error": f"worker leaked {API_KEY} in its logs"},
            },
        )

    async with make_client(handler) as client:
        with pytest.raises(RunPodJobError) as exc_info:
            await client.generate(prompt="p", image_url="https://e/i.png")
    assert API_KEY not in str(exc_info.value)


# -- download ---------------------------------------------------------------------------


async def test_download_image_ok(png_bytes):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=png_bytes, headers={"Content-Type": "image/png"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        data = await download_image(http_client, "https://image.runpod.ai/x.png")
    assert data == png_bytes


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404, json={}),
        httpx.Response(200, content=b"<html>", headers={"Content-Type": "text/html"}),
        httpx.Response(200, content=b"", headers={"Content-Type": "image/png"}),
    ],
)
async def test_download_image_rejects_bad_responses(response, png_bytes):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: response)
    ) as http_client:
        with pytest.raises(RunPodError):
            await download_image(http_client, "https://image.runpod.ai/x.png")


async def test_download_image_rejects_non_http_scheme():
    async with httpx.AsyncClient() as http_client:
        with pytest.raises(RunPodError, match="non-HTTP"):
            await download_image(http_client, "file:///etc/passwd")
