"""End-to-end integration tests with a mocked RunPod.

The whole local pipeline runs for real (image server on localhost, manifest,
output files); only the two external boundaries are faked:

* the ngrok tunnel — a ``tunnel_factory`` that returns the local server URL;
* RunPod — an ``httpx.MockTransport`` that validates the request contract,
  fetches the source image through the "tunnel" (proving RunPod could really
  fetch it), and returns a COMPLETED job pointing at a local fake CDN.

Covers the acceptance criteria that can be proven without spending money:
independent per-image submission, download to output/, manifest accuracy,
interrupt/resume without duplication, path-traversal defence through the
served URL, and credential non-leakage into URLs, manifest and logs.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from zbatch import runpod as runpod_module
from zbatch.config import PRICE_PER_IMAGE_USD
from zbatch.logsetup import setup_logging
from zbatch.manifest import MANIFEST_FILENAME, STATUS_COMPLETED, Manifest
from zbatch.runner import BatchOptions, run_batch
from zbatch.selection import SelectionError

FAKE_API_KEY = "rk-integration-test-key-0987654321"
FAKE_NGROK_TOKEN = "ng-integration-test-token-0987654321"


# -- fake CDN (serves the "generated" image RunPod would return) ------------------


class _CdnHandler(BaseHTTPRequestHandler):
    payload: bytes = b""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def cdn_server(png_bytes):
    _CdnHandler.payload = png_bytes
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CdnHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


# -- fake tunnel ----------------------------------------------------------------------


class FakeTunnel:
    """Stands in for ngrok: the 'public' URL is the local server itself."""

    def __init__(self, port: int, authtoken: str, binary: str | None = None):
        self.port = port
        self.authtoken = authtoken
        self.started = False
        self.stopped = False

    async def start(self) -> str:
        self.started = True
        return f"http://127.0.0.1:{self.port}"

    async def stop(self):
        self.stopped = True

    async def verify(self, path: str = "/health", timeout: float = 15.0) -> bool:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"http://127.0.0.1:{self.port}{path}")
        return response.status_code == 200


# -- fake RunPod ------------------------------------------------------------------------


def _source_filename(image_url: str) -> str:
    return urlparse(image_url).path.rsplit("/", 1)[-1]


class FakeRunPod:
    """MockTransport handler recording requests and serving results.

    For every /runsync it fetches the source image URL exactly as the real
    RunPod worker would — proving the tokenised tunnel URL works — and then
    returns COMPLETED (or FAILED for sources listed in ``fail_sources``).
    """

    def __init__(self, cdn_url: str):
        self.cdn_url = cdn_url
        self.requests: list[dict] = []
        self.fetched_source_urls: list[str] = []
        self.source_fetch_statuses: list[int] = []
        self.fail_sources: set[str] = set()

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == f"Bearer {FAKE_API_KEY}"
        body = json.loads(request.content)
        assert set(body.keys()) == {"input"}
        self.requests.append(body)

        if request.url.path.endswith("/runsync"):
            image_url = body["input"]["image"]
            self.fetched_source_urls.append(image_url)
            fetch = httpx.get(image_url, timeout=30.0)
            self.source_fetch_statuses.append(fetch.status_code)
            if fetch.status_code != 200:
                return httpx.Response(
                    200,
                    json={
                        "id": f"sync-fail-{_source_filename(image_url)}",
                        "status": "FAILED",
                        "output": {"error": "source image not reachable"},
                    },
                )
            assert fetch.headers["content-type"].startswith("image/")
            source = _source_filename(image_url)
            if source in self.fail_sources:
                return httpx.Response(
                    200,
                    json={
                        "id": f"sync-fail-{source}",
                        "status": "FAILED",
                        "output": {"error": f"mock failure for {source}"},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": f"sync-{source}",
                    "status": "COMPLETED",
                    "delayTime": 10,
                    "executionTime": 1234,
                    "workerId": "fake-worker",
                    "output": {"result": self.cdn_url, "cost": PRICE_PER_IMAGE_USD},
                },
            )
        return httpx.Response(404, json={"error": "unexpected path"})


@pytest.fixture
def mock_runpod(monkeypatch):
    """Install a RunPodClient that talks to a FakeRunPod via MockTransport."""

    def _install(fake: FakeRunPod) -> None:
        original_init = runpod_module.RunPodClient.__init__

        def patched_init(self, api_key, **kwargs):
            kwargs["transport"] = fake.transport()
            kwargs["poll_interval"] = 0.01
            original_init(self, api_key, **kwargs)

        monkeypatch.setattr(runpod_module.RunPodClient, "__init__", patched_init)

    return _install


# -- options fixture ----------------------------------------------------------------------


@pytest.fixture
def batch_options(make_input_dir, output_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("NGROK_AUTHTOKEN", FAKE_NGROK_TOKEN)

    def _make(**overrides) -> BatchOptions:
        input_dir = make_input_dir()
        options = BatchOptions(
            input_dir=input_dir,
            output_dir=output_dir,
            prompt="turn it into a watercolor painting",
            count="all",
            concurrency=2,
            retries=1,
            env_file=tmp_path / "nonexistent.env",  # force env-var credentials
            tunnel_factory=lambda port, authtoken, binary=None: FakeTunnel(
                port, authtoken
            ),
        )
        for key, value in overrides.items():
            setattr(options, key, value)
        return options

    return _make


# -- tests ---------------------------------------------------------------------------------


async def test_full_batch_end_to_end(
    batch_options, cdn_server, png_bytes, mock_runpod
):
    options = batch_options()
    fake = FakeRunPod(cdn_server)
    mock_runpod(fake)

    summary = await run_batch(options)

    # every selected image was submitted independently
    assert summary.selected == 3
    assert summary.completed == 3
    assert summary.failed == 0
    assert len(fake.requests) == 3
    assert summary.total_cost_usd == pytest.approx(3 * PRICE_PER_IMAGE_USD)

    # RunPod received fetchable, tokenised URLs — one per source image
    assert len(fake.fetched_source_urls) == 3
    assert all(status == 200 for status in fake.source_fetch_statuses)
    sources = sorted(_source_filename(url) for url in fake.fetched_source_urls)
    assert sources == ["img-01.png", "img-02.png", "img-03.png"]
    for url in fake.fetched_source_urls:
        query = parse_qs(urlparse(url).query)
        assert "token" in query and len(query["token"][0]) >= 32

    # generated images landed in the output directory
    for name in ("img-01_zimage.png", "img-02_zimage.png", "img-03_zimage.png"):
        out_path = options.output_dir / name
        assert out_path.is_file()
        assert out_path.read_bytes() == png_bytes

    # manifest accuracy
    manifest = Manifest.load(options.output_dir / MANIFEST_FILENAME)
    assert manifest is not None
    assert len(manifest.jobs) == 3
    for job in manifest.jobs.values():
        assert job.status == STATUS_COMPLETED
        assert job.runpod_request_id and job.runpod_request_id.startswith("sync-")
        assert job.worker_id == "fake-worker"
        assert job.cost_usd == PRICE_PER_IMAGE_USD
        assert job.duration_seconds is not None
        assert job.output_filename and job.output_filename.endswith("_zimage.png")
        assert job.prompt == options.prompt

    # per-job metadata files
    for stem in ("img-01", "img-02", "img-03"):
        meta = options.output_dir / f"{stem}_zimage.json"
        assert meta.is_file()
        data = json.loads(meta.read_text())
        assert data["status"] == STATUS_COMPLETED

    assert summary.all_succeeded


async def test_resume_skips_completed_and_reruns_failed(
    batch_options, cdn_server, mock_runpod
):
    options = batch_options()
    fake = FakeRunPod(cdn_server)
    fake.fail_sources = {"img-02.png"}
    mock_runpod(fake)

    first = await run_batch(options)
    assert first.completed == 2
    assert first.failed == 1

    # resume: only the failed image is regenerated
    fake.requests.clear()
    fake.fetched_source_urls.clear()
    fake.fail_sources = set()

    second = await run_batch(BatchOptions(**{**options.__dict__, "resume": True}))

    assert second.skipped_resumed == 2
    assert second.completed == 1
    assert second.failed == 0
    # exactly one new RunPod call, for the previously failed image
    assert len(fake.requests) == 1
    assert _source_filename(fake.fetched_source_urls[0]) == "img-02.png"

    # manifest now shows all three completed, with no duplicates
    manifest = Manifest.load(options.output_dir / MANIFEST_FILENAME)
    assert manifest is not None
    assert len(manifest.jobs) == 3
    assert all(job.status == STATUS_COMPLETED for job in manifest.jobs.values())


async def test_runpod_cannot_fetch_outside_input(
    batch_options, cdn_server, png_bytes, tmp_path, mock_runpod
):
    """A symlink inside input/ pointing outside must not be servable.

    The symlink sorts last (``zz-``) so the batch probe (first image) still
    verifies the tunnel with a regular image.
    """
    options = batch_options()
    secret = tmp_path / "secret-outside.png"
    secret.write_bytes(png_bytes)
    link = options.input_dir / "zz-escape.png"
    link.symlink_to(secret)

    fake = FakeRunPod(cdn_server)
    mock_runpod(fake)

    summary = await run_batch(options)

    statuses = dict(
        zip(
            [_source_filename(u) for u in fake.fetched_source_urls],
            fake.source_fetch_statuses,
        )
    )
    assert statuses["zz-escape.png"] == 404  # symlink escape blocked
    assert statuses["img-01.png"] == 200
    assert statuses["img-02.png"] == 200
    assert statuses["img-03.png"] == 200
    assert summary.failed == 1  # the escape job failed, others succeeded
    assert summary.completed == 3


async def test_resume_reconstructs_from_metadata_when_manifest_corrupt(
    batch_options, cdn_server, mock_runpod
):
    """ZB-06 regression: a corrupt manifest under --resume must not re-bill
    completed work — completed jobs are reconstructed from per-job metadata."""
    options = batch_options()
    fake = FakeRunPod(cdn_server)
    mock_runpod(fake)

    first = await run_batch(options)
    assert first.completed == 3

    # corrupt the manifest; per-job metadata stays intact
    (options.output_dir / MANIFEST_FILENAME).write_text("{corrupt!")
    fake.requests.clear()
    fake.fetched_source_urls.clear()

    second = await run_batch(BatchOptions(**{**options.__dict__, "resume": True}))

    assert second.skipped_resumed == 3
    assert second.completed == 0
    assert second.failed == 0
    assert len(fake.requests) == 0  # nothing re-billed, no tunnel needed
    # a fresh manifest was rebuilt with the three completed jobs
    manifest = Manifest.load(options.output_dir / MANIFEST_FILENAME)
    assert manifest is not None
    assert len(manifest.jobs) == 3
    assert all(job.status == STATUS_COMPLETED for job in manifest.jobs.values())


def test_check_output_collisions():
    """ZB-09: same-stem sources must not silently overwrite each other."""
    from zbatch.runner import check_output_collisions

    a = Path("/in/photo.png")
    b = Path("/in/photo.jpg")
    other = Path("/in/other.png")

    check_output_collisions([a], "png")  # alone: fine
    check_output_collisions([b], "png")
    check_output_collisions([a, other], "png")  # different stems: fine
    check_output_collisions([a, a], "png")  # duplicate: fine

    with pytest.raises(SelectionError, match="collision"):
        check_output_collisions([a, b], "png")  # same stem, different ext


async def test_credentials_never_leak(
    batch_options, cdn_server, mock_runpod, tmp_path
):
    """Acceptance criterion: no credential in URLs, manifest or logs."""
    options = batch_options()
    log_file = tmp_path / "zbatch-test.log"
    setup_logging(log_file=log_file, secrets=[FAKE_API_KEY, FAKE_NGROK_TOKEN])

    fake = FakeRunPod(cdn_server)
    mock_runpod(fake)

    summary = await run_batch(options)
    assert summary.completed == 3

    # 1. the RunPod key and ngrok token appear nowhere on disk in the output
    manifest_text = (options.output_dir / MANIFEST_FILENAME).read_text()
    log_text = log_file.read_text()
    for blob in (manifest_text, log_text):
        assert FAKE_API_KEY not in blob
        assert FAKE_NGROK_TOKEN not in blob

    # 2. the per-run image-server token is not in the manifest or logs
    tokens = {
        parse_qs(urlparse(url).query)["token"][0]
        for url in fake.fetched_source_urls
    }
    assert len(tokens) == 1  # one token for the whole run
    token = tokens.pop()
    assert token not in manifest_text
    assert token not in log_text

    # 3. the manifest stores no URLs at all — neither RunPod result URLs
    #    nor the tokenised source URLs
    assert "api.runpod.ai" not in manifest_text
    assert "/images/" not in manifest_text


def test_main_registers_credentials_with_redaction_filter(
    tmp_path, make_input_dir, monkeypatch
):
    """NEW-02 regression: the production CLI path must load credentials and
    register their exact values with the redaction filter BEFORE logging.

    If the ``load_secrets``/``setup_logging`` wiring in ``zimage.main()`` is
    removed or reordered, the fake key below reaches the log file unredacted
    (no generic pattern matches it) and this test fails.
    """
    import logging

    import zimage
    from zbatch.runner import BatchError

    fake_key = "rk-main-wiring-test-key-0987654321"
    input_dir = make_input_dir(("img-01.png",))
    output_dir = tmp_path / "out"
    env_file = tmp_path / "fake.env"
    env_file.write_text(f"RUNPOD_API_KEY={fake_key}\n")

    # real environment variables win over .env values — make sure neither
    # shadows the fake file (and nothing real leaks into the test)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.delenv("NGROK_AUTHTOKEN", raising=False)

    def fake_run(options, total_jobs):
        # simulate a leaky log line: the credential lands in a message
        logging.getLogger("zbatch.wiring").warning(
            "debugging credential %s in a message", fake_key
        )
        raise BatchError("stop before rendering the summary")

    monkeypatch.setattr(zimage, "_run_with_progress", fake_run)

    code = zimage.main(
        [
            "--input", str(input_dir),
            "--output", str(output_dir),
            "--prompt", "test",
            "--count", "1",
            "--env-file", str(env_file),
        ]
    )

    assert code == 1  # the BatchError path in main()
    log_text = (output_dir / "zbatch.log").read_text()
    assert fake_key not in log_text
    assert "<redacted>" in log_text
