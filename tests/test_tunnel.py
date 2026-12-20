"""ngrok tunnel management.

The subprocess lifecycle is exercised against a fake ``ngrok`` script, so no
real tunnel is opened in tests.  The inspect-API path is covered with a local
HTTP server standing in for the agent API.
"""

from __future__ import annotations

import json
import logging
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from zbatch import tunnel as tunnel_module
from zbatch.tunnel import (
    NGROK_INSPECT_PORT,
    CloudflareTunnel,
    NgrokTunnel,
    TunnelError,
    _AgentOutput,
    _CloudflareOutput,
    make_tunnel,
    validate_public_url,
)

FAKE_NGROK = """#!/usr/bin/env python3
import json, signal, sys, time

url = "{url}"

def emit(record):
    print(json.dumps(record), flush=True)

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

emit({{"log": {{"level": "info", "msg": "starting agent"}}}})
time.sleep(0.2)
emit({{"log": {{"level": "info", "msg": "started tunnel",
                "obj": {{"url": url, "proto": "https"}}}}}})
while True:
    time.sleep(0.1)
"""

FAKE_NGROK_FAILING = """#!/usr/bin/env python3
import json, sys
print(json.dumps({"log": {"level": "error", "msg": "ERR_NGROK_108 the authtoken is required"}}), flush=True)
sys.exit(1)
"""

FAKE_CLOUDFLARED = """#!/usr/bin/env python3
import signal, sys, time

url = "{url}"

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

print("2026-12-18T00:00:00Z INF Thank you for trying Cloudflare Tunnel.", flush=True)
time.sleep(0.2)
print(f"2026-12-18T00:00:02Z INF +  {{url}}  +", flush=True)
while True:
    time.sleep(0.1)
"""

FAKE_CLOUDFLARED_FAILING = """#!/usr/bin/env python3
import sys
print("2026-12-18T00:00:00Z ERR Unable to connect to Cloudflare. Please check your network connection.", flush=True)
sys.exit(1)
"""


def _write_script(tmp_path, name: str, content: str) -> str:
    path = tmp_path / name
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


@pytest.fixture
def fake_ngrok(tmp_path):
    def _make(url: str = "https://fake-tunnel.ngrok-free.app") -> str:
        return _write_script(tmp_path, "fake-ngrok", FAKE_NGROK.format(url=url))

    return _make


@pytest.fixture
def fake_cloudflared(tmp_path):
    def _make(url: str = "https://fake-quick-tunnel.trycloudflare.com") -> str:
        return _write_script(
            tmp_path, "fake-cloudflared", FAKE_CLOUDFLARED.format(url=url)
        )

    return _make


@pytest.fixture
def no_inspect_api(monkeypatch):
    """Make the ngrok inspect API unreachable: hermetic stdout-fallback tests.

    Without this, a real ngrok agent on the machine (port 4040) could answer
    the manager's API poll and break the test.
    """

    async def _none(self, output):
        return None

    monkeypatch.setattr(tunnel_module, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(NgrokTunnel, "_extra_url_source", _none)


# -- stdout log parsing ---------------------------------------------------------


def test_agent_output_extracts_url():
    output = _AgentOutput()
    output.feed('{"log": {"level": "info", "msg": "starting agent"}}')
    output.feed(
        '{"log": {"level": "info", "msg": "started tunnel",'
        ' "obj": {"url": "https://x.ngrok-free.app"}}}'
    )
    assert output.url == "https://x.ngrok-free.app"
    output.feed("not json at all")
    assert output.url == "https://x.ngrok-free.app"


def test_agent_output_captures_errors():
    output = _AgentOutput()
    output.feed('{"log": {"level": "error", "msg": "ERR_NGROK_108 boom"}}')
    assert output.error == "ERR_NGROK_108 boom"


def test_agent_output_keeps_recent_tail():
    output = _AgentOutput(max_lines=3)
    for i in range(10):
        output.feed(f"line {i}")
    assert len(output.recent) <= 10


# -- cloudflare output parsing ------------------------------------------------------


def test_cloudflare_output_extracts_trycloudflare_url():
    output = _CloudflareOutput()
    output.feed("2026-12-18T00:00:00Z INF Thank you for trying Cloudflare Tunnel.")
    assert output.url is None
    output.feed(
        "2026-12-18T00:00:02Z INF +  https://some-random-words.trycloudflare.com  +"
    )
    assert output.url == "https://some-random-words.trycloudflare.com"
    # first URL wins; later lines are ignored
    output.feed("https://other.trycloudflare.com")
    assert output.url == "https://some-random-words.trycloudflare.com"


def test_cloudflare_output_ignores_non_matching_lines():
    output = _CloudflareOutput()
    output.feed("2026-12-18T00:00:00Z INF registered tunnel connection")
    output.feed("garbage !!!")
    assert output.url is None
    assert output.error is None


# -- subprocess lifecycle -----------------------------------------------------------


async def test_start_discovers_url_from_stdout(fake_ngrok, no_inspect_api):
    tunnel = NgrokTunnel(
        8123, "fake-authtoken", binary=fake_ngrok(), startup_timeout=15.0
    )
    url = await tunnel.start()
    try:
        assert url == "https://fake-tunnel.ngrok-free.app"
        assert tunnel.public_url == url
        proc = tunnel._proc
        assert proc is not None and proc.returncode is None  # still running
    finally:
        await tunnel.stop()
    assert tunnel._proc is None or tunnel._proc.returncode is not None


async def test_stop_terminates_the_agent(fake_ngrok, no_inspect_api):
    tunnel = NgrokTunnel(
        8123, "fake-authtoken", binary=fake_ngrok(), startup_timeout=15.0
    )
    await tunnel.start()
    proc = tunnel._proc
    assert proc is not None
    await tunnel.stop()
    assert proc.returncode is not None  # process exited


async def test_stop_is_idempotent(fake_ngrok, no_inspect_api):
    tunnel = NgrokTunnel(
        8123, "fake-authtoken", binary=fake_ngrok(), startup_timeout=15.0
    )
    await tunnel.start()
    await tunnel.stop()
    await tunnel.stop()  # must not raise


async def test_failing_ngrok_raises_tunnel_error(tmp_path, no_inspect_api):
    script = _write_script(tmp_path, "fake-ngrok-fail", FAKE_NGROK_FAILING)
    tunnel = NgrokTunnel(
        8123, "bad-token", binary=script, startup_timeout=15.0
    )
    with pytest.raises(TunnelError, match="authtoken"):
        await tunnel.start()


async def test_missing_binary_raises(no_inspect_api):
    tunnel = NgrokTunnel(
        8123, "tok", binary="/nonexistent/ngrok-binary", startup_timeout=5.0
    )
    with pytest.raises(TunnelError):
        await tunnel.start()


# -- cloudflare quick tunnel -----------------------------------------------------------


async def test_cloudflare_start_discovers_url(fake_cloudflared):
    tunnel = CloudflareTunnel(
        8123, binary=fake_cloudflared(), startup_timeout=15.0
    )
    url = await tunnel.start()
    try:
        assert url == "https://fake-quick-tunnel.trycloudflare.com"
        assert tunnel.public_url == url
        proc = tunnel._proc
        assert proc is not None and proc.returncode is None  # still running
    finally:
        await tunnel.stop()
    assert tunnel._proc is None or tunnel._proc.returncode is not None


async def test_cloudflare_stop_terminates_the_agent(fake_cloudflared):
    tunnel = CloudflareTunnel(
        8123, binary=fake_cloudflared(), startup_timeout=15.0
    )
    await tunnel.start()
    proc = tunnel._proc
    assert proc is not None
    await tunnel.stop()
    assert proc.returncode is not None


async def test_cloudflare_failing_agent_raises(tmp_path):
    script = _write_script(tmp_path, "fake-cloudflared-fail", FAKE_CLOUDFLARED_FAILING)
    tunnel = CloudflareTunnel(8123, binary=script, startup_timeout=15.0)
    with pytest.raises(TunnelError, match="exited unexpectedly"):
        await tunnel.start()


async def test_cloudflare_missing_binary():
    tunnel = CloudflareTunnel(
        8123, binary="/nonexistent/cloudflared", startup_timeout=5.0
    )
    with pytest.raises(TunnelError):
        await tunnel.start()


# -- factory ------------------------------------------------------------------------------


def test_make_tunnel_cloudflare():
    tunnel = make_tunnel("cloudflare", 8080)
    assert isinstance(tunnel, CloudflareTunnel)
    assert tunnel.port == 8080


def test_make_tunnel_ngrok_requires_authtoken():
    with pytest.raises(TunnelError, match="NGROK_AUTHTOKEN"):
        make_tunnel("ngrok", 8080)
    with pytest.raises(TunnelError, match="NGROK_AUTHTOKEN"):
        make_tunnel("ngrok", 8080, ngrok_authtoken="")


def test_make_tunnel_ngrok_with_authtoken():
    tunnel = make_tunnel("ngrok", 8080, ngrok_authtoken="tok")
    assert isinstance(tunnel, NgrokTunnel)
    assert tunnel.authtoken == "tok"


def test_make_tunnel_unknown_provider():
    with pytest.raises(TunnelError, match="unknown tunnel provider"):
        make_tunnel("localtunnel", 8080)


def test_cloudflare_command_shape():
    tunnel = CloudflareTunnel(8123)
    command = tunnel._command("cloudflared")
    assert command[0] == "cloudflared"
    assert "tunnel" in command
    assert "--url" in command
    assert command[command.index("--url") + 1] == "http://127.0.0.1:8123"


# -- verify behaviour --------------------------------------------------------------------


class _FlakyHealthHandler(BaseHTTPRequestHandler):
    """502s the first N requests, then 200 — simulates a warming tunnel."""

    fail_count = 2
    requests_served = 0

    def do_GET(self):
        type(self).requests_served += 1
        if type(self).requests_served <= type(self).fail_count:
            self.send_response(502)
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            body = b'{"status": "ok"}'
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def flaky_server():
    _FlakyHealthHandler.fail_count = 2
    _FlakyHealthHandler.requests_served = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


async def test_verify_falls_back_to_system_resolver(flaky_server):
    """IP-literal URL: no DoH wait; raw TLS check fails on plain HTTP, so the
    httpx fallback (with retries) must carry the verification."""
    tunnel = CloudflareTunnel(8123)
    tunnel._public_url = flaky_server
    assert await tunnel.verify("/health", timeout=5.0)
    assert _FlakyHealthHandler.requests_served == 3  # 2 failures + 1 success


async def test_verify_gives_up_after_fallback_attempts(flaky_server):
    _FlakyHealthHandler.fail_count = 999
    tunnel = CloudflareTunnel(8123)
    tunnel._public_url = flaky_server
    assert not await tunnel.verify("/health", timeout=5.0)
    assert _FlakyHealthHandler.requests_served == 3


async def test_verify_without_public_url_fails():
    tunnel = CloudflareTunnel(8123)
    assert not await tunnel.verify("/health")


async def test_verify_uses_public_dns_and_edge_check(monkeypatch):
    """Hostname URL: DoH wait + edge check via resolved IP, no local DNS."""
    tunnel = CloudflareTunnel(8123)
    tunnel._public_url = "https://fake-tunnel.trycloudflare.com"

    async def fake_dns(hostname, timeout=90.0, interval=3.0):
        assert hostname == "fake-tunnel.trycloudflare.com"
        return "104.16.231.132"

    edge_calls: list[tuple] = []

    def fake_edge(ip, hostname, path, timeout):
        edge_calls.append((ip, hostname, path))
        return 200

    monkeypatch.setattr(tunnel_module, "_wait_for_public_dns", fake_dns)
    monkeypatch.setattr(tunnel_module, "_https_get_via_ip", fake_edge)

    assert await tunnel.verify("/health")
    assert edge_calls == [("104.16.231.132", "fake-tunnel.trycloudflare.com", "/health")]


async def test_verify_edge_non_200_falls_back(monkeypatch):
    tunnel = CloudflareTunnel(8123)
    tunnel._public_url = "http://127.0.0.1:9"  # nothing listens; fallback fails fast

    async def fake_dns(hostname, timeout=90.0, interval=3.0):
        return "127.0.0.1"

    async def fast_sleep(delay):
        return None

    monkeypatch.setattr(tunnel_module, "_wait_for_public_dns", fake_dns)
    monkeypatch.setattr(
        tunnel_module, "_https_get_via_ip", lambda ip, host, path, timeout: 502
    )
    monkeypatch.setattr(tunnel_module.asyncio, "sleep", fast_sleep)
    assert not await tunnel.verify("/health", timeout=2.0)


# -- DoH helpers ----------------------------------------------------------------------------


async def test_doh_lookup_a_parses_answers():
    def handler(request):
        assert request.url.params["name"] == "example.trycloudflare.com"
        assert request.url.params["type"] == "A"
        return httpx.Response(
            200,
            json={
                "Status": 0,
                "Answer": [
                    {"name": "example.trycloudflare.com", "type": 1, "data": "104.16.231.132"},
                    {"name": "example.trycloudflare.com", "type": 1, "data": "104.16.230.132"},
                    {"name": "example.trycloudflare.com", "type": 28, "data": "2606:4700::6810:e684"},
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        answers = await tunnel_module.doh_lookup_a(client, "example.trycloudflare.com")
    assert answers == ["104.16.231.132", "104.16.230.132"]  # A records only


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"Status": 3, "Answer": []}),  # NXDOMAIN
        httpx.Response(200, json={"Status": 0, "Answer": []}),  # no A records
        httpx.Response(500, json={}),
        httpx.Response(200, text="not json"),
    ],
)
async def test_doh_lookup_a_empty_on_nxdomain_or_error(response):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: response)
    ) as client:
        assert await tunnel_module.doh_lookup_a(client, "x.trycloudflare.com") == []


async def test_wait_for_public_dns_retries_until_record_appears(monkeypatch):
    calls = {"n": 0}

    async def fake_lookup(client, hostname):
        calls["n"] += 1
        if calls["n"] < 3:
            return []
        return ["198.51.100.7"]

    async def fast_sleep(delay):
        return None

    monkeypatch.setattr(tunnel_module, "doh_lookup_a", fake_lookup)
    monkeypatch.setattr(tunnel_module.asyncio, "sleep", fast_sleep)

    ip = await tunnel_module._wait_for_public_dns(
        "x.trycloudflare.com", timeout=30.0, interval=0.01
    )
    assert ip == "198.51.100.7"
    assert calls["n"] == 3


async def test_wait_for_public_dns_gives_up(monkeypatch):
    async def never(client, hostname):
        return []

    async def fast_sleep(delay):
        return None

    monkeypatch.setattr(tunnel_module, "doh_lookup_a", never)
    monkeypatch.setattr(tunnel_module.asyncio, "sleep", fast_sleep)

    ip = await tunnel_module._wait_for_public_dns(
        "x.trycloudflare.com", timeout=0.05, interval=0.01
    )
    assert ip is None


def test_is_ip_literal():
    assert tunnel_module._is_ip_literal("127.0.0.1")
    assert tunnel_module._is_ip_literal("::1")
    assert not tunnel_module._is_ip_literal("example.trycloudflare.com")


# -- inspect API path ------------------------------------------------------------------


async def test_inspect_api_url_is_preferred(fake_ngrok, monkeypatch):
    """Spec: the public URL comes from the ngrok local agent API."""
    api_url = "https://api-tunnel.ngrok-free.app"
    stdout_url = "https://stdout-tunnel.ngrok-free.app"

    payload = json.dumps({"tunnels": [{"public_url": api_url, "proto": "https"}]}).encode()

    class ApiHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ApiHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    api_port = server.server_address[1]

    monkeypatch.setattr(tunnel_module, "_port_in_use", lambda host, port: False)
    monkeypatch.setattr(tunnel_module, "NGROK_INSPECT_PORT", api_port)
    tunnel = NgrokTunnel(
        8123, "fake-authtoken", binary=fake_ngrok(url=stdout_url), startup_timeout=15.0
    )
    try:
        url = await tunnel.start()
        # the API answers before stdout does, so its URL must win
        assert url == api_url
    finally:
        await tunnel.stop()
        server.shutdown()


def test_inspect_port_default_is_4040():
    assert NGROK_INSPECT_PORT == 4040


# -- URL validation --------------------------------------------------------------------


def test_validate_public_url_accepts_https():
    assert (
        validate_public_url("https://abc.ngrok-free.app")
        == "https://abc.ngrok-free.app"
    )


def test_validate_public_url_allows_http_with_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="zbatch.tunnel"):
        assert validate_public_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080"
    assert any("HTTPS" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    "url",
    [
        "ftp://abc.ngrok-free.app",
        "https://user:pass@abc.ngrok-free.app",
        "https://abc.ngrok-free.app#fragment",
    ],
)
def test_validate_public_url_rejects_bad_urls(url):
    with pytest.raises(TunnelError):
        validate_public_url(url)
