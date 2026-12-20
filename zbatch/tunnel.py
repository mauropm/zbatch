"""Tunnel providers: expose the local image server over public HTTPS.

Two providers are supported, both managed as subprocesses with the same
lifecycle (start → discover public URL → verify → clean shutdown):

* **cloudflare** (default) — `cloudflared tunnel --url http://127.0.0.1:<port>`
  quick tunnel.  Free, no Cloudflare account or authtoken required; the random
  ``https://<random>.trycloudflare.com`` URL is parsed from the agent's output.
* **ngrok** — `ngrok http <port>`.  The public HTTPS URL is read from the
  ngrok local agent API (``http://127.0.0.1:4040/api/tunnels``), with stdout
  log parsing as a fallback.  Requires ``NGROK_AUTHTOKEN``, passed to the
  subprocess through its environment — never on the command line where it
  would be visible in ``ps`` output.

In both cases the tunnel is verified by fetching a known path through the
public URL before any billable RunPod call is made.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import signal
import socket
from collections import deque
from urllib.parse import urlparse

import httpx

logger = logging.getLogger("zbatch.tunnel")

NGROK_INSPECT_PORT = 4040  # ngrok agent inspect API, localhost-only
DEFAULT_STARTUP_TIMEOUT = 60.0
DEFAULT_SHUTDOWN_TIMEOUT = 10.0

TUNNEL_PROVIDERS = ("cloudflare", "ngrok")
DEFAULT_TUNNEL_PROVIDER = "cloudflare"

_CLOUDFLARE_URL_RE = re.compile(
    r"https://[A-Za-z0-9][A-Za-z0-9-]*\.trycloudflare\.com"
)


class TunnelError(RuntimeError):
    """A tunnel could not be started, reached, or shut down."""


def find_ngrok_binary() -> str:
    """Locate the ngrok executable or raise a helpful :class:`TunnelError`."""
    found = shutil.which("ngrok")
    if found:
        return found
    raise TunnelError(
        "ngrok executable not found. Install it with 'brew install ngrok' "
        "(macOS) or from https://ngrok.com/download, then re-run."
    )


def find_cloudflared_binary() -> str:
    """Locate the cloudflared executable or raise a helpful error."""
    found = shutil.which("cloudflared")
    if found:
        return found
    raise TunnelError(
        "cloudflared executable not found. Install it with "
        "'brew install cloudflared' (macOS) or from "
        "https://developers.cloudflare.com/cloudflare-one/connections/"
        "connect-networks/downloads/, then re-run."
    )


def _port_in_use(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


# -- agent output sinks -----------------------------------------------------------


class _OutputSink:
    """Collects recent agent output lines; subclasses extract URL/errors."""

    def __init__(self, max_lines: int = 200) -> None:
        self._lines: deque[str] = deque(maxlen=max_lines)
        self.url: str | None = None
        self.error: str | None = None

    def feed(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        self._lines.append(text)
        self._extract(text)

    def _extract(self, text: str) -> None:
        raise NotImplementedError

    @property
    def recent(self) -> list[str]:
        return list(self._lines)[-10:]


class _AgentOutput(_OutputSink):
    """Parses ngrok v3 JSON log lines (``--log-format json``).

    Tunnel URLs appear in ``log.obj.url``; fatal messages in ``log.msg`` of
    error-level records.
    """

    def _extract(self, text: str) -> None:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        entry = payload.get("log")
        if not isinstance(entry, dict):
            return
        obj = entry.get("obj")
        if isinstance(obj, dict):
            candidate = obj.get("url")
            if (
                self.url is None
                and isinstance(candidate, str)
                and candidate.startswith("https://")
            ):
                self.url = candidate
        level = str(entry.get("level", "")).lower()
        if level in ("error", "crit", "fatal") and self.error is None:
            message = entry.get("msg")
            if isinstance(message, str):
                self.error = message


class _CloudflareOutput(_OutputSink):
    """Extracts the quick-tunnel URL from cloudflared's log output."""

    def _extract(self, text: str) -> None:
        if self.url is not None:
            return
        match = _CLOUDFLARE_URL_RE.search(text)
        if match:
            self.url = match.group(0)


# -- shared subprocess lifecycle ------------------------------------------------------


class _SubprocessTunnel:
    """Base class: run a tunnel agent as a subprocess and discover its URL."""

    provider = "tunnel"

    def __init__(
        self,
        port: int,
        *,
        binary: str | None = None,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        shutdown_timeout: float = DEFAULT_SHUTDOWN_TIMEOUT,
    ) -> None:
        self.port = port
        self._binary = binary
        self._startup_timeout = startup_timeout
        self._shutdown_timeout = shutdown_timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._public_url: str | None = None

    @property
    def public_url(self) -> str | None:
        return self._public_url

    # -- hooks ---------------------------------------------------------------

    def _find_binary(self) -> str:
        raise NotImplementedError

    def _command(self, binary: str) -> list[str]:
        raise NotImplementedError

    def _subprocess_env(self) -> dict[str, str]:
        return os.environ.copy()

    def _make_output(self) -> _OutputSink:
        raise NotImplementedError

    def _prepare(self) -> None:
        """Called before spawning (provider-specific pre-checks)."""

    async def _extra_url_source(self, output: _OutputSink) -> str | None:
        """Provider-specific URL source checked before stdout (async)."""
        return None

    # -- lifecycle ---------------------------------------------------------------

    async def start(self) -> str:
        """Spawn the agent and return its public HTTPS URL."""
        binary = self._binary or self._find_binary()
        self._prepare()
        env = self._subprocess_env()
        logger.info("starting %s tunnel to local port %d", self.provider, self.port)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self._command(binary),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise TunnelError(
                f"{self.provider} executable not found: {binary}"
            ) from exc
        except OSError as exc:
            raise TunnelError(f"failed to start {self.provider}: {exc}") from exc

        output = self._make_output()
        reader = asyncio.create_task(self._read_stdout(self._proc, output))
        try:
            url = await self._discover_url(output)
        finally:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader

        if not url:
            tail = "\n".join(output.recent) or "(no output)"
            raise TunnelError(
                f"{self.provider} did not produce a tunnel URL within "
                f"{self._startup_timeout:.0f}s. Recent output:\n{tail}"
            )
        self._public_url = url
        logger.info("%s tunnel ready: %s", self.provider.capitalize(), url)
        return url

    async def _discover_url(self, output: _OutputSink) -> str | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._startup_timeout
        while loop.time() < deadline:
            proc = self._proc
            if proc is not None and proc.returncode is not None:
                # Agent died (bad config, no network, ...): surface why.
                await asyncio.sleep(0.2)  # let the reader drain
                detail = output.error or "unknown error"
                raise TunnelError(
                    f"{self.provider} exited unexpectedly "
                    f"(code {proc.returncode}): {detail}\nRecent output:\n"
                    + "\n".join(output.recent)
                )
            extra = await self._extra_url_source(output)
            if extra:
                return extra
            if output.url:
                return output.url
            await asyncio.sleep(0.5)
        return output.url

    async def _read_stdout(
        self, proc: asyncio.subprocess.Process, output: _OutputSink
    ) -> None:
        if proc.stdout is None:
            return
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            output.feed(line.decode("utf-8", errors="replace"))

    async def stop(self) -> None:
        """Terminate the agent cleanly (SIGTERM, then SIGKILL)."""
        proc = self._proc
        self._proc = None
        if proc is None or proc.returncode is not None:
            return
        try:
            # start_new_session=True makes the child a process-group leader.
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=self._shutdown_timeout)
            logger.info("%s tunnel stopped", self.provider)
        except asyncio.TimeoutError:
            logger.warning(
                "%s did not exit after SIGTERM; sending SIGKILL", self.provider
            )
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=5.0)

    async def verify(
        self,
        path: str = "/health",
        timeout: float = 15.0,
        dns_wait: float = 90.0,
    ) -> bool:
        """Confirm the tunnel end to end before any billable call.

        Freshly registered quick-tunnel hostnames take ~30 s to appear in
        public DNS, and local resolvers may cache the pre-registration
        NXDOMAIN for minutes (observed with Tailscale/mDNSResponder).  The
        RunPod worker resolves from *its* network, not ours, so verification
        must not depend on the local resolver:

        1. wait for the hostname to resolve via a public DoH resolver;
        2. HTTPS GET through the edge using the resolved IP with proper SNI
           (bypasses local DNS entirely);
        3. fall back to a plain request through the system resolver (works
           when local DNS is healthy, e.g. ngrok or warmed caches).
        """
        if not self._public_url:
            return False
        parsed = urlparse(self._public_url)
        hostname = parsed.hostname or ""
        url = self._public_url.rstrip("/") + path
        full_path = (parsed.path.rstrip("/") + path) or "/"

        if _is_ip_literal(hostname):
            ip: str | None = hostname  # nothing to resolve
        else:
            ip = await _wait_for_public_dns(hostname, timeout=dns_wait)

        if ip:
            # The edge can answer 502/503/504/530 for a few seconds while a
            # freshly registered tunnel connection propagates; retry those
            # before declaring failure.
            status: int | None = None
            for attempt in range(4):
                status = await asyncio.to_thread(
                    _https_get_via_ip, ip, hostname, full_path, timeout
                )
                if status == 200:
                    break
                if status not in (502, 503, 504, 530) or attempt == 3:
                    break
                await asyncio.sleep(2.0)
            if status == 200:
                logger.info(
                    "tunnel verified: %s proxies to the local server",
                    url.split("?", 1)[0],
                )
                return True
            if status is not None:
                logger.warning(
                    "edge check for %s returned HTTP %s; falling back to the "
                    "system resolver",
                    hostname,
                    status,
                )

        last = "no attempt made"
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(
                    timeout=timeout, follow_redirects=True
                ) as client:
                    response = await client.get(url)
            except httpx.HTTPError as exc:
                last = str(exc)
            else:
                if response.status_code == 200:
                    logger.info(
                        "tunnel verified: %s proxies to the local server",
                        url.split("?", 1)[0],
                    )
                    return True
                last = f"HTTP {response.status_code}"
            if attempt < 2:
                await asyncio.sleep(1.0)
        logger.warning(
            "tunnel verification failed for %s: %s", url.split("?", 1)[0], last
        )
        return False


def _is_ip_literal(hostname: str) -> bool:
    import ipaddress

    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


async def _wait_for_public_dns(
    hostname: str, timeout: float = 90.0, interval: float = 3.0
) -> str | None:
    """Poll Cloudflare's public DoH until *hostname* has an A record.

    Returns the first IPv4 answer, or ``None`` if it never appears within
    *timeout*.  This is the ground truth for "can RunPod resolve this URL",
    independent of this machine's resolver state.
    """
    if not hostname:
        return None
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    async with httpx.AsyncClient(timeout=8.0) as client:
        while loop.time() < deadline:
            answers = await doh_lookup_a(client, hostname)
            if answers:
                return answers[0]
            await asyncio.sleep(interval)
    logger.warning(
        "public DNS lookup for %s did not succeed within %.0fs", hostname, timeout
    )
    return None


DOH_URL = "https://cloudflare-dns.com/dns-query"


async def doh_lookup_a(client: httpx.AsyncClient, hostname: str) -> list[str]:
    """Query Cloudflare's public DNS-over-HTTPS; return A records.

    Empty list on NXDOMAIN, errors or non-JSON responses.
    """
    try:
        response = await client.get(
            DOH_URL,
            params={"name": hostname, "type": "A"},
            headers={"Accept": "application/dns-json"},
        )
    except httpx.HTTPError:
        return []
    if response.status_code != 200:
        return []
    try:
        data = response.json()
    except ValueError:
        return []
    if not isinstance(data, dict) or data.get("Status") != 0:
        return []
    answers = data.get("Answer") or []
    return [
        answer["data"]
        for answer in answers
        if isinstance(answer, dict)
        and answer.get("type") == 1
        and isinstance(answer.get("data"), str)
    ]


def _https_get_via_ip(
    ip: str, hostname: str, path: str, timeout: float
) -> int | None:
    """HTTPS GET to *ip* with SNI and certificate verification for *hostname*.

    Bypasses the local resolver (which may have a stale NXDOMAIN cached for a
    freshly registered quick-tunnel hostname) while still proving the full
    edge → tunnel → local-server path.  Returns the HTTP status code, or
    ``None`` on connection/TLS errors.  Runs in a worker thread (blocking).
    """
    import ssl

    try:
        context = ssl.create_default_context()
        with socket.create_connection((ip, 443), timeout=timeout) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as tls:
                request = (
                    f"GET {path} HTTP/1.1\r\n"
                    f"Host: {hostname}\r\n"
                    "User-Agent: zbatch-verify/1.0\r\n"
                    "Accept: */*\r\n"
                    "Connection: close\r\n"
                    "\r\n"
                )
                tls.sendall(request.encode())
                chunks: list[bytes] = []
                while True:
                    chunk = tls.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
    except (OSError, ssl.SSLError):
        return None
    raw = b"".join(chunks).decode("latin-1", errors="replace")
    status_line = raw.split("\r\n", 1)[0]
    parts = status_line.split()
    if len(parts) < 2 or not parts[1].isdigit():
        return None
    return int(parts[1])


# -- providers ------------------------------------------------------------------------


class NgrokTunnel(_SubprocessTunnel):
    """``ngrok http <port>`` with inspect-API URL discovery."""

    provider = "ngrok"

    def __init__(self, port: int, authtoken: str, **kwargs: object) -> None:
        super().__init__(port, **kwargs)  # type: ignore[arg-type]
        self.authtoken = authtoken
        self._inspect_api_busy = False

    def _find_binary(self) -> str:
        return find_ngrok_binary()

    def _command(self, binary: str) -> list[str]:
        return [
            binary,
            "http",
            str(self.port),
            "--log",
            "stdout",
            "--log-format",
            "json",
        ]

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        # Authtoken via environment, never via argv (visible in ps).
        env["NGROK_AUTHTOKEN"] = self.authtoken
        return env

    def _make_output(self) -> _OutputSink:
        return _AgentOutput()

    def _prepare(self) -> None:
        self._inspect_api_busy = _port_in_use("127.0.0.1", NGROK_INSPECT_PORT)
        if self._inspect_api_busy:
            logger.warning(
                "port %d is already serving; another ngrok agent may own the "
                "inspect API — relying on stdout log parsing instead",
                NGROK_INSPECT_PORT,
            )

    async def _extra_url_source(self, output: _OutputSink) -> str | None:
        """The local agent API is the primary URL source (per spec).

        When the inspect API was already busy before we started, it may belong
        to a different agent; in that case we ignore it and rely on stdout
        parsing (our own process output is unambiguous).
        """
        if self._inspect_api_busy:
            return None
        url = f"http://127.0.0.1:{NGROK_INSPECT_PORT}/api/tunnels"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                response = await client.get(url)
        except httpx.HTTPError:
            return None
        if response.status_code != 200:
            return None
        try:
            payload = response.json()
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        tunnels = payload.get("tunnels")
        if not isinstance(tunnels, list):
            return None
        for tunnel in tunnels:
            if not isinstance(tunnel, dict):
                continue
            public = tunnel.get("public_url")
            if isinstance(public, str) and public.startswith("https://"):
                return public
        return None


class CloudflareTunnel(_SubprocessTunnel):
    """``cloudflared tunnel --url http://127.0.0.1:<port>`` quick tunnel.

    Free and account-less: Cloudflare assigns a random
    ``https://<random>.trycloudflare.com`` URL, printed in the agent's output.
    The tunnel exists only while cloudflared runs.
    """

    provider = "cloudflare"

    def _find_binary(self) -> str:
        return find_cloudflared_binary()

    def _command(self, binary: str) -> list[str]:
        return [
            binary,
            "--no-autoupdate",
            "tunnel",
            "--url",
            f"http://127.0.0.1:{self.port}",
        ]

    def _make_output(self) -> _OutputSink:
        return _CloudflareOutput()


def make_tunnel(
    provider: str,
    port: int,
    *,
    ngrok_authtoken: str | None = None,
    binary: str | None = None,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    shutdown_timeout: float = DEFAULT_SHUTDOWN_TIMEOUT,
) -> _SubprocessTunnel:
    """Factory: build the tunnel agent for *provider*."""
    if provider == "ngrok":
        if not ngrok_authtoken:
            raise TunnelError(
                "NGROK_AUTHTOKEN is required for --tunnel ngrok; set it in "
                ".env (see .env.example) or use the free --tunnel cloudflare"
            )
        return NgrokTunnel(
            port,
            ngrok_authtoken,
            binary=binary,
            startup_timeout=startup_timeout,
            shutdown_timeout=shutdown_timeout,
        )
    if provider == "cloudflare":
        return CloudflareTunnel(
            port,
            binary=binary,
            startup_timeout=startup_timeout,
            shutdown_timeout=shutdown_timeout,
        )
    raise TunnelError(
        f"unknown tunnel provider {provider!r}; "
        f"choose from {', '.join(TUNNEL_PROVIDERS)}"
    )


def validate_public_url(url: str) -> str:
    """Sanity-check a public URL before handing it to RunPod.

    Rejects non-HTTP(S) schemes, embedded credentials and fragments.  Warns
    (but allows) plain HTTP so local/testing tunnels still work; real ngrok
    and cloudflared tunnels are always HTTPS.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise TunnelError(f"tunnel URL must be http(s), got {url!r}")
    if parsed.username or parsed.password:
        raise TunnelError("tunnel URL must not contain credentials")
    if parsed.fragment:
        raise TunnelError("tunnel URL must not contain a fragment")
    if parsed.scheme != "https":
        logger.warning(
            "tunnel URL is not HTTPS (%s) — fine for local testing, but "
            "production tunnels are always HTTPS",
            url,
        )
    return url
