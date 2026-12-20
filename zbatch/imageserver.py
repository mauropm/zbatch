"""Local, token-authenticated image server.

Serves reference images from a single input directory so the RunPod worker can
fetch them over the ngrok tunnel.  Security model:

* binds to ``127.0.0.1`` only — the ngrok tunnel is the only way in;
* every ``/images/{filename}`` request must carry the run's random token
  (compared in constant time);
* filenames are validated strictly: no path separators, no ``..``, no control
  characters, supported extension only; the fully resolved path must remain
  inside the input directory (blocks symlink escapes);
* the app exposes exactly two routes — ``/health`` and ``/images/{filename}``.
  Output directories, logs, ``.env`` and anything else are unreachable by
  construction because nothing else is mounted.
"""

from __future__ import annotations

import hmac
import logging
import secrets
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from .config import EXTENSION_MEDIA_TYPES, SUPPORTED_EXTENSIONS

logger = logging.getLogger("zbatch.imageserver")

MAX_FILENAME_LENGTH = 255


def generate_image_token() -> str:
    """A fresh per-run token for the image URLs handed to RunPod."""
    return secrets.token_urlsafe(32)


def _validate_filename(filename: str) -> None:
    """Raise :class:`HTTPException` unless *filename* is a safe bare name."""
    if not filename or len(filename) > MAX_FILENAME_LENGTH:
        raise HTTPException(status_code=400, detail="invalid filename")
    if any(ord(char) < 32 or ord(char) == 127 for char in filename):
        raise HTTPException(status_code=400, detail="invalid filename")
    if "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    if filename in (".", ".."):
        raise HTTPException(status_code=400, detail="invalid filename")
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        # 404 rather than 400: do not confirm what exists on the server.
        raise HTTPException(status_code=404, detail="not found")


def create_app(input_dir: Path, token: str) -> FastAPI:
    """Build the FastAPI app rooted at *input_dir*, guarded by *token*."""
    app = FastAPI(
        title="zbatch-image-server",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    root = input_dir.resolve()
    expected_token = token

    def resolve_image(filename: str) -> Path:
        _validate_filename(filename)
        candidate = root / filename
        try:
            resolved = candidate.resolve()
        except OSError:
            raise HTTPException(status_code=404, detail="not found") from None
        if not resolved.is_relative_to(root):
            logger.warning("blocked path traversal attempt: %r", filename)
            raise HTTPException(status_code=404, detail="not found")
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return resolved

    @app.get("/health")
    async def health() -> dict[str, str]:
        # Unauthenticated on purpose: used to verify the tunnel end to end.
        # Leaks nothing but "the server is up".
        return {"status": "ok"}

    @app.get("/images/{filename}")
    async def get_image(
        filename: str, token: str | None = Query(default=None)
    ) -> FileResponse:
        # Compare as UTF-8 bytes: compare_digest() raises TypeError on
        # non-ASCII str, which would surface as an unhandled 500.
        if not token or not hmac.compare_digest(
            token.encode("utf-8"), expected_token.encode("utf-8")
        ):
            raise HTTPException(status_code=401, detail="missing or invalid token")
        path = resolve_image(filename)
        media_type = EXTENSION_MEDIA_TYPES.get(
            path.suffix.lower(), "application/octet-stream"
        )
        return FileResponse(
            path,
            media_type=media_type,
            headers={"Cache-Control": "no-store"},
        )

    return app


class ImageServerError(RuntimeError):
    """The local image server could not be started or stopped."""


class LocalImageServer:
    """Runs the FastAPI app on ``127.0.0.1`` in a background thread.

    A dedicated thread keeps uvicorn's event loop separate from the batch
    runner's asyncio loop, and (being off the main thread) uvicorn installs no
    signal handlers, so Ctrl-C stays with the CLI.
    """

    def __init__(
        self,
        input_dir: Path,
        *,
        port: int = 0,
        token: str | None = None,
    ) -> None:
        self.input_dir = input_dir.resolve()
        self.token = token or generate_image_token()
        self._requested_port = port
        self._port = port
        self._server = uvicorn.Server(
            uvicorn.Config(
                create_app(self.input_dir, self.token),
                host="127.0.0.1",
                port=port,
                # INVARIANT: keep this at "warning".  Because zbatch's sinks
                # live on the true root logger, uvicorn's hasHandlers() gate
                # is satisfied, so at "info"/"debug" per-request access lines
                # (tokenised source URLs) would start flowing into zbatch.log
                # — they are scrubbed only by the generic token= pattern, not
                # by an exact-registered secret.  "warning" keeps them out.
                log_level="warning",
                access_log=False,
                # Do NOT let uvicorn run its own logging dictConfig: it would
                # install StreamHandlers and set propagate=False on the
                # uvicorn loggers, bypassing zbatch's redaction filter and
                # dropping image-server errors from zbatch.log.  With
                # log_config=None, uvicorn logs propagate to the true root
                # logger, which carries the redaction filter and sinks.
                log_config=None,
            )
        )
        # uvicorn's configure_logging() still clears uvicorn.access handlers
        # and disables its propagation when access_log=False — even with
        # log_config=None.  Restore propagation so every uvicorn record (if
        # any is ever emitted) flows through the redaction filter too.
        logging.getLogger("uvicorn.access").propagate = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._port == 0:
            raise ImageServerError("image server has not been started yet")
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 20.0) -> None:
        self._thread = threading.Thread(
            target=self._server.run,
            name="zbatch-image-server",
            daemon=True,
        )
        self._thread.start()
        deadline = time.monotonic() + timeout
        while not self._server.started and time.monotonic() < deadline:
            if self._thread is not None and not self._thread.is_alive():
                raise ImageServerError("image server thread died during startup")
            time.sleep(0.02)
        if not self._server.started:
            raise ImageServerError(f"image server did not start within {timeout:.0f}s")
        servers = self._server.servers or []
        if servers:
            self._port = int(servers[0].sockets[0].getsockname()[1])
        logger.info(
            "image server listening on %s (serving %s)", self.base_url, self.input_dir
        )

    def stop(self, timeout: float = 10.0) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("image server thread did not exit cleanly")
            self._thread = None
        logger.info("image server stopped")
