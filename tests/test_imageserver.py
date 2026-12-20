"""Image server: authentication, filename validation, path-traversal defence.

Every traversal payload must end in a non-200 response and must never leak
file contents — regardless of which layer (router, validation, resolve check)
rejects it.
"""

from __future__ import annotations

import logging

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from zbatch.imageserver import (
    LocalImageServer,
    _validate_filename,
    create_app,
    generate_image_token,
)

TOKEN = "unit-test-token-1234567890"

SECRET_CONTENT = b"RUNPOD_API_KEY=should-never-be-served"


@pytest.fixture
def image_dir(tmp_path, png_bytes, jpeg_bytes):
    d = tmp_path / "input"
    d.mkdir()
    (d / "photo.png").write_bytes(png_bytes)
    (d / "photo.jpg").write_bytes(jpeg_bytes)
    (d / "photo.webp").write_bytes(png_bytes)  # bytes don't matter for routing
    (d / "notes.txt").write_bytes(SECRET_CONTENT)
    (d / ".env").write_bytes(SECRET_CONTENT)
    (d / "manifest.json").write_bytes(b'{"secret": true}')
    return d


@pytest.fixture
async def client(image_dir):
    app = create_app(image_dir, TOKEN)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


def url_for(filename: str, token: str | None = TOKEN) -> str:
    path = f"/images/{filename}"
    if token is not None:
        path += f"?token={token}"
    return path


# -- health --------------------------------------------------------------------


async def test_health_requires_no_token(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# -- authentication --------------------------------------------------------------


async def test_image_without_token_is_rejected(client):
    response = await client.get("/images/photo.png")
    assert response.status_code == 401


async def test_image_with_wrong_token_is_rejected(client):
    response = await client.get(url_for("photo.png", token="wrong-token"))
    assert response.status_code == 401
    assert response.content != SECRET_CONTENT


async def test_non_ascii_token_is_rejected_not_crash(client):
    """ZB-04 regression: compare_digest() raises TypeError on non-ASCII str;
    the endpoint must answer 401, not 500."""
    response = await client.get("/images/photo.png?token=ünicode-tökén-0123456789")
    assert response.status_code == 401


async def test_image_with_correct_token_is_served(client, png_bytes):
    response = await client.get(url_for("photo.png"))
    assert response.status_code == 200
    assert response.content == png_bytes
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"


async def test_jpeg_media_type(client, jpeg_bytes):
    response = await client.get(url_for("photo.jpg"))
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


# -- filename validation ----------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "../.env",
        "..\\.env",
        "a/b.png",
        "a\\b.png",
        "",
        "photo.png\x00.txt",
        "x" * 300 + ".png",
    ],
)
def test_validate_filename_rejects_unsafe_names(filename):
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        _validate_filename(filename)


@pytest.mark.parametrize("filename", ["photo.png", "photo.JPG", "my photo.webp", "a..b.png"])
def test_validate_filename_accepts_safe_names(filename):
    _validate_filename(filename)  # must not raise


@pytest.mark.parametrize(
    "payload",
    [
        # percent-encoded traversal (no literal '/' so the URL is not normalised)
        "..%2f.env",
        "%2e%2e%2f.env",
        "..%2f..%2f.env",
        "%2e%2e%2finput%2f.env",
        "....%2f%2f.env",
        # traversal that survives decoding as a single segment
        "..%5c.env",
        # unsupported / non-image targets
        "notes.txt",
        ".env",
        "manifest.json",
        "nonexistent.png",
    ],
)
async def test_traversal_and_non_images_never_served(client, payload):
    response = await client.get(url_for(payload))
    assert response.status_code != 200
    assert SECRET_CONTENT not in response.content
    assert b'"secret": true' not in response.content


async def test_symlink_escaping_input_dir_is_blocked(image_dir, tmp_path, png_bytes):
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "secret.png"
    target.write_bytes(png_bytes)
    link = image_dir / "escape.png"
    link.symlink_to(target)

    app = create_app(image_dir, TOKEN)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        response = await ac.get(url_for("escape.png"))
    assert response.status_code == 404


async def test_app_exposes_only_two_routes(image_dir):
    app = create_app(image_dir, TOKEN)
    paths = {route.path for route in app.routes if hasattr(route, "path")}
    assert paths == {"/health", "/images/{filename}"}


def test_generate_image_token_is_random_and_long():
    a = generate_image_token()
    b = generate_image_token()
    assert a != b
    assert len(a) >= 32


def test_image_server_keeps_uvicorn_logs_on_redacted_root(tmp_path):
    """NEW-01 regression: constructing the image server must not let uvicorn
    install its own handlers or disable propagation — uvicorn logs (which may
    embed request details) have to flow through zbatch's redaction filter and
    sinks on the true root logger, not vanish or bypass redaction."""
    uvicorn_loggers = [
        logging.getLogger("uvicorn"),
        logging.getLogger("uvicorn.error"),
        logging.getLogger("uvicorn.access"),
    ]
    # isolate from any dictConfig state left behind by earlier tests
    for lg in uvicorn_loggers:
        lg.propagate = True
        lg.handlers.clear()

    LocalImageServer(tmp_path)  # builds the uvicorn.Config; no server started

    for lg in uvicorn_loggers:
        assert lg.propagate is True, f"{lg.name} must propagate to the redacted root"
        assert not lg.handlers, f"{lg.name} must not carry its own handlers"
