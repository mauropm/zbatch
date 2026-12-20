"""Shared fixtures: tiny real images and input/output directories."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (16, 12)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 12), color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def png_bytes() -> bytes:
    return _png_bytes((255, 0, 0))


@pytest.fixture
def jpeg_bytes() -> bytes:
    return _jpeg_bytes((0, 255, 0))


@pytest.fixture
def make_input_dir(tmp_path, png_bytes, jpeg_bytes):
    """Factory: create an input directory with the given image files."""

    def _make(names: tuple[str, ...] = ("img-01.png", "img-02.png", "img-03.png")) -> Path:
        input_dir = tmp_path / "input"
        input_dir.mkdir(exist_ok=True)
        for name in names:
            target = input_dir / name
            if name.lower().endswith((".jpg", ".jpeg")):
                target.write_bytes(jpeg_bytes)
            else:
                target.write_bytes(png_bytes)
        return input_dir

    return _make


@pytest.fixture
def output_dir(tmp_path) -> Path:
    path = tmp_path / "output"
    path.mkdir()
    return path
