"""Selection logic: --count / --files resolution and validation."""

from __future__ import annotations

import pytest

from zbatch.selection import (
    SelectionError,
    list_candidate_images,
    parse_count,
    select_images,
)


@pytest.fixture
def input_dir(tmp_path, png_bytes):
    d = tmp_path / "input"
    d.mkdir()
    for name in ("b.png", "a.png", "c.jpg", "d.webp", "notes.txt", ".hidden.png"):
        (d / name).write_bytes(png_bytes)
    (d / "subdir").mkdir()
    (d / "subdir" / "nested.png").write_bytes(png_bytes)
    return d


def test_list_candidates_filters_and_sorts(input_dir):
    names = [p.name for p in list_candidate_images(input_dir)]
    assert names == ["a.png", "b.png", "c.jpg", "d.webp"]


def test_select_all(input_dir):
    selected = select_images(input_dir, count="all")
    assert len(selected) == 4


def test_select_count(input_dir):
    selected = select_images(input_dir, count="2")
    assert [p.name for p in selected] == ["a.png", "b.png"]


def test_select_count_larger_than_available(input_dir):
    selected = select_images(input_dir, count="99")
    assert len(selected) == 4


def test_parse_count():
    assert parse_count("all") is None
    assert parse_count("ALL") is None
    assert parse_count(" 3 ") == 3
    with pytest.raises(SelectionError):
        parse_count("zero")
    with pytest.raises(SelectionError):
        parse_count("0")
    with pytest.raises(SelectionError):
        parse_count("-2")


def test_select_files(input_dir):
    selected = select_images(input_dir, files="c.jpg,a.png")
    assert [p.name for p in selected] == ["c.jpg", "a.png"]


def test_select_files_deduplicates(input_dir):
    selected = select_images(input_dir, files="a.png,a.png,b.png")
    assert [p.name for p in selected] == ["a.png", "b.png"]


@pytest.mark.parametrize("bad", ["../a.png", "subdir/nested.png", "a.png,b", "missing.png"])
def test_select_files_rejects_bad_names(input_dir, bad):
    with pytest.raises(SelectionError):
        select_images(input_dir, files=bad)


def test_select_files_rejects_unsupported_format(input_dir):
    with pytest.raises(SelectionError):
        select_images(input_dir, files="notes.txt")


def test_select_empty_dir_raises(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SelectionError):
        select_images(empty)


def test_select_missing_dir_raises(tmp_path):
    with pytest.raises(SelectionError):
        select_images(tmp_path / "nope")
