"""Image selection: which files from the input directory take part in a batch.

Rules:

* only regular files with a supported extension (png/jpg/jpeg/webp) count;
* hidden files and directories are ignored;
* ``--files`` accepts bare filenames (no path components) that must exist in
  the input directory;
* ``--count all`` takes every candidate, ``--count N`` the first N (sorted by
  name).
"""

from __future__ import annotations

from pathlib import Path

from .config import SUPPORTED_EXTENSIONS


class SelectionError(ValueError):
    """The requested selection cannot be satisfied."""


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def list_candidate_images(input_dir: Path) -> list[Path]:
    """All supported, non-hidden images in *input_dir*, sorted by name."""
    if not input_dir.is_dir():
        raise SelectionError(f"input directory does not exist: {input_dir}")
    entries = [
        entry
        for entry in input_dir.iterdir()
        if is_supported_image(entry) and not entry.name.startswith(".")
    ]
    return sorted(entries, key=lambda p: p.name)


def parse_count(value: str) -> int | None:
    """``'all'`` -> ``None``; ``'N'`` -> a positive integer."""
    text = str(value).strip().lower()
    if text == "all":
        return None
    try:
        count = int(text)
    except ValueError:
        raise SelectionError(
            f"--count must be 'all' or a positive integer, got {value!r}"
        ) from None
    if count < 1:
        raise SelectionError(f"--count must be at least 1, got {count}")
    return count


def select_images(
    input_dir: Path,
    count: str = "all",
    files: str | None = None,
) -> list[Path]:
    """Resolve ``--count`` / ``--files`` into a concrete, ordered file list."""
    candidates = list_candidate_images(input_dir)
    if not candidates:
        raise SelectionError(
            f"no supported images (png/jpg/jpeg/webp) found in {input_dir}"
        )

    if files:
        names = [name.strip() for name in files.split(",") if name.strip()]
        if not names:
            raise SelectionError("--files was provided but contains no filenames")
        selected: list[Path] = []
        seen: set[str] = set()
        for name in names:
            if name in (".", "..") or "/" in name or "\\" in name or Path(name).name != name:
                raise SelectionError(
                    f"--files accepts bare filenames only, got {name!r}"
                )
            path = input_dir / name
            if not path.exists():
                raise SelectionError(f"file not found in input directory: {name}")
            if not is_supported_image(path):
                raise SelectionError(
                    f"unsupported image format (need png/jpg/jpeg/webp): {name}"
                )
            if name not in seen:
                seen.add(name)
                selected.append(path)
        return selected

    limit = parse_count(count)
    if limit is None:
        return candidates
    return candidates[:limit]
