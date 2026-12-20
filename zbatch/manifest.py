"""Batch manifest: the durable record of every job, and the basis for resume.

Layout in the output directory::

    manifest.json            batch-level manifest (this module)
    <stem>_zimage.png        generated image (extension follows --format)
    <stem>_zimage.json       per-job metadata (one JSON per source image)

The manifest is written atomically (temp file + ``os.replace``) after every
job, so an interrupted batch can be resumed with ``--resume`` without
regenerating completed images.  A job counts as completed only when its status
is ``completed`` *and* its output file still exists on disk.

Security note: the manifest stores **no URLs at all** — not the tokenised
source-image URL (it contains the per-run image-server token) and not the
RunPod result URL.  Only filenames, ids, timings and costs are persisted.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("zbatch.manifest")

MANIFEST_VERSION = 1
MANIFEST_FILENAME = "manifest.json"

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class JobRecord:
    """Everything recorded about one source image's generation job."""

    source_image: str
    status: str = STATUS_PENDING
    job_id: str | None = None  # local job id (uuid4)
    runpod_request_id: str | None = None  # RunPod job/request id
    worker_id: str | None = None
    prompt: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    output_filename: str | None = None
    duration_seconds: float | None = None
    cost_usd: float | None = None
    delay_time_ms: int | None = None
    execution_time_ms: int | None = None
    attempts: int = 0
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobRecord":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Manifest:
    """Batch-level manifest persisted at ``<output>/manifest.json``."""

    path: Path
    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)
    input_dir: str = ""
    output_dir: str = ""
    prompt: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    jobs: dict[str, JobRecord] = field(default_factory=dict)

    # -- persistence -------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> "Manifest | None":
        """Load an existing manifest, or ``None`` when absent/unreadable."""
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("could not read manifest %s: %s", path, exc)
            return None
        if not isinstance(raw, dict) or raw.get("manifest_version") != MANIFEST_VERSION:
            logger.warning(
                "manifest %s has an unsupported version; starting a new batch", path
            )
            return None
        jobs_raw = raw.get("jobs")
        jobs: dict[str, JobRecord] = {}
        if isinstance(jobs_raw, dict):
            for name, job in jobs_raw.items():
                if isinstance(job, dict):
                    jobs[str(name)] = JobRecord.from_dict(job)
        return cls(
            path=path,
            batch_id=str(raw.get("batch_id") or uuid.uuid4().hex),
            created_at=str(raw.get("created_at") or _utcnow()),
            updated_at=str(raw.get("updated_at") or _utcnow()),
            input_dir=str(raw.get("input_dir") or ""),
            output_dir=str(raw.get("output_dir") or ""),
            prompt=str(raw.get("prompt") or ""),
            params=raw.get("params") if isinstance(raw.get("params"), dict) else {},
            jobs=jobs,
        )

    def to_dict(self) -> dict[str, Any]:
        totals = {
            "jobs": len(self.jobs),
            "completed": sum(1 for j in self.jobs.values() if j.status == STATUS_COMPLETED),
            "failed": sum(1 for j in self.jobs.values() if j.status == STATUS_FAILED),
            "cost_usd": round(
                sum(j.cost_usd or 0.0 for j in self.jobs.values()), 6
            ),
        }
        return {
            "manifest_version": MANIFEST_VERSION,
            "batch_id": self.batch_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "prompt": self.prompt,
            "params": self.params,
            "totals": totals,
            "jobs": {name: job.to_dict() for name, job in self.jobs.items()},
        }

    def save(self) -> None:
        """Atomically write the manifest (tmp file + os.replace)."""
        self.updated_at = _utcnow()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=".manifest-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            _remove_quietly(tmp_name)
            raise

    # -- job helpers ---------------------------------------------------------

    def upsert(self, record: JobRecord) -> None:
        self.jobs[record.source_image] = record

    def completed_outputs(self, output_dir: Path) -> set[str]:
        """Source filenames that are completed *and* whose output exists."""
        completed: set[str] = set()
        for name, job in self.jobs.items():
            if job.status != STATUS_COMPLETED or not job.output_filename:
                continue
            if (output_dir / job.output_filename).is_file():
                completed.add(name)
        return completed

    def write_job_metadata(self, record: JobRecord, output_dir: Path) -> Path:
        """Write the per-job metadata JSON next to the generated image."""
        stem = Path(record.source_image).stem
        meta_path = output_dir / f"{stem}_zimage.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(record.to_dict(), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(meta_path.parent), prefix=".jobmeta-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, meta_path)
        except BaseException:
            _remove_quietly(tmp_name)
            raise
        return meta_path


def _remove_quietly(path: str) -> None:
    """Best-effort cleanup of a temp file after a failed atomic write."""
    with contextlib.suppress(OSError):
        os.unlink(path)


def reconstruct_completed_jobs(
    output_dir: Path,
    selected: list[Path],
    prompt: str,
    params: dict,
) -> dict[str, JobRecord]:
    """Rebuild completed job records from per-job metadata files.

    Safety net for ``--resume`` when ``manifest.json`` is missing or corrupt:
    a source image counts as completed only when

    * its ``<stem>_zimage.json`` metadata exists and parses,
    * the metadata says ``status == completed``,
    * the metadata's prompt and params match the current invocation, and
    * the output file still exists on disk.

    Returns a mapping of source filename -> reconstructed record.
    """
    reconstructed: dict[str, JobRecord] = {}
    for source in selected:
        meta_path = output_dir / f"{source.stem}_zimage.json"
        if not meta_path.is_file():
            continue
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("status") != STATUS_COMPLETED:
            continue
        if data.get("prompt") != prompt or data.get("params") != params:
            continue
        output_filename = data.get("output_filename")
        if not isinstance(output_filename, str) or not (
            output_dir / output_filename
        ).is_file():
            continue
        reconstructed[source.name] = JobRecord.from_dict(data)
    return reconstructed
