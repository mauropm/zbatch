"""Batch orchestration: image server + tunnel + RunPod jobs + manifest.

Flow for one batch:

1. resolve the image selection (``--count`` / ``--files``);
2. load or create the manifest (``--resume`` skips completed jobs whose
   output file still exists);
3. start the localhost image server and the ngrok tunnel;
4. **verify** the tunnel end to end (health + one real image URL) *before*
   any billable RunPod call;
5. run jobs concurrently (``asyncio.Semaphore``), each one: submit to
   ``/runsync`` → poll if needed → download the generated image → save it and
   the per-job metadata → persist the manifest;
6. shut the tunnel and server down cleanly;
7. return a :class:`BatchSummary` for the CLI to render.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import httpx
from PIL import Image

from . import runpod, selection
from .config import (
    DEFAULT_CONCURRENCY,
    DEFAULT_FORMAT,
    DEFAULT_RETRIES,
    DEFAULT_SEED,
    DEFAULT_SIZE,
    DEFAULT_STRENGTH,
    FORMAT_EXTENSIONS,
    PRICE_PER_IMAGE_USD,
    load_secrets,
)
from .imageserver import LocalImageServer
from .manifest import (
    MANIFEST_FILENAME,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_RUNNING,
    JobRecord,
    Manifest,
    reconstruct_completed_jobs,
)
from .tunnel import (
    DEFAULT_TUNNEL_PROVIDER,
    NgrokTunnel,
    TunnelError,
    make_tunnel,
    validate_public_url,
)

logger = logging.getLogger("zbatch.runner")


class BatchError(RuntimeError):
    """The batch could not be started or completed."""


@dataclass
class BatchOptions:
    input_dir: Path
    output_dir: Path
    prompt: str
    count: str = "all"
    files: str | None = None
    strength: float = DEFAULT_STRENGTH
    size: str = DEFAULT_SIZE
    seed: int = DEFAULT_SEED
    output_format: str = DEFAULT_FORMAT
    concurrency: int = DEFAULT_CONCURRENCY
    retries: int = DEFAULT_RETRIES
    resume: bool = False
    port: int = 0
    request_timeout: float = runpod.DEFAULT_REQUEST_TIMEOUT
    job_timeout: float = runpod.DEFAULT_JOB_TIMEOUT
    tunnel_provider: str = DEFAULT_TUNNEL_PROVIDER
    tunnel_binary: str | None = None
    env_file: Path | None = None
    # injected for tests; None in production
    tunnel_factory: Callable[..., NgrokTunnel] | None = None


@dataclass
class BatchSummary:
    batch_id: str
    selected: int
    skipped_resumed: int
    completed: int
    failed: int
    total_cost_usd: float
    estimated_cost_usd: float
    duration_seconds: float
    records: list[JobRecord] = field(default_factory=list)

    @property
    def all_succeeded(self) -> bool:
        return self.failed == 0 and self.selected > 0


@dataclass
class _JobSpec:
    source: Path
    output_filename: str
    image_url: str
    record: JobRecord


def _utcnow() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def output_filename_for(source: Path, output_format: str) -> str:
    """``photo.png`` + format png -> ``photo_zimage.png``."""
    ext = FORMAT_EXTENSIONS[output_format]
    return f"{source.stem}_zimage{ext}"


def check_output_collisions(selected: list[Path], output_format: str) -> None:
    """Two sources must never map to the same output filename."""
    seen: dict[str, str] = {}
    for path in selected:
        name = output_filename_for(path, output_format)
        if name in seen and seen[name] != path.name:
            raise selection.SelectionError(
                f"output name collision: {seen[name]!r} and {path.name!r} both map "
                f"to {name!r}; rename one of the source files"
            )
        seen[name] = path.name


def build_image_url(public_base: str, filename: str, token: str) -> str:
    """Tokenised URL RunPod will fetch the source image from."""
    return f"{public_base.rstrip('/')}/images/{quote(filename, safe='')}?token={quote(token, safe='')}"


def _validate_image_bytes(data: bytes) -> None:
    """Structurally validate the downloaded payload with Pillow."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except Exception as exc:
        raise runpod.RunPodError(
            f"generated payload is not a valid image: {exc}"
        ) from exc


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".img-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        from .manifest import _remove_quietly

        _remove_quietly(tmp_name)
        raise


async def run_batch(
    options: BatchOptions,
    *,
    on_job_start: Callable[[str], None] | None = None,
    on_job_done: Callable[[str, JobRecord], None] | None = None,
) -> BatchSummary:
    """Execute one batch.  Raises :class:`BatchError` on setup failures."""
    started = time.monotonic()

    # -- 1. selection -------------------------------------------------------
    selected = selection.select_images(options.input_dir, options.count, options.files)
    check_output_collisions(selected, options.output_format)
    logger.info("selected %d image(s) from %s", len(selected), options.input_dir)

    # -- 2. manifest / resume ------------------------------------------------
    output_dir = options.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_FILENAME
    params = {
        "size": options.size,
        "strength": options.strength,
        "seed": options.seed,
        "format": options.output_format,
        "enable_safety_checker": True,
    }

    manifest: Manifest | None = None
    if options.resume:
        manifest = Manifest.load(manifest_path)
        if manifest is None:
            # Manifest missing or corrupt: reconstruct completed jobs from
            # per-job metadata so a resume never re-bills finished work.
            reconstructed = reconstruct_completed_jobs(
                output_dir, selected, options.prompt, params
            )
            if reconstructed:
                logger.warning(
                    "--resume: manifest unusable at %s; reconstructed %d "
                    "completed job(s) from per-job metadata — those images "
                    "will NOT be regenerated",
                    manifest_path,
                    len(reconstructed),
                )
                manifest = Manifest(
                    path=manifest_path,
                    input_dir=str(options.input_dir),
                    output_dir=str(output_dir),
                    prompt=options.prompt,
                    params=params,
                )
                for name, record in reconstructed.items():
                    manifest.upsert(record)
            else:
                logger.warning(
                    "--resume: no usable manifest at %s; starting a new batch",
                    manifest_path,
                )
        else:
            if manifest.prompt != options.prompt or manifest.params != params:
                logger.warning(
                    "resuming a batch whose prompt/parameters differ from the "
                    "current invocation; completed jobs will NOT be regenerated"
                )
    if manifest is None:
        if manifest_path.exists():
            logger.warning(
                "manifest already exists at %s — starting a new batch; use "
                "--resume to continue the previous one",
                manifest_path,
            )
        manifest = Manifest(
            path=manifest_path,
            input_dir=str(options.input_dir),
            output_dir=str(output_dir),
            prompt=options.prompt,
            params=params,
        )

    completed_before = manifest.completed_outputs(output_dir) if options.resume else set()
    to_run = [path for path in selected if path.name not in completed_before]
    skipped = [path for path in selected if path.name in completed_before]
    if skipped:
        logger.info(
            "resume: skipping %d already-completed image(s): %s",
            len(skipped),
            ", ".join(path.name for path in skipped),
        )

    summary = BatchSummary(
        batch_id=manifest.batch_id,
        selected=len(selected),
        skipped_resumed=len(skipped),
        completed=0,
        failed=0,
        total_cost_usd=0.0,
        estimated_cost_usd=len(selected) * PRICE_PER_IMAGE_USD,
        duration_seconds=0.0,
    )
    if not to_run:
        logger.info("nothing to do — all selected images are already completed")
        # Persist before returning: if the manifest was just reconstructed
        # from per-job metadata, this heals the corrupt/missing file.
        manifest.save()
        summary.duration_seconds = round(time.monotonic() - started, 2)
        summary.records = [manifest.jobs[path.name] for path in selected if path.name in manifest.jobs]
        return summary

    # -- 3-6. server + tunnel + jobs -----------------------------------------
    credentials = load_secrets(options.env_file)
    server = LocalImageServer(options.input_dir, port=options.port)
    tunnel = None

    try:
        server.start()
        if options.tunnel_factory is not None:
            tunnel = options.tunnel_factory(
                server.port,
                credentials.ngrok_authtoken,
                binary=options.tunnel_binary,
            )
        else:
            tunnel = make_tunnel(
                options.tunnel_provider,
                server.port,
                ngrok_authtoken=credentials.ngrok_authtoken,
                binary=options.tunnel_binary,
            )
        public_base = await tunnel.start()
        public_base = validate_public_url(public_base)

        # -- 4. verify before any billable call ------------------------------
        if not await tunnel.verify("/health"):
            raise BatchError(
                "tunnel verification failed: GET /health through the public URL "
                "did not return 200. Aborting before any RunPod calls."
            )
        probe = to_run[0]
        probe_path = (
            f"/images/{quote(probe.name, safe='')}"
            f"?token={quote(server.token, safe='')}"
        )
        if not await tunnel.verify(probe_path, timeout=30.0):
            raise BatchError(
                "tunnel verification failed: the probe image URL through the "
                "tunnel did not return 200. Aborting before any RunPod calls."
            )
        logger.info("tunnel verified: source images are reachable by RunPod")

        # -- 5. jobs ----------------------------------------------------------
        specs = [
            _JobSpec(
                source=path,
                output_filename=output_filename_for(path, options.output_format),
                image_url=build_image_url(public_base, path.name, server.token),
                record=JobRecord(
                    source_image=path.name,
                    job_id=uuid.uuid4().hex,
                    prompt=options.prompt,
                    params=params,
                    output_filename=output_filename_for(path, options.output_format),
                ),
            )
            for path in to_run
        ]
        semaphore = asyncio.Semaphore(options.concurrency)
        client = runpod.RunPodClient(
            credentials.runpod_api_key,
            request_timeout=options.request_timeout,
            job_timeout=options.job_timeout,
            max_retries=options.retries,
        )
        download_client = httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=15.0),
            follow_redirects=True,
        )
        try:
            tasks = [
                asyncio.create_task(
                    _process_one(
                        spec,
                        client=client,
                        download_client=download_client,
                        manifest=manifest,
                        output_dir=output_dir,
                        semaphore=semaphore,
                        options=options,
                        on_job_start=on_job_start,
                        on_job_done=on_job_done,
                    )
                )
                for spec in specs
            ]
            records = await asyncio.gather(*tasks)
        finally:
            await client.aclose()
            await download_client.aclose()

        for record in records:
            if record.status == STATUS_COMPLETED:
                summary.completed += 1
                summary.total_cost_usd += record.cost_usd or PRICE_PER_IMAGE_USD
            else:
                summary.failed += 1
        summary.records = list(records) + [
            manifest.jobs[path.name] for path in skipped if path.name in manifest.jobs
        ]
    finally:
        # -- 6. clean shutdown (always, even on error/Ctrl-C) ------------------
        if tunnel is not None:
            with contextlib.suppress(Exception):
                await tunnel.stop()
        server.stop()

    summary.duration_seconds = round(time.monotonic() - started, 2)
    manifest.save()
    logger.info(
        "batch %s finished: %d completed, %d failed, $%.4f spent",
        summary.batch_id,
        summary.completed,
        summary.failed,
        summary.total_cost_usd,
    )
    return summary


async def _process_one(
    spec: _JobSpec,
    *,
    client: runpod.RunPodClient,
    download_client: httpx.AsyncClient,
    manifest: Manifest,
    output_dir: Path,
    semaphore: asyncio.Semaphore,
    options: BatchOptions,
    on_job_start: Callable[[str], None] | None,
    on_job_done: Callable[[str, JobRecord], None] | None,
) -> JobRecord:
    """Run a single image-to-image job; never raises (failures are records)."""
    record = spec.record
    async with semaphore:
        if on_job_start:
            on_job_start(record.source_image)
        record.status = STATUS_RUNNING
        record.started_at = _utcnow()
        manifest.upsert(record)
        manifest.save()

        job_started = time.monotonic()
        try:
            logger.info("submitting %s to z-image-turbo", record.source_image)
            result = await client.generate(
                prompt=options.prompt,
                image_url=spec.image_url,
                size=options.size,
                strength=options.strength,
                seed=options.seed,
                output_format=options.output_format,
                enable_safety_checker=True,
            )
            record.runpod_request_id = result.job_id
            record.worker_id = result.worker_id
            record.delay_time_ms = result.delay_time_ms
            record.execution_time_ms = result.execution_time_ms

            data = await runpod.download_image(download_client, result.image_url)
            _validate_image_bytes(data)
            out_path = output_dir / spec.output_filename
            _atomic_write_bytes(out_path, data)

            record.cost_usd = (
                result.cost_usd if result.cost_usd is not None else PRICE_PER_IMAGE_USD
            )
            record.status = STATUS_COMPLETED
            logger.info(
                "%s -> %s ($%.4f)",
                record.source_image,
                spec.output_filename,
                record.cost_usd,
            )
        except Exception as exc:  # noqa: BLE001 — every failure becomes a record
            record.status = STATUS_FAILED
            record.error = runpod.sanitize_error(str(exc))[:500]
            logger.error("%s failed: %s", record.source_image, record.error)
        finally:
            record.attempts = 1
            record.duration_seconds = round(time.monotonic() - job_started, 2)
            record.finished_at = _utcnow()
            manifest.upsert(record)
            manifest.save()  # crash-safe: resume sees this immediately
            manifest.write_job_metadata(record, output_dir)
            if on_job_done:
                on_job_done(record.source_image, record)
        return record
