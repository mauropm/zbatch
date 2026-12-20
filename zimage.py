#!/usr/bin/env python3
"""zimage.py — batch image-to-image transformations via RunPod Z-Image Turbo.

Example::

    python zimage.py --input ./input --output ./output \\
        --prompt "convert to a watercolor painting" --count all

The CLI starts a localhost image server, exposes it through a free HTTPS
tunnel (Cloudflare quick tunnel by default; ``--tunnel ngrok`` for ngrok),
submits every selected image to RunPod's z-image-turbo endpoint, and
downloads the results into the output directory alongside a resumable batch
manifest.  See README.md for the full contract.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from zbatch import __version__
from zbatch.config import (
    DEFAULT_CONCURRENCY,
    DEFAULT_FORMAT,
    DEFAULT_RETRIES,
    DEFAULT_SEED,
    DEFAULT_SIZE,
    DEFAULT_STRENGTH,
    PRICE_PER_IMAGE_USD,
    ConfigError,
    load_secrets,
    validate_options,
)
from zbatch.logsetup import setup_logging
from zbatch.manifest import (
    MANIFEST_FILENAME,
    STATUS_COMPLETED,
    STATUS_FAILED,
    Manifest,
)
from zbatch.runner import BatchError, BatchOptions, BatchSummary, run_batch
from zbatch.selection import SelectionError, select_images

logger = logging.getLogger("zbatch.cli")

console = Console()
err_console = Console(stderr=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zimage.py",
        description=(
            "Batch image-to-image transformations using RunPod's hosted "
            "Z-Image Turbo Model API ($0.005/image). Reference images are "
            "served from a local authenticated server through a free HTTPS "
            "tunnel (Cloudflare quick tunnel by default); results and a "
            "resumable manifest are written to the output directory."
        ),
        epilog=(
            "Credentials: set RUNPOD_API_KEY in .env (see .env.example) or in "
            "the environment. cloudflared must be installed for the default "
            "tunnel (brew install cloudflared); --tunnel ngrok needs ngrok "
            "and NGROK_AUTHTOKEN."
        ),
    )
    parser.add_argument(
        "--input", required=True, type=Path,
        help="directory containing the reference images",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="directory for generated images, per-job metadata and the manifest",
    )
    parser.add_argument(
        "--prompt", required=True,
        help="natural-language transformation prompt",
    )
    parser.add_argument(
        "--count", default="all",
        help="'all' or a positive integer (default: all)",
    )
    parser.add_argument(
        "--files", default=None,
        help="comma-separated filenames to process (takes precedence over --count)",
    )
    parser.add_argument(
        "--strength", type=float, default=DEFAULT_STRENGTH,
        help=f"image-to-image strength, 0.0-1.0 (default: {DEFAULT_STRENGTH})",
    )
    parser.add_argument(
        "--size", default=DEFAULT_SIZE,
        help=f"output size, e.g. 1024*1024 (default: {DEFAULT_SIZE})",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"seed for reproducibility, -1 = random (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--format", dest="output_format", default=DEFAULT_FORMAT,
        choices=("png", "jpeg", "webp"),
        help=f"generated image format (default: {DEFAULT_FORMAT})",
    )
    parser.add_argument(
        "--concurrency", type=int, default=DEFAULT_CONCURRENCY,
        help=f"parallel RunPod requests (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--retries", type=int, default=DEFAULT_RETRIES,
        help=f"retries per failed request with exponential backoff (default: {DEFAULT_RETRIES})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="show the plan (selection, parameters, estimated cost) without "
             "starting servers or calling RunPod",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="continue an interrupted batch: skip images whose output already exists",
    )
    parser.add_argument(
        "--tunnel", default="cloudflare", choices=("cloudflare", "ngrok"),
        help="tunnel provider exposing the image server (default: cloudflare — "
             "free quick tunnel, no account needed; ngrok requires NGROK_AUTHTOKEN)",
    )
    parser.add_argument(
        "--port", type=int, default=0,
        help="local image server port (default: auto-select a free port)",
    )
    parser.add_argument(
        "--env-file", type=Path, default=None,
        help="path to a .env file (default: ./.env, else the project .env)",
    )
    parser.add_argument(
        "--request-timeout", type=float, default=180.0,
        help="HTTP timeout per RunPod request, seconds (default: 180)",
    )
    parser.add_argument(
        "--job-timeout", type=float, default=600.0,
        help="total time budget per generation job, seconds (default: 600)",
    )
    parser.add_argument(
        "--version", action="version", version=f"zbatch {__version__}",
    )
    return parser


def _count_resume_skips(options: BatchOptions, selected: list[Path]) -> int:
    """How many selected images --resume would skip (informational)."""
    if not options.resume:
        return 0
    manifest = Manifest.load(options.output_dir / MANIFEST_FILENAME)
    if manifest is None:
        return 0
    completed = manifest.completed_outputs(options.output_dir)
    return sum(1 for path in selected if path.name in completed)


def print_plan(options: BatchOptions, selected: list[Path]) -> None:
    skips = _count_resume_skips(options, selected)
    to_run = len(selected) - skips
    console.print()
    console.print("[bold]zbatch[/] — RunPod Z-Image Turbo batch (dry run)")
    console.print(f"  input       : {options.input_dir}")
    console.print(f"  output      : {options.output_dir}")
    console.print(f"  prompt      : {options.prompt}")
    console.print(
        f"  parameters  : size={options.size} strength={options.strength} "
        f"seed={options.seed} format={options.output_format} "
        f"safety_checker=on concurrency={options.concurrency} "
        f"retries={options.retries}"
    )
    console.print(f"  images      : {len(selected)} selected")
    for path in selected:
        console.print(f"    - {path.name}")
    if skips:
        console.print(
            f"  [yellow]resume: {skips} already-completed image(s) will be "
            f"skipped; {to_run} job(s) would run[/]"
        )
    console.print(
        f"  estimated   : {len(selected)} × ${PRICE_PER_IMAGE_USD:.3f} = "
        f"[bold]${len(selected) * PRICE_PER_IMAGE_USD:.4f}[/bold] "
        "(actual per-job cost is recorded in the manifest)"
    )
    console.print()


def render_summary(summary: BatchSummary, output_dir: Path) -> None:
    table = Table(
        title=f"Batch {summary.batch_id[:8]} — results",
        box=box.SIMPLE_HEAVY,
        header_style="bold",
    )
    table.add_column("Source", overflow="fold")
    table.add_column("Status")
    table.add_column("Output")
    table.add_column("Cost", justify="right")
    table.add_column("Duration", justify="right")
    table.add_column("RunPod job", overflow="fold")

    for record in summary.records:
        if record.status == STATUS_COMPLETED:
            status = "[green]completed[/]"
        elif record.status == STATUS_FAILED:
            status = "[red]failed[/]"
        else:
            status = f"[yellow]{record.status}[/]"
        table.add_row(
            record.source_image,
            status,
            record.output_filename or "-",
            f"${record.cost_usd:.4f}" if record.cost_usd is not None else "—",
            f"{record.duration_seconds:.1f}s"
            if record.duration_seconds is not None
            else "—",
            record.runpod_request_id or "—",
        )
    console.print()
    console.print(table)

    failed_records = [r for r in summary.records if r.status == STATUS_FAILED]
    if failed_records:
        console.print("[bold red]Failed jobs:[/]")
        for record in failed_records:
            console.print(f"  [red]✗[/] {record.source_image}: {record.error}")

    console.print()
    console.print(
        f"[bold]{summary.completed}[/] completed, "
        f"[bold red]{summary.failed}[/] failed, "
        f"{summary.skipped_resumed} skipped (resume), "
        f"[bold]${summary.total_cost_usd:.4f}[/] spent "
        f"(estimate was ${summary.estimated_cost_usd:.4f}) in "
        f"{summary.duration_seconds:.1f}s"
    )
    console.print(f"Manifest: {output_dir / MANIFEST_FILENAME}")


def _run_with_progress(options: BatchOptions, total_jobs: int) -> BatchSummary:
    """Run the batch under a Rich progress bar."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("z-image jobs", total=total_jobs)

        def on_job_done(name: str, record: object) -> None:
            progress.advance(task)

        return asyncio.run(
            run_batch(options, on_job_done=on_job_done)
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        validate_options(
            strength=args.strength,
            size=args.size,
            seed=args.seed,
            output_format=args.output_format,
            concurrency=args.concurrency,
            retries=args.retries,
        )
    except ConfigError as exc:
        err_console.print(f"[red]error:[/] {exc}")
        return 2

    options = BatchOptions(
        input_dir=args.input.expanduser().resolve(),
        output_dir=args.output.expanduser().resolve(),
        prompt=args.prompt,
        count=args.count,
        files=args.files,
        strength=args.strength,
        size=args.size,
        seed=args.seed,
        output_format=args.output_format,
        concurrency=args.concurrency,
        retries=args.retries,
        resume=args.resume,
        port=args.port,
        tunnel_provider=args.tunnel,
        request_timeout=args.request_timeout,
        job_timeout=args.job_timeout,
        env_file=args.env_file.expanduser().resolve() if args.env_file else None,
    )

    try:
        selected = select_images(options.input_dir, options.count, options.files)
    except SelectionError as exc:
        err_console.print(f"[red]error:[/] {exc}")
        return 2

    if args.dry_run:
        print_plan(options, selected)
        return 0

    # Load credentials early so the redaction filter can register their exact
    # values (defense in depth: even an accidental secret in a log message or
    # traceback is scrubbed).  run_batch loads them again; this is idempotent.
    try:
        credentials = load_secrets(options.env_file)
    except ConfigError as exc:
        err_console.print(f"[red]error:[/] {exc}")
        return 1

    setup_logging(
        log_file=options.output_dir / "zbatch.log",
        secrets=[credentials.runpod_api_key, credentials.ngrok_authtoken or ""],
    )

    try:
        summary = _run_with_progress(options, total_jobs=len(selected))
    except KeyboardInterrupt:
        err_console.print(
            "\n[yellow]interrupted — completed jobs are saved; "
            "re-run with --resume to continue[/]"
        )
        return 130
    except (BatchError, SelectionError, ConfigError) as exc:
        err_console.print(f"[red]error:[/] {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.exception("unexpected failure: %s", exc)
        err_console.print(f"[red]unexpected error:[/] {exc}")
        return 1

    render_summary(summary, options.output_dir)
    if summary.failed:
        return 1
    return 0 if summary.all_succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
