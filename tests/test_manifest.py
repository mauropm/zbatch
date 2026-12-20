"""Manifest persistence, atomicity and resume semantics."""

from __future__ import annotations

import json

from zbatch.manifest import (
    MANIFEST_FILENAME,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_RUNNING,
    JobRecord,
    Manifest,
)


def make_record(name: str = "img-01.png", status: str = STATUS_COMPLETED, output: str = "img-01_zimage.png") -> JobRecord:
    return JobRecord(
        source_image=name,
        status=status,
        job_id="local-1",
        runpod_request_id="sync-1",
        worker_id="w-1",
        prompt="paint it",
        params={"size": "1024*1024"},
        output_filename=output,
        duration_seconds=1.5,
        cost_usd=0.005,
        delay_time_ms=10,
        execution_time_ms=100,
        attempts=1,
    )


def test_save_load_roundtrip(tmp_path):
    path = tmp_path / MANIFEST_FILENAME
    manifest = Manifest(path=path, input_dir="/in", output_dir=str(tmp_path), prompt="paint it")
    manifest.upsert(make_record())
    manifest.save()

    loaded = Manifest.load(path)
    assert loaded is not None
    assert loaded.batch_id == manifest.batch_id
    assert loaded.prompt == "paint it"
    job = loaded.jobs["img-01.png"]
    assert job.status == STATUS_COMPLETED
    assert job.runpod_request_id == "sync-1"
    assert job.cost_usd == 0.005


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path):
    path = tmp_path / MANIFEST_FILENAME
    manifest = Manifest(path=path)
    manifest.upsert(make_record())
    manifest.save()
    leftovers = [p for p in tmp_path.iterdir() if p.name != MANIFEST_FILENAME]
    assert leftovers == []
    # the written file is valid JSON with totals
    data = json.loads(path.read_text())
    assert data["totals"]["completed"] == 1
    assert data["totals"]["cost_usd"] == 0.005


def test_load_missing_returns_none(tmp_path):
    assert Manifest.load(tmp_path / "nope.json") is None


def test_load_corrupt_returns_none(tmp_path):
    path = tmp_path / MANIFEST_FILENAME
    path.write_text("{not json")
    assert Manifest.load(path) is None


def test_load_wrong_version_returns_none(tmp_path):
    path = tmp_path / MANIFEST_FILENAME
    path.write_text(json.dumps({"manifest_version": 999, "jobs": {}}))
    assert Manifest.load(path) is None


def test_completed_outputs_requires_existing_file(tmp_path, png_bytes):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "img-01_zimage.png").write_bytes(png_bytes)

    manifest = Manifest(path=output_dir / MANIFEST_FILENAME)
    manifest.upsert(make_record("img-01.png", STATUS_COMPLETED, "img-01_zimage.png"))
    manifest.upsert(make_record("img-02.png", STATUS_COMPLETED, "img-02_zimage.png"))  # file missing
    manifest.upsert(make_record("img-03.png", STATUS_FAILED, None))
    manifest.upsert(make_record("img-04.png", STATUS_RUNNING, None))

    assert manifest.completed_outputs(output_dir) == {"img-01.png"}


def test_write_job_metadata(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    manifest = Manifest(path=output_dir / MANIFEST_FILENAME)
    record = make_record()
    meta_path = manifest.write_job_metadata(record, output_dir)
    assert meta_path.name == "img-01_zimage.json"
    data = json.loads(meta_path.read_text())
    assert data["source_image"] == "img-01.png"
    assert data["runpod_request_id"] == "sync-1"


def test_record_from_dict_ignores_unknown_fields():
    record = JobRecord.from_dict({"source_image": "a.png", "bogus_field": 1, "status": "failed"})
    assert record.source_image == "a.png"
    assert record.status == "failed"


def test_manifest_never_stores_source_url_with_token(tmp_path):
    """The tokenised source URL must not leak into the manifest."""
    path = tmp_path / MANIFEST_FILENAME
    manifest = Manifest(path=path)
    record = make_record()
    manifest.upsert(record)
    manifest.save()
    text = path.read_text()
    assert "token=" not in text
    assert "http://127.0.0.1" not in text


# -- reconstruction from per-job metadata (ZB-06) -----------------------------------


def test_reconstruct_completed_jobs(tmp_path, png_bytes):
    from zbatch.manifest import reconstruct_completed_jobs

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    selected = [input_dir / f"img-0{i}.png" for i in (1, 2, 3)]

    base_meta = {
        "status": "completed",
        "prompt": "paint it",
        "params": {"size": "1024*1024"},
        "runpod_request_id": "sync-1",
        "cost_usd": 0.005,
    }

    # img-01: complete, matching — must be reconstructed
    (output_dir / "img-01_zimage.png").write_bytes(png_bytes)
    (output_dir / "img-01_zimage.json").write_text(
        json.dumps({**base_meta, "source_image": "img-01.png",
                    "output_filename": "img-01_zimage.png"})
    )
    # img-02: metadata completed but output file missing — must NOT count
    (output_dir / "img-02_zimage.json").write_text(
        json.dumps({**base_meta, "source_image": "img-02.png",
                    "output_filename": "img-02_zimage.png"})
    )
    # img-03: output exists but params differ — must NOT count
    (output_dir / "img-03_zimage.png").write_bytes(png_bytes)
    (output_dir / "img-03_zimage.json").write_text(
        json.dumps({**base_meta, "source_image": "img-03.png",
                    "params": {"size": "512*512"},
                    "output_filename": "img-03_zimage.png"})
    )
    # img-04: no metadata at all — must NOT count
    (output_dir / "img-04_zimage.png").write_bytes(png_bytes)

    reconstructed = reconstruct_completed_jobs(
        output_dir,
        selected + [input_dir / "img-04.png"],
        "paint it",
        {"size": "1024*1024"},
    )
    assert set(reconstructed) == {"img-01.png"}
    assert reconstructed["img-01.png"].runpod_request_id == "sync-1"
    assert reconstructed["img-01.png"].output_filename == "img-01_zimage.png"


def test_reconstruct_ignores_corrupt_metadata(tmp_path, png_bytes):
    from zbatch.manifest import reconstruct_completed_jobs

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "img-01_zimage.png").write_bytes(png_bytes)
    (output_dir / "img-01_zimage.json").write_text("{corrupt json!")

    reconstructed = reconstruct_completed_jobs(
        output_dir, [tmp_path / "input" / "img-01.png"], "p", {}
    )
    assert reconstructed == {}
