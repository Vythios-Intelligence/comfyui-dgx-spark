"""Inbox claim, invalid jobs, a repeated run, and a worker restart."""

from __future__ import annotations

import json
from pathlib import Path

from labeler_worker import RESTART_REASON, claim_next, process_job, recover
from lib.workbench_run import video_id_of, workbench_run_id


def _job(root: Path, job_id: str, *, classes=("person",), floor=0.3, force=False, created="2026-01-01T00:00:00Z", video=b"clip"):
    job_dir = root / "inbox" / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "video.mp4").write_bytes(video)
    video_id = video_id_of(job_dir / "video.mp4")
    (job_dir / "job.json").write_text(
        json.dumps(
            {
                "schema": "vythios-comfy/label-job@1",
                "video_id": video_id,
                "video_name": "clip.mp4",
                "classes": list(classes),
                "floor": floor,
                "force": force,
                "requested_by": "test",
                "created_at": created,
            }
        ),
        encoding="utf-8",
    )
    return job_dir, video_id


def test_claim_renames_the_oldest_job(tmp_path: Path):
    root = tmp_path / "jobs"
    _job(root, "newer", created="2026-01-02T00:00:00Z")
    _job(root, "older", created="2026-01-01T00:00:00Z")
    claimed = claim_next(root)
    assert claimed is not None
    assert claimed.name == "older"
    assert claimed.parent == root / "running"
    assert (root / "inbox" / "newer").is_dir()
    assert not (root / "inbox" / "older").exists()


def test_invalid_job_is_failed_without_labeling(tmp_path: Path):
    root = tmp_path / "jobs"
    job_dir, _video_id = _job(root, "bad", classes=[])
    claimed = claim_next(root)
    calls = []

    def label_fn(*_args, **_kwargs):
        calls.append(1)

    dest = process_job(claimed, root=root, runs=tmp_path / "runs", label_fn=label_fn)
    assert calls == []
    assert dest.parent == root / "failed"
    status = json.loads((dest / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "error"
    assert "classes" in status["error"]
    assert job_dir.name == "bad"


def test_a_finished_run_is_not_labeled_again_without_force(tmp_path: Path):
    root = tmp_path / "jobs"
    runs = tmp_path / "runs"
    job_dir, video_id = _job(root, "again", force=False)
    run_id = workbench_run_id(video_id, ["person"], 0.3)
    runs.mkdir()
    (runs / f"{run_id}.json").write_text("{}\n", encoding="utf-8")
    claimed = claim_next(root)
    calls = []

    dest = process_job(
        claimed,
        root=root,
        runs=runs,
        label_fn=lambda *_args, **_kwargs: calls.append(1),
    )
    assert calls == []
    assert dest.parent == root / "done"
    assert not (dest / "video.mp4").exists()
    status = json.loads((dest / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done"
    assert status["run_id"] == run_id
    assert job_dir.name == "again"


def test_force_calls_the_labeler(tmp_path: Path):
    root = tmp_path / "jobs"
    runs = tmp_path / "runs"
    _job_dir, video_id = _job(root, "redo", force=True)
    run_id = workbench_run_id(video_id, ["person"], 0.3)
    runs.mkdir()
    (runs / f"{run_id}.json").write_text("{}\n", encoding="utf-8")
    claimed = claim_next(root)
    calls = []

    def label_fn(*_args, **kwargs):
        calls.append(kwargs["floor"])

    dest = process_job(
        claimed,
        root=root,
        runs=runs,
        label_fn=label_fn,
        seconds_fn=lambda _path: 5,
    )
    assert calls == [0.3]
    assert dest.parent == root / "done"


def test_a_running_job_is_failed_when_the_worker_restarts(tmp_path: Path):
    root = tmp_path / "jobs"
    hanging = root / "running" / "half"
    hanging.mkdir(parents=True)
    (hanging / "video.mp4").write_bytes(b"partial")
    (hanging / "status.json").write_text('{"state":"running"}\n', encoding="utf-8")
    moved = recover(root)
    assert len(moved) == 1
    assert moved[0].parent == root / "failed"
    status = json.loads((moved[0] / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "error"
    assert status["error"] == RESTART_REASON
    assert not (root / "running" / "half").exists()
