"""Take one labeling job at a time from the shared inbox.

A job arrives as ``jobs/inbox/<job_id>/`` with ``job.json`` and ``video.mp4``.
Claiming it is a rename into ``jobs/running``. On startup a leftover running
job is failed and is not retried.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib.video_frames import assert_clip_duration  # noqa: E402
from lib.workbench_run import video_id_of, workbench_run_id  # noqa: E402
from video_label import FLOOR_MAX, FLOOR_MIN, data_root, label_video  # noqa: E402

SCHEMA = "vythios-comfy/label-job@1"
RESTART_REASON = "el worker se reinició"
POLL_SECONDS = 2


def jobs_root() -> Path:
    raw = os.environ.get("VYTHIOS_COMFY_JOBS")
    if raw:
        return Path(raw)
    return data_root() / "jobs"


def runs_dir() -> Path:
    raw = os.environ.get("VYTHIOS_SHARED_RUNS")
    if raw:
        return Path(raw)
    return data_root() / "output" / "workbench_runs"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(job_dir: Path, payload: dict) -> None:
    path = job_dir / "status.json"
    tmp = job_dir / ".tmp-status.json"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_job(job_dir: Path) -> dict:
    path = job_dir / "job.json"
    if not path.is_file():
        raise SystemExit("job.json is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"job.json is not JSON: {exc}") from exc
    if payload.get("schema") != SCHEMA:
        raise SystemExit(f"job schema must be {SCHEMA}")
    classes = payload.get("classes")
    if not isinstance(classes, list) or not classes:
        raise SystemExit("classes must not be empty")
    if not all(isinstance(name, str) and name.strip() for name in classes):
        raise SystemExit("classes must be non-empty strings")
    try:
        floor = float(payload.get("floor"))
    except (TypeError, ValueError) as exc:
        raise SystemExit("floor is missing") from exc
    if not FLOOR_MIN <= floor <= FLOOR_MAX:
        raise SystemExit(f"floor must be between {FLOOR_MIN} and {FLOOR_MAX}")
    video_id = str(payload.get("video_id") or "")
    if not video_id:
        raise SystemExit("video_id is missing")
    payload["classes"] = [name.strip() for name in classes]
    payload["floor"] = floor
    payload["video_id"] = video_id
    payload["force"] = bool(payload.get("force"))
    return payload


def _clip_seconds(path: Path) -> float:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base is not None:
            return float(stream.duration * stream.time_base)
        rate = float(stream.average_rate or 0)
        frames = int(stream.frames or 0)
        if rate > 0 and frames > 0:
            return frames / rate
    raise SystemExit("could not read the clip duration")


def recover(root: Path) -> list[Path]:
    """Fail jobs left in running/ by a worker that died. They are not retried."""
    running = root / "running"
    failed = root / "failed"
    failed.mkdir(parents=True, exist_ok=True)
    moved: list[Path] = []
    if not running.is_dir():
        return moved
    for path in sorted(running.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        dest = failed / path.name
        if dest.exists():
            dest = failed / f"{path.name}-restart"
        path.rename(dest)
        write_status(
            dest,
            {
                "state": "error",
                "phase": None,
                "keyframes_done": 0,
                "keyframes_total": 0,
                "run_id": None,
                "error": RESTART_REASON,
                "started_at": None,
                "finished_at": _now(),
            },
        )
        moved.append(dest)
    return moved


def claim_next(root: Path) -> Path | None:
    inbox = root / "inbox"
    running = root / "running"
    running.mkdir(parents=True, exist_ok=True)
    if not inbox.is_dir():
        return None
    ranked = []
    for path in inbox.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        created = ""
        job_path = path / "job.json"
        if job_path.is_file():
            try:
                created = str(json.loads(job_path.read_text(encoding="utf-8")).get("created_at") or "")
            except json.JSONDecodeError:
                created = ""
        ranked.append((created, path.stat().st_mtime, path.name, path))
    for _created, _mtime, name, path in sorted(ranked):
        dest = running / name
        try:
            path.rename(dest)
        except OSError:
            continue
        return dest
    return None


def _finish(root: Path, job_dir: Path, status: dict, *, delete_video: bool) -> Path:
    status["finished_at"] = status.get("finished_at") or _now()
    write_status(job_dir, status)
    if delete_video:
        video = job_dir / "video.mp4"
        if video.is_file():
            video.unlink()
    bucket = root / ("done" if status["state"] == "done" else "failed")
    bucket.mkdir(parents=True, exist_ok=True)
    dest = bucket / job_dir.name
    if dest.exists():
        dest = bucket / f"{job_dir.name}-{int(time.time())}"
    job_dir.rename(dest)
    return dest


def process_job(
    job_dir: Path,
    *,
    root: Path,
    runs: Path,
    label_fn=label_video,
    seconds_fn=_clip_seconds,
    min_seconds: float = 2,
    max_seconds: float = 30,
) -> Path:
    started = _now()
    status = {
        "state": "running",
        "phase": "detect",
        "keyframes_done": 0,
        "keyframes_total": 0,
        "run_id": None,
        "error": None,
        "started_at": started,
        "finished_at": None,
    }
    try:
        payload = _read_job(job_dir)
        run_id = workbench_run_id(payload["video_id"], payload["classes"], payload["floor"])
        status["run_id"] = run_id
        write_status(job_dir, status)
        published = runs / f"{run_id}.json"
        if published.is_file() and not payload["force"]:
            status["state"] = "done"
            status["phase"] = "export"
            return _finish(root, job_dir, status, delete_video=True)
        video = job_dir / "video.mp4"
        if not video.is_file():
            raise SystemExit("video.mp4 is missing")
        hashed = video_id_of(video)
        if hashed != payload["video_id"]:
            raise SystemExit(f"video_id {payload['video_id']} does not match the file ({hashed})")
        seconds = seconds_fn(video)
        assert_clip_duration(seconds, minimum=min_seconds, maximum=max_seconds)
        base = data_root()

        def on_progress(phase: str, done: int, total: int) -> None:
            status["phase"] = phase
            status["keyframes_done"] = int(done)
            status["keyframes_total"] = int(total)
            write_status(job_dir, status)

        label_fn(
            video,
            classes=payload["classes"],
            floor=payload["floor"],
            out_root=base / "output" / "synth_runs",
            workbench_out=runs,
            comfy_input=base / "input",
            comfy_output=base / "output",
            on_progress=on_progress,
            run_id=job_dir.name,
            root=base,
        )
        if not published.is_file():
            raise SystemExit(f"run was not published: {run_id}")
        status["state"] = "done"
        status["phase"] = "export"
        return _finish(root, job_dir, status, delete_video=True)
    except (Exception, SystemExit) as exc:  # a failed job must land in failed/
        status["state"] = "error"
        status["error"] = str(exc)
        return _finish(root, job_dir, status, delete_video=False)


def serve(root: Path | None = None, runs: Path | None = None) -> None:
    root = root or jobs_root()
    runs = runs or runs_dir()
    for name in ("inbox", "running", "done", "failed"):
        (root / name).mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    recover(root)
    while True:
        job = claim_next(root)
        if job is None:
            time.sleep(POLL_SECONDS)
            continue
        process_job(job, root=root, runs=runs)


if __name__ == "__main__":
    serve()
