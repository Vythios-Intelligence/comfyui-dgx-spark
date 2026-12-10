"""Write the run Anotar already opens.

One row is ``[class_id, score, x1, y1, x2, y2, track_id]``. The score on a
frame is the score of the last keyframe of that track, which is what
``tracks.jsonl`` stores for every frame of a chunk. Every decoded frame is
listed, including frames with no boxes. A track seen on one keyframe keeps
its id. This writer does not emit track id -1.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

PIPELINE = "comfy-sam31-sahi"
MODEL_STEM = "sam31-sahi"
_SAFE = re.compile(r"[^A-Za-z0-9._@-]")


def video_id_of(path: Path) -> str:
    """First 16 hex of the file sha256. That is the workbench video id."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def model_id_for(classes: list[str], floor: float) -> str:
    names = ".".join(sorted(str(name) for name in classes))
    raw = f"{MODEL_STEM}@{names}@f{float(floor):.2f}"
    return _SAFE.sub("-", raw)


def workbench_run_id(video_id: str, classes: list[str], floor: float) -> str:
    raw = f"{model_id_for(classes, floor)}__{PIPELINE}__i0__{video_id}"
    return _SAFE.sub("-", raw)


def check_annotate_run(record: dict, *, floor: float) -> list[str]:
    """Reject a run that Anotar could not show. Nothing is published on failure."""
    errors: list[str] = []
    frames = record.get("frames") or []
    classes = list((record.get("model") or {}).get("classes") or [])
    width = int(record["width"])
    height = int(record["height"])
    indexes = [int(frame["f"]) for frame in frames]
    if indexes != list(range(len(frames))):
        errors.append("frames are not one per decoded frame, consecutive from 0")
    for frame in frames:
        seen: set[int] = set()
        for row in frame.get("d") or []:
            if len(row) != 7:
                errors.append(f"frame {frame.get('f')} has a row that is not 7 values")
                continue
            class_id, score, x1, y1, x2, y2, track_id = row
            class_id = int(class_id)
            track_id = int(track_id)
            score = float(score)
            x1, y1, x2, y2 = (float(value) for value in (x1, y1, x2, y2))
            if class_id < 0 or class_id >= len(classes):
                errors.append(f"class id {class_id} is not in classes")
            if score < float(floor) - 1e-6 or score > 1.0 + 1e-6:
                errors.append(f"score {score} is outside {floor}..1")
            if x2 <= x1 or y2 <= y1:
                errors.append("a box has no positive width and height")
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                errors.append("a box is outside the frame")
            if track_id < 1:
                errors.append(f"track id {track_id} is not 1 or greater")
            elif track_id in seen:
                errors.append(f"track id {track_id} repeats in one frame")
            else:
                seen.add(track_id)
    return errors


def _publish(path: Path, text: str) -> None:
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _hits_by_video(jsonl: Path) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    if not jsonl.is_file():
        return found
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found.setdefault(str(row["video"]), []).append(row)
    return found


def write_workbench_runs(
    run_dir: Path,
    videos: list[Path],
    *,
    floor: float,
    dest: Path,
) -> list[Path]:
    """One Annotate run per clip, under ``dest``."""
    frames_doc = json.loads((Path(run_dir) / "frames.json").read_text(encoding="utf-8"))
    classes = [
        line
        for line in (Path(run_dir) / "yolo" / "classes.txt").read_text(encoding="utf-8").splitlines()
        if line
    ]
    name_to_id = {name: index for index, name in enumerate(classes)}
    hits = _hits_by_video(Path(run_dir) / "yolo" / "tracks.jsonl")
    by_stem = {Path(path).stem: Path(path) for path in videos}
    written: list[Path] = []
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for video in frames_doc.get("videos") or []:
        name = str(video["name"])
        source = by_stem.get(name)
        if source is None or not source.is_file():
            raise SystemExit(f"no source video for {name}")
        video_id = video_id_of(source)
        run_id = workbench_run_id(video_id, classes, floor)
        model_id = model_id_for(classes, floor)
        by_frame: dict[int, list[list]] = {}
        for hit in hits.get(name, []):
            class_name = str(hit["class"])
            if class_name not in name_to_id:
                raise SystemExit(f"track class {class_name} is not in classes.txt")
            track_id = int(hit["track_id"])
            if track_id < 0:
                raise SystemExit("workbench export does not write loose boxes")
            x, y, w, h = (float(value) for value in hit["bbox"])
            by_frame.setdefault(int(hit["frame_index"]), []).append(
                [
                    name_to_id[class_name],
                    float(hit["score"]),
                    x,
                    y,
                    x + w,
                    y + h,
                    track_id,
                ]
            )
        frames = []
        for frame in video.get("frames") or []:
            index = int(frame["index"])
            rows = by_frame.get(index, [])
            rows.sort(key=lambda item: -item[1])
            frames.append({"f": index, "d": rows})
        record = {
            "run_id": run_id,
            "status": "done",
            "video": {"id": video_id, "name": source.name, "path": str(source)},
            "model": {
                "id": model_id,
                "label": "SAM 3.1 SAHI",
                "classes": list(classes),
            },
            "pipeline": PIPELINE,
            "interval": 0,
            "threshold": float(floor),
            "width": int(video["width"]),
            "height": int(video["height"]),
            "fps": float(video["fps"]),
            "frames": frames,
        }
        summary = {
            "run_id": run_id,
            "video_id": video_id,
            "status": "done",
            "pipeline": PIPELINE,
            "interval": 0,
            "error": "",
            "model": {"id": model_id, "label": "SAM 3.1 SAHI"},
            "frame_count": len(frames),
            "threshold": float(floor),
            "classes": list(classes),
        }
        errors = check_annotate_run(record, floor=floor)
        if errors:
            raise SystemExit("run check failed: " + "; ".join(errors[:8]))
        target = dest / f"{run_id}.json"
        _publish(target, json.dumps(record) + "\n")
        _publish(target.with_name(f"{run_id}.summary.json"), json.dumps(summary) + "\n")
        written.append(target)
    return written
