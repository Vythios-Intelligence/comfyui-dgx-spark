"""Label one clip with SAM 3.1 and publish the Annotate run.

The service writes frames.json, classes.txt, tracks.jsonl, and the run JSON.
It does not write a training COCO.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from comfy_api import api, run_prompt  # noqa: E402
from lib.label_policy import load_label_policy, resolve_labeling, resolved_to_dict  # noqa: E402
from lib.synonyms import load_bridge_packs  # noqa: E402
from lib.video_frames import (  # noqa: E402
    assert_clip_duration,
    clip_duration_s,
    decode_video,
    keyframe_every_for,
)
from lib.workbench_run import write_workbench_runs  # noqa: E402
from sam31_track_comfy import assert_track_ready, discard_decoded_frames, run_video_job  # noqa: E402
from sam3_annotate_comfy import ontology_class_list  # noqa: E402

POLICY = HERE / "policies" / "video_person_sam31_sahi.json"
FLOOR_MIN = 0.05
FLOOR_MAX = 0.95


def data_root() -> Path:
    return Path(os.environ.get("COMFY_DATA_ROOT", "/srv/vythios/shared/comfy"))


def _require_under(path: Path, root: Path, what: str) -> Path:
    resolved = path.resolve()
    base = root.resolve()
    if resolved != base and base not in resolved.parents:
        raise SystemExit(f"{what} must stay under {base}")
    return resolved


def ontology_from_classes(classes: list[str]) -> dict:
    return {
        "info": {"description": "ad-hoc SAM3 label ontology"},
        "licenses": [],
        "categories": [
            {"id": index, "name": name, "supercategory": "object"}
            for index, name in enumerate(classes, start=1)
        ],
    }


def apply_floor(resolved, floor: float):
    if not FLOOR_MIN <= float(floor) <= FLOOR_MAX:
        raise SystemExit(f"floor must be between {FLOOR_MIN} and {FLOOR_MAX}")
    classes = {
        name: replace(rule, detect_confidence=float(floor), keep_confidence=float(floor))
        for name, rule in resolved.classes.items()
    }
    return replace(resolved, classes=classes)


def label_video(
    video: Path,
    *,
    classes: list[str],
    floor: float,
    out_root: Path,
    workbench_out: Path,
    comfy_input: Path,
    comfy_output: Path,
    on_progress=None,
    run_id: str | None = None,
    policy_path: Path | None = None,
    min_seconds: float = 2,
    max_seconds: float = 30,
    keyframe_seconds: float = 2.0,
    keyframe_every: int | None = None,
    fps: float = 0,
    stitch_iou: float = 0.5,
    track_detect_interval: int = 0,
    track_mode: str = "grouped:9",
    sam3_confidence: float = 0.15,
    sam3_max_detections: int = -1,
    root: Path | None = None,
) -> list[Path]:
    """Label ``video`` and publish the run under ``workbench_out``."""
    root = Path(root) if root is not None else data_root()
    video = _require_under(Path(video), root, "video")
    out_root = _require_under(Path(out_root), root, "out-root")
    workbench_out = _require_under(Path(workbench_out), root, "workbench-out")
    comfy_input = _require_under(Path(comfy_input), root, "comfy-input")
    comfy_output = _require_under(Path(comfy_output), root, "comfy-output")
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")
    names = [str(name).strip() for name in classes if str(name).strip()]
    if not names:
        raise SystemExit("classes must not be empty")
    if min_seconds < 0 or max_seconds < min_seconds:
        raise SystemExit("duration bounds are inverted")
    if keyframe_seconds <= 0:
        raise SystemExit("keyframe-seconds must be positive")
    if keyframe_every is not None and int(keyframe_every) < 1:
        raise SystemExit("keyframe-every must be >= 1")
    if fps < 0:
        raise SystemExit("fps must be 0 (native) or a positive rate")

    source_coco = ontology_from_classes(names)
    pack = load_bridge_packs(None)
    policy = load_label_policy(policy_path or POLICY)
    class_names = ontology_class_list(source_coco, pack)
    resolved = resolve_labeling(
        policy,
        class_names=class_names,
        detector="sam31",
        use_sahi=True,
        confidence=float(sam3_confidence),
        max_detections=int(sam3_max_detections),
        slice_size=512,
        overlap=0.2,
        match_threshold=0.5,
        include_full=False,
        explicit=set(),
    )
    if resolved.sahi_mode != "always":
        raise SystemExit("video keyframes are always sliced")
    resolved = apply_floor(resolved, float(floor))
    from lib.track_stitch import track_group_size

    try:
        track_group_size(str(track_mode))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    job_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / job_id
    images_dir = run_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ontology.json").write_text(
        json.dumps(source_coco, indent=2) + "\n", encoding="utf-8"
    )
    decoded = decode_video(video, images_dir, fps=None if fps == 0 else fps)
    seconds = clip_duration_s(len(decoded.frames), decoded.fps)
    try:
        assert_clip_duration(seconds, minimum=float(min_seconds), maximum=float(max_seconds))
    except SystemExit as exc:
        raise SystemExit(f"{decoded.name}: {exc}") from exc
    every = (
        int(keyframe_every)
        if keyframe_every is not None
        else keyframe_every_for(decoded.fps, float(keyframe_seconds))
    )
    info = api("/object_info")
    assert_track_ready(info)
    if on_progress is not None:
        on_progress("detect", 0, 0)
    started = datetime.now(timezone.utc).isoformat()
    meta = {
        "mode": "video",
        "labeler": "comfyui_sam31_sahi_track",
        "videos": [str(video)],
        "classes": names,
        "label_policy": {"path": policy.path, "sha256": policy.sha256},
        "fps": decoded.fps,
        "fps_source": decoded.source_fps,
        "keyframe_every": every,
        "floor": float(floor),
        "track_mode": track_mode,
        "started": started,
        "resolved": resolved_to_dict(resolved),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    stats = run_video_job(
        [decoded],
        run_dir=run_dir,
        source_coco=source_coco,
        resolved=resolved,
        pack=pack,
        allow_identity=True,
        complete_absence=False,
        keyframe_every={decoded.name: every},
        stitch_iou=float(stitch_iou),
        track_detect_interval=int(track_detect_interval),
        redetect_text=class_names[0] if int(track_detect_interval) > 0 else None,
        comfy_input=comfy_input,
        comfy_output=comfy_output,
        object_info=info,
        run_prompt=run_prompt,
        confidence=float(sam3_confidence),
        max_detections=int(sam3_max_detections),
        run_id=job_id,
        track_mode=track_mode,
        on_progress=on_progress,
    )
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    meta["n_frames"] = stats["n_frames"]
    meta["n_tracks"] = stats["n_tracks"]
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if on_progress is not None:
        on_progress("export", stats["n_frames"], stats["n_frames"])
    written = write_workbench_runs(
        run_dir,
        [video],
        floor=float(floor),
        dest=workbench_out,
    )
    discard_decoded_frames(run_dir)
    return written


def main(argv: list[str] | None = None) -> int:
    root = data_root()
    parser = argparse.ArgumentParser(description="Label one clip and publish an Annotate run")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--classes", required=True, help="Comma-separated class names")
    parser.add_argument("--floor", type=float, default=0.3)
    parser.add_argument("--out-root", type=Path, default=root / "output" / "synth_runs")
    parser.add_argument("--workbench-out", type=Path, default=root / "output" / "workbench_runs")
    parser.add_argument("--comfy-input", type=Path, default=root / "input")
    parser.add_argument("--comfy-output", type=Path, default=root / "output")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--label-policy", type=Path, default=POLICY)
    parser.add_argument("--fps", type=float, default=0)
    parser.add_argument("--keyframe-seconds", type=float, default=2.0)
    parser.add_argument("--keyframe-every", type=int, default=None)
    parser.add_argument("--min-seconds", type=float, default=2)
    parser.add_argument("--max-seconds", type=float, default=30)
    parser.add_argument("--stitch-iou", type=float, default=0.5)
    parser.add_argument("--track-detect-interval", type=int, default=0)
    parser.add_argument("--track-mode", default="grouped:9")
    parser.add_argument("--sam3-confidence", type=float, default=0.15)
    parser.add_argument("--sam3-max-detections", type=int, default=-1)
    args = parser.parse_args(argv)
    classes = [part.strip() for part in args.classes.split(",") if part.strip()]
    written = label_video(
        args.video,
        classes=classes,
        floor=args.floor,
        out_root=args.out_root,
        workbench_out=args.workbench_out,
        comfy_input=args.comfy_input,
        comfy_output=args.comfy_output,
        run_id=args.run_id,
        policy_path=args.label_policy,
        min_seconds=args.min_seconds,
        max_seconds=args.max_seconds,
        keyframe_seconds=args.keyframe_seconds,
        keyframe_every=args.keyframe_every,
        fps=args.fps,
        stitch_iou=args.stitch_iou,
        track_detect_interval=args.track_detect_interval,
        track_mode=args.track_mode,
        sam3_confidence=args.sam3_confidence,
        sam3_max_detections=args.sam3_max_detections,
        root=root,
    )
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
