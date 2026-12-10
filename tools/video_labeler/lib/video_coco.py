"""YOLO, COCO-VID, and a preview from tracked boxes.

COCO stays valid for ``validate_coco`` and adds ``videos``, ``frame_index``,
and ``track_id``. A gap in a track is a missing annotation, not an empty box.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lib.label_filters import (
    detection_from_json,
    filter_detections,
    format_yolo_sahi,
    frame_mask,
)
from lib.track_stitch import TrackBox, iou_xyxy

_REVIEW_COLOR = (160, 160, 160)
_COLORS = (
    (66, 133, 244),
    (52, 168, 83),
    (251, 188, 5),
    (234, 67, 53),
    (154, 66, 244),
    (255, 112, 67),
    (0, 172, 193),
    (171, 71, 188),
)


@dataclass(frozen=True)
class FrameRef:
    video: str
    video_id: int
    frame_index: int
    file_name: str
    width: int
    height: int
    path: Path


@dataclass(frozen=True)
class TiedHit:
    video: str
    frame_index: int
    track_id: int
    box: TrackBox
    source: str
    chunk: int
    class_name: str
    category_id: int
    tier: str = "policy"
    track_score: float | None = None
    admit: bool = True


def box_from_mask(image: Image.Image) -> tuple[int, int, int, int] | None:
    """``x, y, w, h`` of pixels above 127. None when the mask is empty."""
    gray = np.asarray(image.convert("L"))
    ys, xs = np.nonzero(gray > 127)
    if xs.size == 0:
        return None
    x0 = int(xs.min())
    y0 = int(ys.min())
    return (x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1)


def yolo_line_to_box(line: str, width: int, height: int, score: float) -> TrackBox | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    class_id = int(float(parts[0]))
    cx, cy, bw, bh = (float(v) for v in parts[1:5])
    x0 = (cx - bw / 2.0) * width
    y0 = (cy - bh / 2.0) * height
    box_w = bw * width
    box_h = bh * height
    if box_w < 1.0 or box_h < 1.0:
        return None
    return TrackBox(class_id, x0, y0, box_w, box_h, float(score))


def score_from_raw(
    detections: list[dict],
    xyxy: tuple[float, float, float, float],
    class_id: int,
) -> float:
    best = 0.0
    score = 1.0
    for det in detections:
        if int(det.get("class_id", -1)) != int(class_id):
            continue
        raw = det.get("box_xyxy")
        if not raw or len(raw) != 4:
            continue
        overlap = iou_xyxy(tuple(float(v) for v in raw), xyxy)
        if overlap > best:
            best = overlap
            score = float(det.get("score") or 1.0)
    return score if best >= 0.5 else 1.0


def load_raw_by_stem(path: Path) -> dict[str, list[dict]]:
    return {
        stem: list(record.get("detections") or [])
        for stem, record in load_raw_records(path).items()
    }


def load_raw_records(path: Path) -> dict[str, dict]:
    found: dict[str, dict] = {}
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        found[str(rec.get("file"))] = rec
    return found


def _with_keep(resolved, keep: float):
    classes = {
        name: replace(rule, keep_confidence=float(keep))
        for name, rule in resolved.classes.items()
    }
    return replace(resolved, classes=classes)


def review_extra_boxes(
    raw_record: dict,
    policy_boxes: list[TrackBox],
    resolved,
    floor: float,
    *,
    host_class: str | None = None,
    iou_thr: float = 0.5,
) -> list[TrackBox]:
    """Boxes that pass ``floor`` and do not match a policy box.

    The raw line is filtered again. A lower keep changes votes and merges,
    so this is not a score cut on the boxes the policy already kept.
    """
    width = int(raw_record["width"])
    height = int(raw_record["height"])
    detections = [
        detection_from_json(item, width=width, height=height)
        for item in raw_record.get("detections") or []
    ]
    kept = filter_detections(
        detections,
        _with_keep(resolved, floor),
        host_class=host_class,
    )
    extras: list[TrackBox] = []
    for det in kept:
        xyxy = tuple(float(v) for v in det.box_xyxy)
        if any(
            box.class_id == det.class_id and iou_xyxy(box.xyxy(), xyxy) >= iou_thr
            for box in policy_boxes
        ):
            continue
        x0, y0, x1, y1 = xyxy
        extras.append(
            TrackBox(
                det.class_id,
                x0,
                y0,
                x1 - x0,
                y1 - y0,
                float(det.score),
                "review",
            )
        )
    return extras


def _median(values: list[float]) -> float:
    ordered = sorted(float(value) for value in values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def assign_track_tiers(hits: list[TiedHit]) -> list[TiedHit]:
    """A track is policy when any keyframe box is.

    ``track_score`` is the median keyframe score. A track is admitted when
    it shows up on two keyframes. One keyframe is a detection that the next
    pass did not confirm.
    """
    grouped: dict[tuple[str, int], list[TiedHit]] = {}
    for hit in hits:
        grouped.setdefault((hit.video, hit.track_id), []).append(hit)
    stamped: dict[int, tuple[str, float, bool]] = {}
    for group in grouped.values():
        keyframes = [hit for hit in group if hit.source == "keyframe"]
        basis = keyframes or group
        tier = "policy" if any(hit.box.tier != "review" for hit in basis) else "review"
        score = _median([float(hit.box.score) for hit in basis])
        admit = len({hit.frame_index for hit in keyframes}) >= 2
        for hit in group:
            stamped[id(hit)] = (tier, score, admit)
    return [
        replace(
            hit,
            tier=stamped[id(hit)][0],
            track_score=stamped[id(hit)][1],
            admit=stamped[id(hit)][2],
        )
        for hit in hits
    ]


def kept_detections(raw_record: dict, resolved, *, host_class: str | None = None) -> list:
    """Kept boxes for one raw line, masks included."""
    width = int(raw_record["width"])
    height = int(raw_record["height"])
    detections = [
        detection_from_json(item, width=width, height=height)
        for item in raw_record.get("detections") or []
    ]
    return filter_detections(detections, resolved, host_class=host_class)


def mask_image_for_box(box: TrackBox, kept: list):
    """Person mask of the kept detection that matches ``box``. None below IoU 0.5."""
    best = None
    best_iou = 0.0
    xyxy = box.xyxy()
    for det in kept:
        if int(det.class_id) != int(box.class_id):
            continue
        overlap = iou_xyxy(xyxy, tuple(float(value) for value in det.box_xyxy))
        if overlap > best_iou:
            best_iou = overlap
            best = det
    if best is None or best_iou < 0.5:
        return None
    return frame_mask(best)


def read_yolo_boxes(
    path: Path,
    width: int,
    height: int,
    raw_dets: list[dict],
) -> list[TrackBox]:
    boxes: list[TrackBox] = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rough = yolo_line_to_box(line, width, height, 1.0)
        if rough is None:
            continue
        score = score_from_raw(raw_dets, rough.xyxy(), rough.class_id)
        boxes.append(
            TrackBox(rough.class_id, rough.x, rough.y, rough.w, rough.h, score)
        )
    return boxes


def write_yolo(path: Path, boxes: list[TrackBox], width: int, height: int) -> None:
    lines: list[str] = []
    for box in boxes:
        line = format_yolo_sahi(box.class_id, box.xyxy(), width, height)
        if line is not None:
            lines.append(line)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")


def _font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _color(track_id: int) -> tuple[int, int, int]:
    return _COLORS[(int(track_id) - 1) % len(_COLORS)]


def draw_tracks(src: Path, hits: list[TiedHit], dest: Path | None = None) -> Image.Image:
    """Draw track boxes on ``src``. ``dest`` writes a still; the preview mp4 does not."""
    with Image.open(src) as im:
        image = im.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = _font(max(12, image.height // 40))
    for hit in hits:
        color = _REVIEW_COLOR if hit.tier == "review" else _color(hit.track_id)
        x0, y0, x1, y1 = hit.box.xyxy()
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        draw.text((x0 + 2, max(0, y0 - 14)), str(hit.track_id), fill=color, font=font)
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        image.save(dest, quality=90)
    return image


def write_preview(frames: list[tuple[Path, list[TiedHit]]], dest: Path, fps: float) -> None:
    if not frames:
        return
    with Image.open(frames[0][0]) as first:
        width, height = first.size
    width += width % 2
    height += height % 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(dest), mode="w")
    stream = container.add_stream("libx264", rate=max(1, int(round(fps))))
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    try:
        for src, hits in frames:
            image = draw_tracks(src, hits)
            if image.size != (width, height):
                canvas = Image.new("RGB", (width, height))
                canvas.paste(image, (0, 0))
                image = canvas
            video_frame = av.VideoFrame.from_image(image)
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def _passes_coco_keep(hit: TiedHit, coco_keep: float | None) -> bool:
    """``coco_keep`` filters the training COCO after tracking. None keeps every admitted box."""
    if coco_keep is None:
        return True
    score = hit.box.score if hit.track_score is None else hit.track_score
    return float(score) + 1e-9 >= float(coco_keep)


def write_track_sidecar(
    *,
    run_dir: Path,
    hits: list[TiedHit],
    class_names: list[str],
) -> None:
    """Classes and per-frame tracks. The Annotate run is built from these."""
    yolo_dir = run_dir / "yolo"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    (yolo_dir / "classes.txt").write_text(
        "\n".join(class_names) + ("\n" if class_names else ""),
        encoding="utf-8",
    )
    lines = []
    for hit in hits:
        lines.append(
            json.dumps(
                {
                    "video": hit.video,
                    "frame_index": hit.frame_index,
                    "track_id": hit.track_id,
                    "bbox": [hit.box.x, hit.box.y, hit.box.w, hit.box.h],
                    "score": hit.box.score,
                    "source": hit.source,
                    "chunk": hit.chunk,
                    "class": hit.class_name,
                    "tier": hit.tier,
                    "track_score": (
                        hit.box.score if hit.track_score is None else hit.track_score
                    ),
                    "admit": bool(hit.admit),
                }
            )
        )
    (yolo_dir / "tracks.jsonl").write_text(
        ("\n".join(lines) + ("\n" if lines else "")),
        encoding="utf-8",
    )


def write_tied_dataset(
    *,
    run_dir: Path,
    frames: list[FrameRef],
    hits: list[TiedHit],
    class_names: list[str],
    source_coco: dict,
    fps_by_video: dict[str, float],
    coco_keep: float | None = None,
) -> Path:
    yolo_dir = run_dir / "yolo" / "labels" / "train"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "yolo" / "classes.txt").write_text(
        "\n".join(class_names) + ("\n" if class_names else ""),
        encoding="utf-8",
    )
    frame_of = {(f.video, f.frame_index): f for f in frames}
    grouped: dict[tuple[str, int], list[TiedHit]] = {key: [] for key in frame_of}
    for hit in hits:
        if not hit.admit:
            continue
        grouped.setdefault((hit.video, hit.frame_index), []).append(hit)
    policy_grouped: dict[tuple[str, int], list[TiedHit]] = {key: [] for key in frame_of}
    for key, group in grouped.items():
        policy_grouped[key] = [
            hit
            for hit in group
            if hit.tier != "review" and _passes_coco_keep(hit, coco_keep)
        ]

    for frame in frames:
        label_path = yolo_dir / f"{Path(frame.file_name).stem}.txt"
        boxes = [hit.box for hit in policy_grouped.get((frame.video, frame.frame_index), [])]
        write_yolo(label_path, boxes, frame.width, frame.height)

    jsonl = run_dir / "yolo" / "tracks.jsonl"
    lines = []
    for hit in hits:
        lines.append(
            json.dumps(
                {
                    "video": hit.video,
                    "frame_index": hit.frame_index,
                    "track_id": hit.track_id,
                    "bbox": [hit.box.x, hit.box.y, hit.box.w, hit.box.h],
                    "score": hit.box.score,
                    "source": hit.source,
                    "chunk": hit.chunk,
                    "class": hit.class_name,
                    "tier": hit.tier,
                    "track_score": (
                        hit.box.score if hit.track_score is None else hit.track_score
                    ),
                    "admit": bool(hit.admit),
                }
            )
        )
    jsonl.write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")

    categories = []
    name_to_cat = {c["name"]: c for c in source_coco.get("categories") or []}
    for index, name in enumerate(class_names):
        src = name_to_cat.get(name) or {"id": index + 1, "name": name}
        categories.append(
            {
                "id": int(src["id"]),
                "name": name,
                "supercategory": src.get("supercategory") or "object",
            }
        )
    cat_ids = {c["id"] for c in categories}

    videos_out = []
    seen_video = set()
    for frame in frames:
        if frame.video in seen_video:
            continue
        seen_video.add(frame.video)
        n_frames = sum(1 for item in frames if item.video == frame.video)
        videos_out.append(
            {
                "id": frame.video_id,
                "name": frame.video,
                "fps": float(fps_by_video.get(frame.video, 0.0)),
                "width": frame.width,
                "height": frame.height,
                "n_frames": n_frames,
            }
        )

    images = []
    for image_id, frame in enumerate(frames, start=1):
        images.append(
            {
                "id": image_id,
                "file_name": frame.file_name,
                "width": frame.width,
                "height": frame.height,
                "video_id": frame.video_id,
                "frame_index": frame.frame_index,
            }
        )
    image_id_of = {(f.video, f.frame_index): i for i, f in enumerate(frames, start=1)}

    def _annotations(selected: list[TiedHit], *, with_tier: bool) -> list[dict]:
        annotations = []
        ann_id = 1
        for hit in selected:
            frame = frame_of[(hit.video, hit.frame_index)]
            x, y, w, h = _clip_box(hit.box, frame.width, frame.height)
            if w < 1 or h < 1:
                continue
            if hit.category_id not in cat_ids:
                continue
            row = {
                "id": ann_id,
                "image_id": image_id_of[(hit.video, hit.frame_index)],
                "category_id": hit.category_id,
                "bbox": [x, y, w, h],
                "area": float(w * h),
                "iscrowd": 0,
                "track_id": hit.track_id,
                "score": hit.box.score,
            }
            if with_tier:
                row["tier"] = hit.tier
                row["track_score"] = (
                    hit.box.score if hit.track_score is None else hit.track_score
                )
            annotations.append(row)
            ann_id += 1
        return annotations

    def _coco(selected: list[TiedHit], *, with_tier: bool) -> dict:
        return {
            "info": {"description": "sam31 video tracks"},
            "licenses": [],
            "videos": videos_out,
            "images": images,
            "annotations": _annotations(selected, with_tier=with_tier),
            "categories": categories,
        }

    policy_hits = [
        hit
        for hit in hits
        if hit.admit and hit.tier != "review" and _passes_coco_keep(hit, coco_keep)
    ]
    published = [hit for hit in hits if hit.admit]
    coco_dir = run_dir / "coco"
    coco_dir.mkdir(parents=True, exist_ok=True)
    coco_path = coco_dir / "_annotations.coco.json"
    coco_path.write_text(
        json.dumps(_coco(policy_hits, with_tier=False), indent=2) + "\n",
        encoding="utf-8",
    )
    review_path = coco_dir / "_annotations.review.coco.json"
    review_path.write_text(
        json.dumps(_coco(published, with_tier=True), indent=2) + "\n",
        encoding="utf-8",
    )

    viz = coco_dir / "visualizations" / "tracks"
    by_video: dict[str, list[tuple[Path, list[TiedHit]]]] = {}
    for frame in frames:
        by_video.setdefault(frame.video, []).append(
            (frame.path, grouped.get((frame.video, frame.frame_index), []))
        )
    for video, pairs in by_video.items():
        write_preview(pairs, viz / f"{video}_tracks.mp4", fps_by_video.get(video, 5.0))
    return coco_path


def _clip_box(box: TrackBox, width: int, height: int) -> tuple[float, float, float, float]:
    x0 = max(0.0, min(float(box.x), float(width)))
    y0 = max(0.0, min(float(box.y), float(height)))
    x1 = max(x0, min(float(box.x + box.w), float(width)))
    y1 = max(y0, min(float(box.y + box.h), float(height)))
    return (x0, y0, x1 - x0, y1 - y0)


def assert_coco_ok(path: Path, images_dir: Path) -> list[str]:
    raise RuntimeError("the video labeler does not write COCO")
