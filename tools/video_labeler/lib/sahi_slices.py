"""SAHI slices and box merge for SAM3 ground-truth labeling.

Grid and NMS come from the ``sahi`` package. Image size is ``Image.open().size``
with no EXIF transpose: the COCO export measures frames the same way.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from sahi.postprocess.combine import NMSPostprocess
from sahi.prediction import ObjectPrediction
from sahi.slicing import get_slice_bboxes

# SAM3_Detect keeps this many queries. ``-1`` on the CLI means "no cap".
SAM31_QUERY_CAP = 200


def frame_size(path: Path) -> tuple[int, int]:
    """Pixel size without applying EXIF orientation."""
    with Image.open(path) as im:
        return int(im.size[0]), int(im.size[1])


def load_frame_rgb(path: Path) -> tuple[Image.Image, int, int]:
    """RGB frame and its unrotated size. Caller closes the image."""
    with Image.open(path) as im:
        width, height = int(im.size[0]), int(im.size[1])
        rgb = im.convert("RGB")
    return rgb, width, height


def slice_windows(
    full_w: int,
    full_h: int,
    slice_size: int,
    overlap: float,
) -> list[tuple[int, int, int, int]]:
    """Tile boxes ``(x0, y0, x1, y1)`` from ``sahi.slicing.get_slice_bboxes``.

    The tile is square. ``SAM3_Detect`` stretches every tile to 1008×1008,
    so a non-square tile would be warped before detection.
    """
    if int(slice_size) < 1:
        raise ValueError("slice_size must be >= 1")
    if not 0.0 <= float(overlap) < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    raw = get_slice_bboxes(
        image_height=int(full_h),
        image_width=int(full_w),
        slice_height=int(slice_size),
        slice_width=int(slice_size),
        overlap_height_ratio=float(overlap),
        overlap_width_ratio=float(overlap),
    )
    seen: set[tuple[int, int, int, int]] = set()
    windows: list[tuple[int, int, int, int]] = []
    for box in raw:
        xyxy = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1] or xyxy in seen:
            continue
        seen.add(xyxy)
        windows.append(xyxy)
    if not windows:
        raise RuntimeError(f"no SAHI slices for {full_w}x{full_h}")
    return windows


def sam31_prompt_text(phrase: str, max_detections: int) -> str:
    """``{phrase}:{N}`` so the SAM3 tokenizer does not keep a single box.

    A bare phrase is ``max_detections=1``. ``-1`` means the detector query cap.
    Commas split the prompt into extra categories, each with its own cap.
    """
    text = phrase.strip()
    if not text:
        raise ValueError("empty SAM3 phrase")
    if "," in text:
        raise ValueError(
            f"SAM 3.1 prompt {text!r} contains a comma; "
            "the SAM3 tokenizer splits on commas"
        )
    cap = SAM31_QUERY_CAP if int(max_detections) < 0 else max(1, int(max_detections))
    return f"{text}:{cap}"


def parse_preview_bboxes(payload: str | list | dict) -> list[dict]:
    """Unwrap PreviewAny's JSON of SAM3_Detect ``bboxes``.

    The node returns one list of boxes per batch frame:
    ``[[{"x", "y", "width", "height", "score"}, ...]]``.
    """
    data: str | list | dict = payload
    if isinstance(data, str):
        data = json.loads(data)
    if isinstance(data, dict):
        return [data]
    if not isinstance(data, list):
        raise ValueError(f"SAM3 bboxes JSON must be a list, got {type(data).__name__}")
    if not data:
        return []
    if isinstance(data[0], dict):
        return [box for box in data if isinstance(box, dict)]
    boxes: list[dict] = []
    for frame in data:
        if isinstance(frame, dict):
            boxes.append(frame)
        elif isinstance(frame, list):
            boxes.extend(box for box in frame if isinstance(box, dict))
    return boxes


def tile_boxes_to_predictions(
    boxes: list[dict],
    slice_xyxy: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    *,
    category_id: int,
    category_name: str,
    score: float | None = None,
) -> list[ObjectPrediction]:
    """Tile-pixel boxes → full-frame ``ObjectPrediction`` via SAHI's shift."""
    x0, y0, _, _ = (int(v) for v in slice_xyxy)
    shifted: list[ObjectPrediction] = []
    for box in boxes:
        width = float(box["width"])
        height = float(box["height"])
        if width < 1.0 or height < 1.0:
            continue
        left = float(box["x"])
        top = float(box["y"])
        pred = ObjectPrediction(
            bbox=[left, top, left + width, top + height],
            category_id=int(category_id),
            category_name=category_name,
            score=float(box["score"] if score is None else score),
            shift_amount=[x0, y0],
            full_shape=[int(full_h), int(full_w)],
        )
        shifted.append(pred.get_shifted_object_prediction())
    return shifted


def yolo_tile_to_prediction(
    category_id: int,
    cx: float,
    cy: float,
    w: float,
    h: float,
    slice_xyxy: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
) -> ObjectPrediction | None:
    """Tile-normalized YOLO (no score) → full-frame prediction at score 1."""
    x0, y0, x1, y1 = (int(v) for v in slice_xyxy)
    tile_w = max(1, x1 - x0)
    tile_h = max(1, y1 - y0)
    left = x0 + (float(cx) - float(w) / 2.0) * tile_w
    top = y0 + (float(cy) - float(h) / 2.0) * tile_h
    right = x0 + (float(cx) + float(w) / 2.0) * tile_w
    bottom = y0 + (float(cy) + float(h) / 2.0) * tile_h
    if right - left < 1.0 or bottom - top < 1.0:
        return None
    return ObjectPrediction(
        bbox=[left, top, right, bottom],
        category_id=int(category_id),
        category_name=str(category_id),
        score=1.0,
        shift_amount=[0, 0],
        full_shape=[int(full_h), int(full_w)],
    )


def nms_predictions(
    predictions: list[ObjectPrediction],
    *,
    match_threshold: float = 0.5,
) -> list[ObjectPrediction]:
    """Per-class IoU NMS. ``class_agnostic`` stays off so classes do not suppress each other."""
    if not predictions:
        return []
    merger = NMSPostprocess(
        match_threshold=float(match_threshold),
        match_metric="IOU",
        class_agnostic=False,
    )
    return list(merger(predictions))


def predictions_to_yolo(
    predictions: list[ObjectPrediction],
    full_w: int,
    full_h: int,
) -> list[str]:
    """Full-frame predictions → YOLO ``cls cx cy w h`` lines."""
    width = max(1, int(full_w))
    height = max(1, int(full_h))
    lines: list[str] = []
    ordered = sorted(
        predictions,
        key=lambda pred: (
            int(pred.category.id),
            float(pred.bbox.to_xyxy()[1]),
            float(pred.bbox.to_xyxy()[0]),
        ),
    )
    for pred in ordered:
        x0, y0, x1, y1 = (float(v) for v in pred.bbox.to_xyxy())
        x0 = min(max(0.0, x0), float(width))
        y0 = min(max(0.0, y0), float(height))
        x1 = min(max(0.0, x1), float(width))
        y1 = min(max(0.0, y1), float(height))
        box_w = x1 - x0
        box_h = y1 - y0
        if box_w < 1.0 or box_h < 1.0:
            continue
        cx = ((x0 + x1) / 2.0) / width
        cy = ((y0 + y1) / 2.0) / height
        lines.append(
            f"{int(pred.category.id)} {cx:.6f} {cy:.6f} "
            f"{box_w / width:.6f} {box_h / height:.6f}"
        )
    return lines
