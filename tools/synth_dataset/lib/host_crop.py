"""Map SAM3 YOLO boxes between a full frame and a padded host crop.

Used so attachment prompts (helmet, vest, …) run on the host crop instead of
the full Qwen-warped background. Geometry only — no Comfy / no image Read in tests.
"""

from __future__ import annotations

from typing import Sequence


def yolo_to_xyxy_px(
    cx: float,
    cy: float,
    w: float,
    h: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    return (
        (cx - w / 2.0) * width,
        (cy - h / 2.0) * height,
        (cx + w / 2.0) * width,
        (cy + h / 2.0) * height,
    )


def pad_clamp_xyxy(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: int,
    height: int,
    *,
    pad_frac: float = 0.15,
    min_px: int = 4,
) -> tuple[int, int, int, int]:
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    px = max(float(min_px), bw * pad_frac)
    py = max(float(min_px), bh * pad_frac)
    ix0 = max(0, int(x0 - px))
    iy0 = max(0, int(y0 - py))
    ix1 = min(int(width), int(x1 + px + 0.999))
    iy1 = min(int(height), int(y1 + py + 0.999))
    if ix1 <= ix0:
        ix1 = min(int(width), ix0 + 1)
    if iy1 <= iy0:
        iy1 = min(int(height), iy0 + 1)
    return ix0, iy0, ix1, iy1


def map_yolo_crop_to_full(
    cx: float,
    cy: float,
    w: float,
    h: float,
    crop_xyxy: Sequence[int],
    full_w: int,
    full_h: int,
) -> tuple[float, float, float, float]:
    """Crop-normalized YOLO → full-image-normalized YOLO."""
    x0, y0, x1, y1 = (int(v) for v in crop_xyxy)
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    abs_cx = x0 + cx * cw
    abs_cy = y0 + cy * ch
    abs_w = w * cw
    abs_h = h * ch
    fw = max(1, int(full_w))
    fh = max(1, int(full_h))
    ncx = abs_cx / fw
    ncy = abs_cy / fh
    nw = abs_w / fw
    nh = abs_h / fh
    ncx = min(1.0 - nw / 2.0, max(nw / 2.0, ncx))
    ncy = min(1.0 - nh / 2.0, max(nh / 2.0, ncy))
    nw = min(1.0, max(0.02, nw))
    nh = min(1.0, max(0.02, nh))
    return ncx, ncy, nw, nh


def host_boxes_largest_first(
    hosts: list[tuple[float, float, float, float]],
    *,
    max_n: int,
) -> list[tuple[float, float, float, float]]:
    ranked = sorted(hosts, key=lambda b: b[2] * b[3], reverse=True)
    n = max(0, int(max_n))
    return ranked[:n] if n else ranked
