"""Shared mask shape filters, NMS, and tiling-grid heuristics for SAM3 count."""

from __future__ import annotations

import numpy as np


MAX_GRID = 5
MIN_TILE_PX = 192


def mask_shape_metrics(mask_bool: np.ndarray) -> tuple[float, float, int]:
    """Return (aspect_ratio, extent, area_px). Round ends: aspect~1, extent~0.79."""
    ys, xs = np.where(mask_bool)
    area = int(xs.size)
    if area == 0:
        return 999.0, 0.0, 0
    w = int(xs.max() - xs.min()) + 1
    h = int(ys.max() - ys.min()) + 1
    long_side, short_side = (w, h) if w >= h else (h, w)
    return long_side / max(1, short_side), area / float(max(1, w * h)), area


def shape_ok(
    mask_bool: np.ndarray,
    *,
    max_aspect: float = 3.0,
    min_extent: float = 0.25,
    min_area: int = 0,
    max_area: int = 0,
) -> bool:
    aspect, extent, area = mask_shape_metrics(mask_bool)
    if area == 0:
        return False
    if min_area > 0 and area < min_area:
        return False
    if max_area > 0 and area > max_area:
        return False
    if aspect > max_aspect:
        return False
    if extent < min_extent:
        return False
    return True


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    bb = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean (or 0/255) masks of same shape."""
    aa = a.astype(bool) if a.dtype != bool else a
    bb = b.astype(bool) if b.dtype != bool else b
    inter = np.logical_and(aa, bb).sum()
    if inter <= 0:
        return 0.0
    union = np.logical_or(aa, bb).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def nms_keep(
    boxes: list[list[float]],
    scores: list[float],
    iou_thr: float,
    *,
    masks: list[np.ndarray] | None = None,
    mode: str = "hybrid",
) -> list[int]:
    """NMS. mode: 'box' | 'mask' | 'hybrid' (suppress if box OR mask IoU >= thr)."""
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    mode = (mode or "hybrid").lower()
    while order:
        i = order.pop(0)
        keep.append(i)
        next_order: list[int] = []
        for j in order:
            suppress = False
            if mode in ("box", "hybrid"):
                if iou_xyxy(boxes[i], boxes[j]) >= iou_thr:
                    suppress = True
            if not suppress and mode in ("mask", "hybrid") and masks is not None:
                if i < len(masks) and j < len(masks):
                    if mask_iou(masks[i] > 127, masks[j] > 127) >= iou_thr:
                        suppress = True
            if not suppress:
                next_order.append(j)
        order = next_order
    return keep


def median_short_side_px(boxes: list[list[float]]) -> float:
    shorts: list[float] = []
    for b in boxes:
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            continue
        w = abs(float(b[2]) - float(b[0]))
        h = abs(float(b[3]) - float(b[1]))
        if w > 0 and h > 0:
            shorts.append(min(w, h))
    if not shorts:
        return 0.0
    shorts.sort()
    return float(shorts[len(shorts) // 2])


def choose_grid(median_end_px: float, n_dets: int = 0) -> tuple[int, int, str]:
    """Heuristic grid from probe median short-side (on max_side canvas)."""
    m = float(median_end_px)
    if m <= 0 and n_dets == 0:
        return 3, 3, "probe_empty_try_3x3"
    # Detections present but no usable short-side (degenerate boxes) — avoid 5x5 blow-up.
    if m <= 0 and n_dets > 0:
        return 2, 2, f"median_end_px={m:.1f} with n_dets={n_dets} → 2x2 (degenerate)"
    if m >= 40:
        return 1, 1, f"median_end_px={m:.1f}>=40 → 1x1"
    if m >= 20:
        return 2, 2, f"median_end_px={m:.1f} in [20,40) → 2x2"
    # very small ends
    return 5, 5, f"median_end_px={m:.1f}<20 → 5x5"


def boxes_union_roi(
    boxes: list[list[float]],
    canvas_w: int,
    canvas_h: int,
    *,
    pad_frac: float = 0.12,
) -> tuple[int, int, int, int]:
    """Padded axis-aligned union of probe boxes, clipped to canvas."""
    if not boxes:
        return 0, 0, int(canvas_w), int(canvas_h)
    xs0, ys0, xs1, ys1 = [], [], [], []
    for b in boxes:
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in b[:4]]
        if x1 <= x0 or y1 <= y0:
            continue
        xs0.append(x0)
        ys0.append(y0)
        xs1.append(x1)
        ys1.append(y1)
    if not xs0:
        return 0, 0, int(canvas_w), int(canvas_h)
    x0, y0, x1, y1 = min(xs0), min(ys0), max(xs1), max(ys1)
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad = float(pad_frac) * max(bw, bh)
    rx0 = max(0, int(x0 - pad))
    ry0 = max(0, int(y0 - pad))
    rx1 = min(int(canvas_w), int(x1 + pad + 0.5))
    ry1 = min(int(canvas_h), int(y1 + pad + 0.5))
    if rx1 - rx0 < MIN_TILE_PX or ry1 - ry0 < MIN_TILE_PX:
        return 0, 0, int(canvas_w), int(canvas_h)
    return rx0, ry0, rx1, ry1


def choose_roi_tiling(
    median_end_px: float,
    n_dets: int,
    boxes: list[list[float]],
    canvas_w: int,
    canvas_h: int,
    *,
    overlap: float = 0.25,
    pad_frac: float = 0.12,
    dense_count: int = 40,
) -> tuple[int, int, list[tuple[int, int, int, int]], str]:
    """Probe-driven ROI tiling (SAM3Count-style density → local grid).

    Returns (grid_x, grid_y, tiles_in_full_coords, reason).
    """
    gx, gy, reason = choose_grid(median_end_px, n_dets=n_dets)
    # Dense scenes with medium-sized objects still benefit from local tiles.
    if gx == 1 and gy == 1 and n_dets >= int(dense_count) and float(median_end_px) < 60:
        gx, gy = 2, 2
        reason = f"{reason}; dense_n={n_dets}→2x2"

    if gx <= 1 and gy <= 1:
        return 1, 1, [(0, 0, int(canvas_w), int(canvas_h))], reason

    rx0, ry0, rx1, ry1 = boxes_union_roi(
        boxes, canvas_w, canvas_h, pad_frac=pad_frac
    )
    rw, rh = rx1 - rx0, ry1 - ry0
    # If ROI covers nearly the whole canvas, tile the full image.
    full_cov = (rw * rh) >= 0.85 * float(max(1, canvas_w * canvas_h))
    if full_cov or n_dets == 0:
        gx, gy, clamp_note = clamp_grid(gx, gy, canvas_w, canvas_h, overlap=overlap)
        tiles = make_tiles(canvas_w, canvas_h, gx, gy, overlap)
        if clamp_note != "ok":
            reason = f"{reason}; {clamp_note}"
        return gx, gy, tiles, f"{reason}; roi=full"

    gx, gy, clamp_note = clamp_grid(gx, gy, rw, rh, overlap=overlap)
    local = make_tiles(rw, rh, gx, gy, overlap)
    tiles = [(x0 + rx0, y0 + ry0, x1 + rx0, y1 + ry0) for x0, y0, x1, y1 in local]
    if clamp_note != "ok":
        reason = f"{reason}; {clamp_note}"
    reason = f"{reason}; roi={rx0},{ry0},{rx1},{ry1}"
    return gx, gy, tiles, reason


def centroid_dedup_keep(
    boxes: list[list[float]],
    scores: list[float],
    *,
    min_dist_px: float,
) -> list[int]:
    """Drop lower-score boxes whose centroid is within min_dist_px of a kept one."""
    if min_dist_px <= 0 or not boxes:
        return list(range(len(boxes)))
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    cents: list[tuple[float, float]] = []
    thr2 = float(min_dist_px) ** 2
    for i in order:
        b = boxes[i]
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            continue
        cx = 0.5 * (float(b[0]) + float(b[2]))
        cy = 0.5 * (float(b[1]) + float(b[3]))
        if any((cx - ox) ** 2 + (cy - oy) ** 2 < thr2 for ox, oy in cents):
            continue
        keep.append(i)
        cents.append((cx, cy))
    return keep


def clamp_grid(
    grid_x: int,
    grid_y: int,
    canvas_w: int,
    canvas_h: int,
    *,
    max_grid: int = MAX_GRID,
    min_tile: int = MIN_TILE_PX,
    overlap: float = 0.25,
) -> tuple[int, int, str]:
    """Clamp to max_grid and ensure tile size >= min_tile."""
    notes: list[str] = []
    gx = max(1, min(int(grid_x), int(max_grid)))
    gy = max(1, min(int(grid_y), int(max_grid)))
    if gx != grid_x or gy != grid_y:
        notes.append(f"clamped_to_{gx}x{gy}_max={max_grid}")

    def _tile_min(g: int, span: int) -> int:
        if g <= 1:
            return span
        cell = span / g
        return int(min(span, max(cell, cell * (1 + overlap))))

    while gx > 1 or gy > 1:
        tw = _tile_min(gx, canvas_w)
        th = _tile_min(gy, canvas_h)
        if tw >= min_tile and th >= min_tile:
            break
        if gx >= gy and gx > 1:
            gx -= 1
        elif gy > 1:
            gy -= 1
        else:
            break
        notes.append(f"min_tile={min_tile} → {gx}x{gy}")

    reason = "; ".join(notes) if notes else "ok"
    return gx, gy, reason


def make_tiles(
    w: int, h: int, grid_x: int, grid_y: int, overlap: float
) -> list[tuple[int, int, int, int]]:
    """Return list of (x0,y0,x1,y1) tiles covering the image with overlap."""
    overlap = min(max(float(overlap), 0.0), 0.45)
    if grid_x <= 1 and grid_y <= 1:
        return [(0, 0, w, h)]
    tiles: list[tuple[int, int, int, int]] = []
    for gy in range(grid_y):
        for gx in range(grid_x):
            cell_w = w / grid_x
            cell_h = h / grid_y
            tw = int(cell_w * (1 + overlap))
            th = int(cell_h * (1 + overlap))
            tw = min(w, max(tw, int(cell_w)))
            th = min(h, max(th, int(cell_h)))
            if grid_x == 1:
                x0 = 0
            else:
                x0 = int(gx * (w - tw) / (grid_x - 1))
            if grid_y == 1:
                y0 = 0
            else:
                y0 = int(gy * (h - th) / (grid_y - 1))
            tiles.append((x0, y0, min(w, x0 + tw), min(h, y0 + th)))
    return tiles


def default_nms_iou(grid_x: int, grid_y: int, requested: float | None = None) -> float:
    """If requested is None, use 0.50 when grid>=3 else 0.45."""
    if requested is not None:
        return float(requested)
    if max(grid_x, grid_y) >= 3:
        return 0.50
    return 0.45
