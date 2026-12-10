"""Offline filters over raw detections: keep, edge, merge, geometry, crops.

Same code path for ``label`` and ``apply``. Absence completion runs after
this, in ``complete_labels``.
"""

from __future__ import annotations

import colorsys
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sahi.postprocess._numpy_backend import _score_tiebreak_order, greedy_nmm_from_matrix
from sahi.postprocess._torchvision_backend import _compute_metric_matrix_torch
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    NMMPostprocess,
    NMSPostprocess,
    ObjectPredictionList,
    _apply_merge,
)
from sahi.prediction import ObjectPrediction

from lib.complete_labels import _iou_xyxy, complete_absence_labels
from lib.label_policy import (
    GeometrySpec,
    MergeSpec,
    ResolvedLabeling,
    SideVeto,
)
from lib.sahi_slices import SAM31_QUERY_CAP, slice_windows

_MERGERS = {
    "NMS": NMSPostprocess,
    "NMM": NMMPostprocess,
    "GREEDYNMM": GreedyNMMPostprocess,
}

_PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
]
_HELD_BACK = (150, 150, 150)


def mask_palette(n: int = 64) -> list[tuple[int, int, int]]:
    """About ``n`` hues, stepped by the golden angle so neighbors do not match."""
    colors: list[tuple[int, int, int]] = []
    for index in range(n):
        hue = ((index * 137.508) % 360.0) / 360.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
        colors.append((int(red * 255), int(green * 255), int(blue * 255)))
    return colors


_MASK_PALETTE = mask_palette(64)


@dataclass
class Detection:
    class_name: str
    class_id: int
    phrase: str
    source: str
    tile_xyxy: tuple[int, int, int, int] | None
    box_xyxy: tuple[float, float, float, float]
    score: float
    det_id: int = 0
    host_id: int | None = None
    phrase_index: int = 0
    width: int = 0
    height: int = 0
    mask: Any = field(default=None, compare=False, repr=False)
    parts: tuple[Detection, ...] = field(default=(), compare=False, repr=False)

    def to_json(self) -> dict[str, Any]:
        payload = {
            "class": self.class_name,
            "class_id": self.class_id,
            "phrase": self.phrase,
            "source": self.source,
            "tile_xyxy": None if self.tile_xyxy is None else list(self.tile_xyxy),
            "host_id": self.host_id,
            "box_xyxy": [float(v) for v in self.box_xyxy],
            "score": float(self.score),
            "phrase_index": self.phrase_index,
        }
        if self.mask is not None:
            payload["mask"] = mask_to_rle(self.mask)
        return payload


def is_saturated(count: int, max_detections: int) -> bool:
    """True when a pass returned as many boxes as its query cap."""
    cap = SAM31_QUERY_CAP if int(max_detections) < 0 else int(max_detections)
    return cap > 0 and int(count) >= cap


def query_cap(max_detections: int) -> int:
    return SAM31_QUERY_CAP if int(max_detections) < 0 else int(max_detections)


def mask_to_rle(mask: Image.Image) -> dict[str, Any]:
    """Uncompressed COCO RLE. Column-major, counts start with background."""
    if mask.mode != "L":
        mask = mask.convert("L")
    width, height = mask.size
    flat = np.asfortranarray(np.asarray(mask, dtype=np.uint8) >= 128).ravel(order="F")
    if flat.size == 0:
        return {"size": [height, width], "counts": []}
    changes = np.nonzero(flat[1:] != flat[:-1])[0] + 1
    bounds = np.concatenate(([0], changes, [flat.size]))
    counts = (bounds[1:] - bounds[:-1]).astype(int).tolist()
    if bool(flat[0]):
        counts.insert(0, 0)
    return {"size": [height, width], "counts": counts}


def mask_from_rle(payload: dict) -> Image.Image:
    """Inverse of ``mask_to_rle``. Foreground pixels are 255."""
    try:
        height, width = (int(v) for v in payload["size"])
        counts = [int(v) for v in payload["counts"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("mask RLE needs size [h, w] and counts") from exc
    if height < 0 or width < 0 or any(count < 0 for count in counts):
        raise ValueError("mask RLE has a negative size or count")
    total = height * width
    if sum(counts) != total:
        raise ValueError("mask RLE counts do not cover the image")
    flat = np.zeros(total, dtype=np.uint8)
    pos = 0
    foreground = False
    for count in counts:
        if foreground and count:
            flat[pos : pos + count] = 255
        pos += count
        foreground = not foreground
    bits = flat.reshape((height, width), order="F")
    return Image.fromarray(bits, mode="L")


def detection_from_json(raw: dict, *, width: int, height: int) -> Detection:
    tile = raw.get("tile_xyxy")
    box = raw["box_xyxy"]
    mask = None
    if raw.get("mask") is not None:
        mask = mask_from_rle(raw["mask"])
    return Detection(
        class_name=str(raw["class"]),
        class_id=int(raw["class_id"]),
        phrase=str(raw.get("phrase") or raw["class"]),
        source=str(raw.get("source") or "full"),
        tile_xyxy=None if not tile else tuple(int(v) for v in tile),
        box_xyxy=tuple(float(v) for v in box),
        score=float(raw.get("score") or 0.0),
        det_id=int(raw.get("det_id") or 0),
        host_id=None if raw.get("host_id") is None else int(raw["host_id"]),
        phrase_index=int(raw.get("phrase_index") or 0),
        width=width,
        height=height,
        mask=mask,
    )


def read_raw_detections(path: Path) -> list[dict]:
    records = []
    if not path.is_file():
        raise FileNotFoundError(f"missing raw detections: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def append_raw_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _passes_geometry(
    box: tuple[float, float, float, float],
    geom: GeometrySpec | None,
    width: int,
    height: int,
) -> bool:
    if geom is None:
        return True
    x0, y0, x1, y1 = box
    bw = max(0.0, x1 - x0)
    bh = max(0.0, y1 - y0)
    if bw <= 0.0 or bh <= 0.0:
        return False
    if geom.aspect is not None:
        aspect = bw / bh
        if not geom.aspect[0] <= aspect <= geom.aspect[1]:
            return False
    if geom.elongation is not None:
        elong = max(bw, bh) / min(bw, bh)
        if not geom.elongation[0] <= elong <= geom.elongation[1]:
            return False
    if geom.area_frac is not None:
        area = (bw * bh) / float(max(1, width) * max(1, height))
        if not geom.area_frac[0] <= area <= geom.area_frac[1]:
            return False
    return True


def box_solidity(det: Detection) -> float | None:
    """Mask pixels inside the box, over the box area. None when there is no mask.

    The mask is the tile image. The box is in full-frame pixels.
    """
    if det.mask is None or det.tile_xyxy is None:
        return None
    x0, y0, x1, y1 = (int(v) for v in det.tile_xyxy)
    tw = max(1, x1 - x0)
    th = max(1, y1 - y0)
    mask = det.mask
    if mask.size != (tw, th):
        mask = mask.resize((tw, th), Image.NEAREST)
    if mask.mode != "L":
        mask = mask.convert("L")
    left = max(0, int(math.floor(det.box_xyxy[0] - x0)))
    top = max(0, int(math.floor(det.box_xyxy[1] - y0)))
    right = min(tw, int(math.ceil(det.box_xyxy[2] - x0)))
    bottom = min(th, int(math.ceil(det.box_xyxy[3] - y0)))
    if right <= left or bottom <= top:
        return 0.0
    crop = mask.crop((left, top, right, bottom))
    solid = sum(crop.histogram()[128:])
    return solid / float((right - left) * (bottom - top))


def solidity_summary(detections: list[Detection]) -> dict[str, float] | None:
    """Percentiles of mask solidity. None when no detection has a mask."""
    values = [value for det in detections if (value := box_solidity(det)) is not None]
    if not values:
        return None
    ordered = sorted(values)

    def pick(fraction: float) -> float:
        index = int(round((len(ordered) - 1) * fraction))
        return float(ordered[index])

    return {
        "n": float(len(ordered)),
        "p10": pick(0.10),
        "p50": pick(0.50),
        "p90": pick(0.90),
    }


def _passes_solidity(det: Detection, geom: GeometrySpec | None) -> bool:
    """True when solidity is unset, the box has no mask, or the fraction fits."""
    if geom is None or geom.solidity is None:
        return True
    fraction = box_solidity(det)
    if fraction is None:
        return True
    return geom.solidity[0] <= fraction <= geom.solidity[1]


def _interior_edges(
    box: tuple[float, float, float, float],
    tile: tuple[int, int, int, int],
    width: int,
    height: int,
    *,
    tol: float = 2.0,
) -> list[str]:
    x0, y0, x1, y1 = box
    tx0, ty0, tx1, ty1 = tile
    edges = []
    if tx0 > 0 and x0 <= tx0 + tol:
        edges.append("left")
    if ty0 > 0 and y0 <= ty0 + tol:
        edges.append("top")
    if tx1 < width and x1 >= tx1 - tol:
        edges.append("right")
    if ty1 < height and y1 >= ty1 - tol:
        edges.append("bottom")
    return edges


def _strip_for(
    edge: str,
    tile: tuple[int, int, int, int],
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Shared-edge strip, clipped to the box so one neighbor does not confirm every edge box."""
    tx0, ty0, tx1, ty1 = tile
    x0, y0, x1, y1 = box
    span = max(8.0, 0.05 * max(tx1 - tx0, ty1 - ty0))
    if edge == "left":
        return tx0, y0, min(float(width), tx0 + span), y1
    if edge == "right":
        return max(0.0, tx1 - span), y0, float(tx1), y1
    if edge == "top":
        return x0, ty0, x1, min(float(height), ty0 + span)
    return x0, max(0.0, ty1 - span), x1, float(ty1)


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return max(ax0, bx0) < min(ax1, bx1) and max(ay0, by0) < min(ay1, by1)


def _edge_confirmed(det: Detection, others: list[Detection]) -> bool:
    if det.source != "tile" or det.tile_xyxy is None:
        return True
    edges = _interior_edges(det.box_xyxy, det.tile_xyxy, det.width, det.height)
    if not edges:
        return True
    for edge in edges:
        strip = _strip_for(edge, det.tile_xyxy, det.box_xyxy, det.width, det.height)
        for other in others:
            if other.det_id == det.det_id or other.class_name != det.class_name:
                continue
            if other.source != "tile" or other.tile_xyxy == det.tile_xyxy:
                continue
            if _boxes_overlap(other.box_xyxy, strip):
                return True
    return False


def _to_prediction(det: Detection) -> ObjectPrediction:
    return ObjectPrediction(
        bbox=list(det.box_xyxy),
        category_id=int(det.class_id),
        category_name=det.class_name,
        score=float(det.score),
        shift_amount=[0, 0],
        full_shape=[int(det.height), int(det.width)],
    )


def _ios_smaller(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Intersection over the smaller box. High means one box sits inside the other."""
    small = min(_box_area(a), _box_area(b))
    if small <= 0.0:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / small


def _touches_cut(det: Detection) -> bool:
    """True when the box is flush with an interior edge of its own tile."""
    if det.tile_xyxy is None or not det.width or not det.height:
        return False
    return bool(
        _cut_edges(det.box_xyxy, det.tile_xyxy, int(det.width), int(det.height))
    )


def _guarded_match(host: Detection, det: Detection, threshold: float) -> bool:
    """IOS when the smaller box is a tile fragment. Otherwise IoU."""
    small = det if _box_area(det.box_xyxy) <= _box_area(host.box_xyxy) else host
    if _touches_cut(small):
        return _ios_smaller(host.box_xyxy, det.box_xyxy) >= threshold
    return _iou_xyxy(host.box_xyxy, det.box_xyxy) >= threshold


def _greedy_guarded(pool: list[Detection], threshold: float) -> list[Detection]:
    """Greedy union. A pair uses IOS only when its smaller box touches a tile cut."""
    ordered = sorted(pool, key=lambda det: det.score, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        placed = False
        for index, host in enumerate(kept):
            if _guarded_match(host, det, threshold):
                kept[index] = _union_detection([host, det])
                placed = True
                break
        if not placed:
            kept.append(det)
    return kept


def _stage(stages: list[dict] | None, det: Detection, stage: str) -> None:
    if stages is None:
        return
    stages.append(
        {
            "det_id": det.det_id,
            "stage": stage,
            "class": det.class_name,
            "score": float(det.score),
            "source": det.source,
            "box_xyxy": [float(v) for v in det.box_xyxy],
        }
    )


def _mask_leaves(det: Detection) -> list[Detection] | None:
    """Tile masks for ``det``. Joined boxes keep them on ``parts``."""
    if det.parts:
        leaves: list[Detection] = []
        for part in det.parts:
            got = _mask_leaves(part)
            if got is None:
                return None
            leaves.extend(got)
        return leaves
    if det.mask is None or det.tile_xyxy is None:
        return None
    return [det]


def _tile_bits(det: Detection) -> np.ndarray:
    """Foreground of a tile mask, resized to the tile when the sizes differ."""
    x0, y0, x1, y1 = (int(v) for v in det.tile_xyxy)
    tw, th = max(1, x1 - x0), max(1, y1 - y0)
    mask = det.mask
    if mask.mode != "L":
        mask = mask.convert("L")
    if mask.size != (tw, th):
        mask = mask.resize((tw, th), Image.NEAREST)
    return np.asarray(mask, dtype=np.uint8) >= 128


def _mask_area(leaves: list[Detection]) -> int:
    if len(leaves) == 1:
        return int(_tile_bits(leaves[0]).sum())
    boxes = [leaf.tile_xyxy for leaf in leaves]
    x0 = min(int(box[0]) for box in boxes)
    y0 = min(int(box[1]) for box in boxes)
    x1 = max(int(box[2]) for box in boxes)
    y1 = max(int(box[3]) for box in boxes)
    return int(_paint(leaves, (x0, y0, x1, y1)).sum())


def _paint(
    leaves: list[Detection],
    crop: tuple[int, int, int, int],
) -> np.ndarray:
    """OR of ``leaves`` inside ``crop`` (full-frame, x2/y2 exclusive)."""
    x0, y0, x1, y1 = crop
    canvas = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), dtype=bool)
    if canvas.size == 0:
        return canvas
    for leaf in leaves:
        tx0, ty0, tx1, ty1 = (int(v) for v in leaf.tile_xyxy)
        ox0, oy0 = max(x0, tx0), max(y0, ty0)
        ox1, oy1 = min(x1, tx1), min(y1, ty1)
        if ox1 <= ox0 or oy1 <= oy0:
            continue
        bits = _tile_bits(leaf)
        canvas[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0] |= bits[
            oy0 - ty0 : oy1 - ty0, ox0 - tx0 : ox1 - tx0
        ]
    return canvas


def frame_mask(det: Detection) -> Image.Image | None:
    """Full-frame ``L`` mask of ``det``. None when it has no tile mask.

    A joined box has no mask of its own. The pixels come from its parts.
    """
    leaves = _mask_leaves(det)
    if not leaves:
        return None
    width = int(det.width or leaves[0].width or 0)
    height = int(det.height or leaves[0].height or 0)
    if width < 1 or height < 1:
        return None
    bits = _paint(leaves, (0, 0, width, height))
    if bits.shape != (height, width) or not bool(bits.any()):
        return None
    arr = np.zeros((height, width), dtype=np.uint8)
    arr[bits] = 255
    return Image.fromarray(arr, mode="L")


def _crop_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    return (
        max(0, int(math.floor(box[0]))),
        max(0, int(math.floor(box[1]))),
        min(int(width), int(math.ceil(box[2]))),
        min(int(height), int(math.ceil(box[3]))),
    )


def mask_ios(a: Detection, b: Detection) -> float | None:
    """``|A∩B| / min(|A|,|B|)`` on the smaller box, in full-frame pixels.

    None when either detection has no mask. A joined box uses its parts.
    """
    leaves_a = _mask_leaves(a)
    leaves_b = _mask_leaves(b)
    if not leaves_a or not leaves_b:
        return None
    area_a = _mask_area(leaves_a)
    area_b = _mask_area(leaves_b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    small = a if _box_area(a.box_xyxy) <= _box_area(b.box_xyxy) else b
    crop = _crop_box(small.box_xyxy, int(small.width), int(small.height))
    inter = int(np.logical_and(_paint(leaves_a, crop), _paint(leaves_b, crop)).sum())
    return inter / float(min(area_a, area_b))


def mask_union_bbox(dets: list[Detection]) -> tuple[float, float, float, float] | None:
    """Full-frame box of every foreground pixel. None if any member lacks a mask."""
    leaves: list[Detection] = []
    for det in dets:
        got = _mask_leaves(det)
        if got is None:
            return None
        leaves.extend(got)
    minx = miny = maxx = maxy = None
    for leaf in leaves:
        ys, xs = np.nonzero(_tile_bits(leaf))
        if len(xs) == 0:
            continue
        ox, oy = int(leaf.tile_xyxy[0]), int(leaf.tile_xyxy[1])
        x0, y0 = ox + int(xs.min()), oy + int(ys.min())
        x1, y1 = ox + int(xs.max()) + 1, oy + int(ys.max()) + 1
        minx = x0 if minx is None else min(minx, x0)
        miny = y0 if miny is None else min(miny, y0)
        maxx = x1 if maxx is None else max(maxx, x1)
        maxy = y1 if maxy is None else max(maxy, y1)
    if minx is None:
        return None
    return (float(minx), float(miny), float(maxx), float(maxy))


def _side_veto_pair(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    veto: SideVeto,
) -> bool:
    """True when the smaller box sticks out of the larger one and is comparable."""
    small, big = (a, b) if _box_area(a) <= _box_area(b) else (b, a)
    sw = max(1e-6, small[2] - small[0])
    sh = max(1e-6, small[3] - small[1])
    bw = big[2] - big[0]
    bh = big[3] - big[1]
    left_right = (max(0.0, big[0] - small[0]) + max(0.0, small[2] - big[2])) / sw
    top_bottom = (max(0.0, big[1] - small[1]) + max(0.0, small[3] - big[3])) / sh
    if bh >= bw:
        side = left_right
        ratio = sh / max(bh, 1e-6)
    else:
        side = top_bottom
        ratio = sw / max(bw, 1e-6)
    return (
        side > veto.out
        and _iou_xyxy(a, b) < veto.max_iou
        and ratio >= veto.min_length
    )


def _zero_vetoed_pairs(
    pool: list[Detection],
    spec: MergeSpec,
    arr,
    matrix,
) -> None:
    """Zero pairs the box metric would merge when the mask, or the side, says no.

    A pair with both masks follows ``mask_ios``. A pair missing a mask follows
    ``side_veto``. The matrix is SAHI's, so the boxes are already clipped.
    """
    veto = spec.side_veto
    floor = spec.mask_ios
    if veto is None and floor is None:
        return
    threshold = float(spec.threshold)
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            if float(matrix[i, j]) < threshold:
                continue
            if floor is not None:
                overlap = mask_ios(pool[i], pool[j])
                if overlap is not None:
                    if overlap < floor:
                        matrix[i, j] = 0.0
                        matrix[j, i] = 0.0
                    continue
            if veto is None:
                continue
            left = tuple(float(v) for v in arr[i, :4])
            right = tuple(float(v) for v in arr[j, :4])
            if _side_veto_pair(left, right, veto):
                matrix[i, j] = 0.0
                matrix[j, i] = 0.0


def _greedy_plan(
    pool: list[Detection],
    spec: MergeSpec,
) -> tuple[list, list[list[int]]]:
    """SAHI greedy merge plus the original index of each member, keeper first."""
    opl = ObjectPredictionList([_to_prediction(det) for det in pool])
    arr = opl.tonumpy()
    matrix = _compute_metric_matrix_torch(arr, spec.metric)
    _zero_vetoed_pairs(pool, spec, arr, matrix)
    threshold = float(spec.threshold)
    order = _score_tiebreak_order(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4])
    keep_to_merge = greedy_nmm_from_matrix(matrix, order, threshold)
    merged = list(_apply_merge(opl, keep_to_merge, spec.metric, threshold))
    groups = [[keep, *merged_into] for keep, merged_into in keep_to_merge.items()]
    return merged, groups


def _greedy_side_veto(pool: list[Detection], spec: MergeSpec) -> list:
    """SAHI's greedy merge with vetoed pairs zeroed in its own overlap matrix."""
    merged, _groups = _greedy_plan(pool, spec)
    return merged


def _merged_box(
    spec: MergeSpec,
    sahi_box: tuple[float, float, float, float],
    members: list[Detection],
) -> tuple[float, float, float, float]:
    """Box written for a merged group. A lone detection keeps SAHI's box."""
    if spec.mask_ios is None or len(members) < 2 or spec.mask_box == "sahi":
        return sahi_box
    if spec.mask_box == "winner":
        return max(members, key=lambda det: det.score).box_xyxy
    boxed = mask_union_bbox(members)
    if boxed is None:
        return sahi_box
    return boxed


def _merge_group(
    group: list[Detection],
    spec: MergeSpec,
    *,
    cut_guard: bool = False,
    stages: list[dict] | None = None,
) -> list[Detection]:
    if len(group) < 2:
        return list(group)
    if cut_guard:
        if spec.side_veto is not None:
            raise ValueError("side_veto and cut_guard are set together")
        if spec.mask_ios is not None:
            raise ValueError("mask_ios and cut_guard are set together")
        return _greedy_guarded(group, float(spec.threshold))
    groups: list[list[int]] | None = None
    if spec.side_veto is not None or spec.mask_ios is not None:
        kept_preds, groups = _greedy_plan(group, spec)
    else:
        merger_cls = _MERGERS[spec.type]
        merger = merger_cls(
            match_threshold=float(spec.threshold),
            match_metric=spec.metric,
            class_agnostic=False,
        )
        kept_preds = list(merger([_to_prediction(det) for det in group]))
    kept: list[Detection] = []
    used: set[int] = set()
    for index, pred in enumerate(kept_preds):
        members = [group[i] for i in groups[index]] if groups is not None else None
        xyxy = tuple(float(v) for v in pred.bbox.to_xyxy())
        if members is not None:
            xyxy = _merged_box(spec, xyxy, members)
        ranked = sorted(
            group,
            key=lambda det: _iou_xyxy(det.box_xyxy, xyxy),
            reverse=True,
        )
        source = next((det for det in ranked if det.det_id not in used), ranked[0])
        used.add(source.det_id)
        if _iou_xyxy(source.box_xyxy, xyxy) >= 0.999:
            kept.append(source)
        else:
            kept.append(
                replace(
                    source,
                    box_xyxy=xyxy,
                    score=float(pred.score.value),
                )
            )
    if stages is not None and groups is not None:
        for indexes in groups:
            for extra in indexes[1:]:
                _stage(stages, group[extra], "merge")
    return kept





def _retarget_crops(
    hosts_before: list[Detection],
    hosts_after: list[Detection],
    crops: list[Detection],
    *,
    threshold: float,
) -> list[Detection]:
    surviving = {host.det_id for host in hosts_after}
    mapping: dict[int, int | None] = {}
    for host in hosts_before:
        if host.det_id in surviving:
            mapping[host.det_id] = host.det_id
            continue
        if not hosts_after:
            mapping[host.det_id] = None
            continue
        best = max(
            hosts_after,
            key=lambda other: _iou_xyxy(host.box_xyxy, other.box_xyxy),
        )
        if _iou_xyxy(host.box_xyxy, best.box_xyxy) >= threshold:
            mapping[host.det_id] = best.det_id
        else:
            mapping[host.det_id] = None
    moved: list[Detection] = []
    for crop in crops:
        if crop.host_id is None:
            moved.append(crop)
            continue
        target = mapping.get(crop.host_id)
        if target is None:
            continue
        moved.append(replace(crop, host_id=target))
    return moved


_TILE_IOS = 0.75
_TILE_EDGE_TOL = 3.0
_TILE_SEEN_MARGIN = 8.0
_TILE_STRIP_IOU = 0.5
_TILE_COVER = 0.85
_FACING_EDGES = (
    ("bottom", "top"),
    ("top", "bottom"),
    ("right", "left"),
    ("left", "right"),
)


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _ios_inside(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> float:
    """Intersection over ``inner``. High means ``inner`` sits inside ``outer``."""
    area = _box_area(inner)
    if area <= 0.0:
        return 0.0
    ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / area


def _clip_box(
    box: tuple[float, float, float, float],
    region: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        max(box[0], region[0]),
        max(box[1], region[1]),
        min(box[2], region[2]),
        min(box[3], region[3]),
    )


def _cut_edges(
    box: tuple[float, float, float, float],
    tile: tuple[int, int, int, int],
    width: int,
    height: int,
) -> set[str]:
    """Interior tile edges the box is flush with. The frame border is not a cut."""
    edges: set[str] = set()
    if tile[0] > 0 and box[0] <= tile[0] + _TILE_EDGE_TOL:
        edges.add("left")
    if tile[1] > 0 and box[1] <= tile[1] + _TILE_EDGE_TOL:
        edges.add("top")
    if tile[2] < width and box[2] >= tile[2] - _TILE_EDGE_TOL:
        edges.add("right")
    if tile[3] < height and box[3] >= tile[3] - _TILE_EDGE_TOL:
        edges.add("bottom")
    return edges


def _window_saw_whole(
    box: tuple[float, float, float, float],
    tile: tuple[int, int, int, int],
    windows: list[tuple[int, int, int, int]],
    width: int,
    height: int,
) -> bool:
    """True when another tile window contains the box and clears each cut by 8 px.

    The full frame is not in ``windows``. A cut object that only the whole
    photo contains stays, so a missed full-frame detection does not delete it.
    """
    edges = _cut_edges(box, tile, width, height)
    if not edges:
        return False
    margin = _TILE_SEEN_MARGIN
    for window in windows:
        if window == tile:
            continue
        if not (
            window[0] <= box[0]
            and window[1] <= box[1]
            and window[2] >= box[2]
            and window[3] >= box[3]
        ):
            continue
        if all(
            (edge != "bottom" or window[3] >= box[3] + margin)
            and (edge != "top" or window[1] <= box[1] - margin)
            and (edge != "right" or window[2] >= box[2] + margin)
            and (edge != "left" or window[0] <= box[0] - margin)
            for edge in edges
        ):
            return True
    return False


def _union_covered(
    boxes: list[tuple[float, float, float, float]],
    bbox: tuple[float, float, float, float],
) -> float:
    """Share of ``bbox`` that the member boxes actually cover."""
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    if width <= 0.0 or height <= 0.0:
        return 1.0
    step = 4.0 if width >= 16.0 and height >= 16.0 else 1.0
    hit = 0
    total = 0
    y = bbox[1]
    while y < bbox[3]:
        x = bbox[0]
        while x < bbox[2]:
            total += 1
            if any(box[0] <= x < box[2] and box[1] <= y < box[3] for box in boxes):
                hit += 1
            x += step
        y += step
    return hit / total if total else 1.0


def _union_detection(members: list[Detection]) -> Detection:
    """One label for parts of the same object. The parts keep their own masks."""
    best = max(members, key=lambda det: det.score)
    boxes = [det.box_xyxy for det in members]
    leaves: list[Detection] = []
    for det in members:
        leaves.extend(det.parts if det.parts else (det,))
    return replace(
        best,
        box_xyxy=(
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        ),
        tile_xyxy=None,
        mask=None,
        parts=tuple(leaves),
    )


def _join_cut_tiles(
    tiles: list[Detection],
    *,
    strip_iou: float = _TILE_STRIP_IOU,
    cover: float = _TILE_COVER,
) -> tuple[list[Detection], int]:
    """Join boxes cut on facing tile edges when they agree in the overlap.

    Each cut side takes one partner. The joined box has to be filled by its
    parts, so a row of separate objects does not chain into one label.
    """
    if len(tiles) < 2:
        return list(tiles), 0
    width = int(tiles[0].width)
    height = int(tiles[0].height)
    edges = [
        _cut_edges(det.box_xyxy, det.tile_xyxy, width, height)
        if det.tile_xyxy is not None
        else set()
        for det in tiles
    ]
    candidates: list[tuple[float, int, int, str, str]] = []
    for i, left in enumerate(tiles):
        if left.tile_xyxy is None or not edges[i]:
            continue
        for j in range(i + 1, len(tiles)):
            right = tiles[j]
            if (
                right.tile_xyxy is None
                or right.tile_xyxy == left.tile_xyxy
                or not edges[j]
            ):
                continue
            strip = _clip_box(left.tile_xyxy, right.tile_xyxy)
            if strip[2] <= strip[0] or strip[3] <= strip[1]:
                continue
            agree = _iou_xyxy(
                _clip_box(left.box_xyxy, strip),
                _clip_box(right.box_xyxy, strip),
            )
            if agree < strip_iou:
                continue
            for left_edge, right_edge in _FACING_EDGES:
                if left_edge in edges[i] and right_edge in edges[j]:
                    candidates.append((agree, i, j, left_edge, right_edge))
    candidates.sort(reverse=True)
    owner = list(range(len(tiles)))
    members: dict[int, list[int]] = {i: [i] for i in range(len(tiles))}
    used_side: set[tuple[int, str]] = set()

    def _find(index: int) -> int:
        while owner[index] != index:
            owner[index] = owner[owner[index]]
            index = owner[index]
        return index

    for _agree, i, j, left_edge, right_edge in candidates:
        if (i, left_edge) in used_side or (j, right_edge) in used_side:
            continue
        keep = _find(i)
        gone = _find(j)
        if keep == gone:
            continue
        group = members[keep] + members[gone]
        boxes = [tiles[index].box_xyxy for index in group]
        bbox = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
        if _union_covered(boxes, bbox) < cover:
            continue
        used_side.add((i, left_edge))
        used_side.add((j, right_edge))
        for index in members[gone]:
            owner[index] = keep
        members[keep] = group
        del members[gone]
    joined: list[Detection] = []
    unions = 0
    for group in members.values():
        chosen = [tiles[index] for index in group]
        if len(chosen) == 1:
            joined.append(chosen[0])
            continue
        joined.append(_union_detection(chosen))
        unions += 1
    return joined, unions


def window_votes(
    detections: list[Detection],
    windows: list[tuple[int, int, int, int]],
    *,
    votes: int = 2,
    iou: float = 0.5,
    metric: str = "IOU",
) -> list[Detection]:
    """Drop a tile box that no second window confirms.

    A tile box stays when another window covers its center and detected the
    same class there, or when its center falls where only one window reaches,
    which is the edge of the photo. Full-frame boxes pass through.
    """
    needed = max(1, int(votes))
    kept: list[Detection] = []
    for det in detections:
        if det.source != "tile" or det.tile_xyxy is None or needed <= 1:
            kept.append(det)
            continue
        cx = (det.box_xyxy[0] + det.box_xyxy[2]) / 2.0
        cy = (det.box_xyxy[1] + det.box_xyxy[3]) / 2.0
        covering = [
            window
            for window in windows
            if window[0] <= cx < window[2] and window[1] <= cy < window[3]
        ]
        if len(covering) < needed:
            kept.append(det)
            continue
        support = 1
        for other in detections:
            if (
                other is det
                or other.class_name != det.class_name
                or other.tile_xyxy is None
                or other.tile_xyxy == det.tile_xyxy
            ):
                continue
            overlap = (
                _ios_smaller(det.box_xyxy, other.box_xyxy)
                if metric == "IOS"
                else _iou_xyxy(det.box_xyxy, other.box_xyxy)
            )
            if overlap >= iou:
                support += 1
        if support >= needed:
            kept.append(det)
    return kept


def _tile_hidden_by_full(
    det: Detection,
    full: list[Detection],
    mask_floor: float | None,
) -> bool:
    """A larger full box covers this tile. With masks, the mask has to agree."""
    for other in full:
        if _box_area(other.box_xyxy) <= _box_area(det.box_xyxy):
            continue
        if _ios_inside(det.box_xyxy, other.box_xyxy) < _TILE_IOS:
            continue
        if mask_floor is None:
            return True
        overlap = mask_ios(det, other)
        if overlap is None or overlap + 1e-9 >= mask_floor:
            return True
    return False


def _apply_tile_rules(
    group: list[Detection],
    resolved: ResolvedLabeling,
    *,
    contain: bool = True,
    strip_iou: float = _TILE_STRIP_IOU,
    cover: float = _TILE_COVER,
    mask_floor: float | None = None,
    stages: list[dict] | None = None,
) -> tuple[list[Detection], dict[str, int]]:
    """Drop fragments a window already saw, then join what no tile can hold.

    Runs after keep and before NMS. Does not modify ``group``. ``contain=False``
    skips the rule that drops a tile box sitting inside a larger full-frame box,
    so the merge sees both sources the way SAHI's single merge does.
    """
    stats = {"dropped": 0, "unions": 0}
    if not resolved.use_sahi:
        return list(group), stats
    tiles = [
        det
        for det in group
        if det.source == "tile" and det.tile_xyxy is not None and det.width and det.height
    ]
    tile_ids = {id(det) for det in tiles}
    rest = [det for det in group if id(det) not in tile_ids]
    if not tiles:
        return list(group), stats
    if resolved.include_full and contain:
        full = [det for det in rest if det.source == "full"]
        kept: list[Detection] = []
        for det in tiles:
            if _tile_hidden_by_full(det, full, mask_floor):
                stats["dropped"] += 1
                _stage(stages, det, "tile_contain")
                continue
            kept.append(det)
        tiles = kept
    if tiles:
        windows = slice_windows(
            int(tiles[0].width),
            int(tiles[0].height),
            int(resolved.slice_size),
            float(resolved.overlap),
        )
        kept = []
        for det in tiles:
            if _window_saw_whole(
                det.box_xyxy,
                det.tile_xyxy,
                windows,
                int(det.width),
                int(det.height),
            ):
                stats["dropped"] += 1
                _stage(stages, det, "fragment")
                continue
            kept.append(det)
        tiles = kept
    tiles, unions = _join_cut_tiles(tiles, strip_iou=strip_iou, cover=cover)
    stats["unions"] = unions
    return rest + tiles, stats


def filter_detections(
    detections: list[Detection],
    resolved: ResolvedLabeling,
    *,
    host_class: str | None = None,
    tile_stats: dict[str, int] | None = None,
    merge: bool = True,
    contain: bool = True,
    stages: list[dict] | None = None,
) -> list[Detection]:
    """keep → tile rules → edge_confirm → merge → crop retarget → geometry → crop drop.

    ``merge=False`` stops before NMS and geometry.
    """
    by_class: dict[str, list[Detection]] = {}
    for det in detections:
        by_class.setdefault(det.class_name, []).append(det)

    filtered: dict[str, list[Detection]] = {}
    totals = {"dropped": 0, "unions": 0}
    for name, group in by_class.items():
        rule = resolved.rule(name)
        if resolved.use_sahi and resolved.include_full:
            if rule.sources == "tiles":
                group = [det for det in group if det.source != "full"]
            elif rule.sources == "full":
                group = [det for det in group if det.source != "tile"]
        kept_score: list[Detection] = []
        for det in group:
            if det.score + 1e-9 >= rule.keep_confidence:
                kept_score.append(det)
            else:
                _stage(stages, det, "keep")
        group = kept_score
        if rule.small_side is not None and rule.small_score is not None:
            group = [
                det
                for det in group
                if max(det.box_xyxy[2] - det.box_xyxy[0], det.box_xyxy[3] - det.box_xyxy[1])
                + 1e-9
                >= rule.small_side
                or det.score + 1e-9 >= rule.small_score
            ]
        if rule.votes > 1 and resolved.use_sahi and group:
            windows = slice_windows(
                int(group[0].width),
                int(group[0].height),
                int(resolved.slice_size),
                float(resolved.overlap),
            )
            voted = window_votes(
                group,
                windows,
                votes=rule.votes,
                metric=rule.vote_metric,
            )
            alive = {id(det) for det in voted}
            for det in group:
                if id(det) not in alive:
                    _stage(stages, det, "vote")
            group = voted
        mask_floor = None if rule.merge is None else rule.merge.mask_ios
        group, stats = _apply_tile_rules(
            group,
            resolved,
            contain=contain,
            strip_iou=_TILE_STRIP_IOU if rule.strip_iou is None else rule.strip_iou,
            cover=_TILE_COVER if rule.tile_cover is None else rule.tile_cover,
            mask_floor=mask_floor,
            stages=stages,
        )
        totals["dropped"] += stats["dropped"]
        totals["unions"] += stats["unions"]
        if rule.edge_confirm:
            group = [det for det in group if _edge_confirmed(det, group)]
        filtered[name] = group
    if tile_stats is not None:
        tile_stats["dropped"] = totals["dropped"]
        tile_stats["unions"] = totals["unions"]

    crops = [
        det
        for group in filtered.values()
        for det in group
        if det.source == "crop"
    ]
    rest = {
        name: [det for det in group if det.source != "crop"]
        for name, group in filtered.items()
    }
    if not merge:
        return [det for group in rest.values() for det in group]
    merged: dict[str, list[Detection]] = {}
    for name, group in rest.items():
        spec = resolved.merge_for(name)
        merged[name] = (
            group
            if spec is None
            else _merge_group(
                group,
                spec,
                cut_guard=resolved.rule(name).cut_guard,
                stages=stages,
            )
        )

    if host_class:
        host_before = list(rest.get(host_class, []))
        host_after = merged.get(host_class, [])
        threshold = 0.5
        spec = resolved.merge_for(host_class)
        if spec is not None:
            threshold = spec.threshold
        crops = _retarget_crops(
            host_before, host_after, crops, threshold=threshold
        )

    crops_by_class: dict[str, list[Detection]] = {}
    for det in crops:
        crops_by_class.setdefault(det.class_name, []).append(det)
    for name, group in crops_by_class.items():
        spec = resolved.merge_for(name)
        crops_by_class[name] = (
            group
            if spec is None
            else _merge_group(
                group,
                spec,
                cut_guard=resolved.rule(name).cut_guard,
                stages=stages,
            )
        )

    combined: list[Detection] = []
    names = list(dict.fromkeys(list(merged) + list(crops_by_class)))
    for name in names:
        rule = resolved.rule(name)
        for det in merged.get(name, []) + crops_by_class.get(name, []):
            if not _passes_geometry(det.box_xyxy, rule.geometry, det.width, det.height):
                continue
            if not _passes_solidity(det, rule.geometry):
                continue
            combined.append(det)

    if host_class:
        alive = {
            det.det_id
            for det in combined
            if det.class_name == host_class and det.source != "crop"
        }
        combined = [
            det
            for det in combined
            if det.source != "crop" or det.host_id is None or det.host_id in alive
        ]
    return combined


def format_yolo_save(
    class_id: int,
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> str:
    """SaveYOLOLabels conversion: 1 px minimum, clamp to [0, 1], 6 decimals."""
    x0, y0, x1, y1 = box
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    cx = max(0.0, min(1.0, ((x0 + x1) / 2.0) / width))
    cy = max(0.0, min(1.0, ((y0 + y1) / 2.0) / height))
    nw = max(1e-6, min(1.0, bw / width))
    nh = max(1e-6, min(1.0, bh / height))
    return f"{int(class_id)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def format_yolo_sahi(
    class_id: int,
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> str | None:
    """SAHI ``predictions_to_yolo`` conversion. Drops boxes under 1 px."""
    x0, y0, x1, y1 = box
    x0 = min(max(0.0, x0), float(width))
    y0 = min(max(0.0, y0), float(height))
    x1 = min(max(0.0, x1), float(width))
    y1 = min(max(0.0, y1), float(height))
    bw = x1 - x0
    bh = y1 - y0
    if bw < 1.0 or bh < 1.0:
        return None
    cx = ((x0 + x1) / 2.0) / width
    cy = ((y0 + y1) / 2.0) / height
    return f"{int(class_id)} {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}"


def detections_to_yolo(
    detections: list[Detection],
    *,
    style: str,
) -> tuple[list[str], list[float | None]]:
    """YOLO lines plus a score aligned to each kept line.

    SAHI sorts by class, then top, then left, matching ``predictions_to_yolo``.
    Full-frame keeps phrase order, which is how SaveYOLOLabels appends.
    """
    ordered = list(detections)
    if style == "sahi":
        ordered.sort(
            key=lambda det: (
                det.class_id,
                det.box_xyxy[1],
                det.box_xyxy[0],
            )
        )
    lines: list[str] = []
    scores: list[float | None] = []
    for det in ordered:
        width = max(1, det.width)
        height = max(1, det.height)
        if style == "sahi":
            line = format_yolo_sahi(det.class_id, det.box_xyxy, width, height)
        else:
            line = format_yolo_save(det.class_id, det.box_xyxy, width, height)
        if line is None:
            continue
        lines.append(line)
        scores.append(float(det.score))
    return lines, scores


def _font(size: int = 16):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def commit_frame(
    detections: list[Detection],
    *,
    stem: str,
    width: int,
    height: int,
    class_names: list[str],
    resolved: ResolvedLabeling,
    pack,
    complete_absence: bool,
    style: str,
    raw_path: Path | None,
    saturated: list[dict],
) -> tuple[list[str], dict]:
    """Write one raw line, filter, optionally complete absence, return YOLO."""
    if raw_path is not None:
        append_raw_record(
            raw_path,
            {
                "file": stem,
                "width": int(width),
                "height": int(height),
                "detections": [det.to_json() for det in detections],
                "saturated": saturated,
            },
        )
    host = (pack.absence.host_class or "") if pack is not None else ""
    tile_stats: dict[str, int] = {}
    kept = filter_detections(
        detections,
        resolved,
        host_class=host or None,
        tile_stats=tile_stats,
    )
    lines, scores = detections_to_yolo(kept, style=style)
    if complete_absence:
        lines, stats = complete_absence_labels(
            lines, class_names, pack, scores=scores
        )
    else:
        stats = {
            "n_dropped": 0,
            "n_invented": 0,
            "n_hosts_pruned": 0,
            "flagged": False,
        }
    stats["tile_dropped"] = int(tile_stats.get("dropped", 0))
    stats["tile_unions"] = int(tile_stats.get("unions", 0))
    return lines, stats


def detection_label(index: int, det: Detection) -> str:
    """Raw-list index, class, and score. The index is what a review JSON cites."""
    return f"{index} {det.class_name} {det.score:.2f}"


def _as_index(value: Any, *, limit: int, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be an integer index")
    if value < 0 or value >= limit:
        raise ValueError(f"{where} index {value} is outside 0..{limit - 1}")
    return value


def apply_frame_review(
    detections: list[Detection],
    ops: dict[str, Any],
    *,
    class_names: list[str],
) -> list[Detection]:
    """``clear``, ``drop``, and ``unite`` on the raw list, before filters.

    Indexes are positions in ``detections``. They are applied together, so a
    later operation does not renumber the earlier ones.
    """
    unknown = set(ops) - {"clear", "drop", "unite"}
    if unknown:
        raise ValueError(f"unknown review keys: {sorted(unknown)}")
    known = set(class_names)
    clear = ops.get("clear") or []
    if not isinstance(clear, list) or any(not isinstance(name, str) for name in clear):
        raise ValueError("clear must be a list of class names")
    missing = [name for name in clear if name not in known]
    if missing:
        raise ValueError(f"clear names classes that are not in this run: {missing}")
    cleared = set(clear)
    limit = len(detections)
    drop_raw = ops.get("drop") or []
    if not isinstance(drop_raw, list):
        raise ValueError("drop must be a list of indexes")
    drop = [_as_index(value, limit=limit, where="drop") for value in drop_raw]
    unite_raw = ops.get("unite") or []
    if not isinstance(unite_raw, list):
        raise ValueError("unite must be a list of index groups")
    groups: list[list[int]] = []
    for group in unite_raw:
        if not isinstance(group, list) or len(group) < 2:
            raise ValueError("each unite group needs at least two indexes")
        groups.append(
            [_as_index(value, limit=limit, where="unite") for value in group]
        )
    used: dict[int, str] = {}
    for index in drop:
        if detections[index].class_name in cleared:
            raise ValueError(
                f"index {index} is {detections[index].class_name}, which this file clears"
            )
        if index in used:
            raise ValueError(f"index {index} is used more than once")
        used[index] = "drop"
    owner: dict[int, int] = {}
    for group_id, group in enumerate(groups):
        if len(set(group)) != len(group):
            raise ValueError(f"unite group {group} repeats an index")
        classes = {detections[index].class_name for index in group}
        if len(classes) != 1:
            raise ValueError(f"unite group {group} mixes classes: {sorted(classes)}")
        if classes & cleared:
            raise ValueError(
                f"unite group {group} is {next(iter(classes))}, which this file clears"
            )
        for index in group:
            if index in used:
                raise ValueError(f"index {index} is used more than once")
            used[index] = "unite"
            owner[index] = group_id
    written: set[int] = set()
    kept: list[Detection] = []
    for index, det in enumerate(detections):
        if det.class_name in cleared or index in drop:
            continue
        group_id = owner.get(index)
        if group_id is None:
            kept.append(det)
            continue
        if group_id in written:
            continue
        members = [detections[item] for item in groups[group_id]]
        best = max(members, key=lambda item: item.score)
        boxes = [item.box_xyxy for item in members]
        kept.append(
            replace(
                best,
                det_id=min(groups[group_id]),
                box_xyxy=(
                    min(box[0] for box in boxes),
                    min(box[1] for box in boxes),
                    max(box[2] for box in boxes),
                    max(box[3] for box in boxes),
                ),
                score=best.score,
            )
        )
        written.add(group_id)
    return kept


def review_for_records(
    payload: dict[str, Any],
    records: list[dict],
    *,
    parent: Path,
) -> dict[str, dict[str, Any]]:
    """Map each raw stem to its review ops. Fail if the file is for another run."""
    declared = payload.get("parent_run")
    parent = parent.resolve()
    allowed = {parent.name, str(parent)}
    if declared not in allowed:
        raise ValueError(
            f"review parent_run {declared!r} does not match {parent.name}"
        )
    images = payload.get("images")
    if not isinstance(images, dict):
        raise ValueError("review images must be an object")
    extra = set(payload) - {"parent_run", "images"}
    if extra:
        raise ValueError(f"unknown review keys: {sorted(extra)}")
    stems = {str(record["file"]) for record in records}
    by_stem: dict[str, dict[str, Any]] = {}
    for key, ops in images.items():
        stem = Path(str(key)).stem
        if stem not in stems:
            raise ValueError(f"review names an image that is not in the run: {key}")
        if stem in by_stem:
            raise ValueError(f"review names {stem} more than once")
        if not isinstance(ops, dict):
            raise ValueError(f"review for {key} must be an object")
        by_stem[stem] = ops
    return by_stem


def write_score_overlay(
    image_path: Path,
    detections: list[Detection],
    keep_for_class: dict[str, float],
    out_path: Path,
) -> None:
    """Draw every raw box with its raw-list index. Boxes under ``keep`` are gray."""
    with Image.open(image_path) as source:
        canvas = source.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _font(16)
    for index, det in enumerate(detections):
        keep = keep_for_class.get(det.class_name, 0.0)
        held = det.score < keep
        color = _HELD_BACK if held else _PALETTE[det.class_id % len(_PALETTE)]
        x0, y0, x1, y1 = det.box_xyxy
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        label = detection_label(index, det)
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        ty = max(0, y0 - th - 4)
        draw.rectangle([x0, ty, x0 + tw + 6, ty + th + 4], fill=color)
        draw.text((x0 + 3, ty + 2), label, fill=(0, 0, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def write_score_overlays(
    images_dir: Path,
    raw_path: Path,
    out_dir: Path,
    keep_for_class: dict[str, float],
) -> int:
    """One ``*_scores.jpg`` per raw record. Returns how many were written."""
    n = 0
    for record in read_raw_detections(raw_path):
        stem = str(record["file"])
        matches = [
            path
            for path in Path(images_dir).iterdir()
            if path.stem == stem and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        if not matches:
            continue
        width = int(record["width"])
        height = int(record["height"])
        dets = [
            detection_from_json(item, width=width, height=height)
            for item in record.get("detections") or []
        ]
        write_score_overlay(
            matches[0],
            dets,
            keep_for_class,
            Path(out_dir) / f"{stem}_scores.jpg",
        )
        n += 1
    return n


def _paste_mask(
    canvas: Image.Image,
    mask: Image.Image,
    tile_xyxy: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> None:
    """Blend one tile mask onto the frame. The mask stays inside its tile."""
    x0, y0, x1, y1 = (int(v) for v in tile_xyxy)
    tw = max(1, x1 - x0)
    th = max(1, y1 - y0)
    if mask.size != (tw, th):
        mask = mask.resize((tw, th), Image.NEAREST)
    alpha = Image.new("L", canvas.size, 0)
    alpha.paste(mask.point(lambda p: 140 if p > 127 else 0), (x0, y0))
    color_layer = Image.new("RGB", canvas.size, color)
    blended = Image.composite(color_layer, canvas, alpha)
    canvas.paste(blended)


def write_mask_overlay(
    image_path: Path,
    detections: list[Detection],
    out_path: Path,
    *,
    labels: bool = True,
) -> int:
    """Paint kept masks in list order. A detection without a mask gets a rectangle.

    With ``labels``, the number is the index in ``detections`` plus the score,
    the same order as the exported labels. ``labels=False`` leaves only the
    color. Returns how many detections fell back to a rectangle.
    """
    with Image.open(image_path) as source:
        canvas = source.convert("RGB").copy()
    fallback = 0
    labeled: list[tuple[int, Detection]] = []
    for index, det in enumerate(detections):
        pieces = [
            part
            for part in (det.parts or (det,))
            if part.mask is not None and part.tile_xyxy is not None
        ]
        if pieces:
            color = _MASK_PALETTE[index % len(_MASK_PALETTE)]
            for part in pieces:
                _paste_mask(canvas, part.mask, part.tile_xyxy, color)
        else:
            fallback += 1
        labeled.append((index, det))
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for index, det in labeled:
        has_mask = det.mask is not None or any(
            part.mask is not None for part in det.parts
        )
        color = _HELD_BACK if not has_mask else _MASK_PALETTE[index % len(_MASK_PALETTE)]
        x0, y0, x1, y1 = det.box_xyxy
        if not has_mask:
            draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        if not labels:
            continue
        label = f"{index} {det.score:.2f}"
        cx = int((x0 + x1) / 2)
        cy = int((y0 + y1) / 2)
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        tx = max(0, cx - tw // 2)
        ty = max(0, cy - th // 2)
        draw.rectangle([tx, ty, tx + tw + 4, ty + th + 2], fill=color)
        draw.text((tx + 2, ty + 1), label, fill=(0, 0, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return fallback
