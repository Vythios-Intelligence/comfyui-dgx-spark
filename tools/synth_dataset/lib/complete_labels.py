"""Complete ontology co-labels for PPE-style datasets.

Rules (only when the class names exist in the local YOLO class list):
  - Every no-helmet / helmet / vest / no-vest should have an overlapping person.
  - Every person without an overlapping vest gets a no-vest torso box.
Presence classes come from the detector; no-vest is inferred (no safe SAM3 bridge).
"""

from __future__ import annotations


def _cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    return cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _parse_detect_line(line: str) -> tuple[int, float, float, float, float] | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        # detect: cls cx cy w h  OR seg: cls x1 y1 ... → bbox from polygon
        cls_id = int(float(parts[0]))
        coords = [float(x) for x in parts[1:]]
        if len(coords) == 4:
            return cls_id, coords[0], coords[1], coords[2], coords[3]
        if len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[0::2], coords[1::2]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0:
                return None
            return cls_id, x0 + w / 2, y0 + h / 2, w, h
        return None
    except ValueError:
        return None


def _person_from_head(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    nw = max(0.03, min(1.0, w * 2.2))
    nh = max(0.06, min(1.0, h * 6.0))
    ncy = min(1.0 - nh / 2.0, cy + nh * 0.28)
    ncx = max(nw / 2.0, min(1.0 - nw / 2.0, cx))
    return ncx, ncy, nw, nh


def _person_torso_cxcywh(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    nh = max(0.02, h * 0.55)
    nw = max(0.02, min(1.0, w * 0.85))
    ncy = max(nh / 2.0, min(1.0 - nh / 2.0, cy - h * 0.12))
    ncx = max(nw / 2.0, min(1.0 - nw / 2.0, cx))
    return ncx, ncy, nw, nh


def complete_absence_labels(
    lines: list[str],
    class_names: list[str],
    *,
    iou_thr: float = 0.05,
) -> list[str]:
    """Return label lines with person / no-vest co-labels completed."""
    name_to_id = {n: i for i, n in enumerate(class_names)}
    parsed: list[tuple[int, float, float, float, float]] = []
    for ln in lines:
        p = _parse_detect_line(ln.strip())
        if p is not None and 0 <= p[0] < len(class_names):
            parsed.append(p)

    def boxes_of(name: str) -> list[tuple[float, float, float, float]]:
        if name not in name_to_id:
            return []
        cid = name_to_id[name]
        return [(cx, cy, w, h) for c, cx, cy, w, h in parsed if c == cid]

    out = [ln.strip() for ln in lines if ln.strip()]
    person_list = boxes_of("person")
    vest_xyxy = [_cxcywh_to_xyxy(*b) for b in boxes_of("vest")]
    no_vest_xyxy = [_cxcywh_to_xyxy(*b) for b in boxes_of("no-vest")]

    if "person" in name_to_id:
        pid = name_to_id["person"]
        for pname in ("no-helmet", "helmet", "vest", "no-vest"):
            for cx, cy, w, h in boxes_of(pname):
                xyxy = _cxcywh_to_xyxy(cx, cy, w, h)
                has_person = any(
                    _iou_xyxy(xyxy, _cxcywh_to_xyxy(*pb)) >= iou_thr for pb in person_list
                )
                if not has_person:
                    ncx, ncy, nw, nh = _person_from_head(cx, cy, w, h)
                    out.append(f"{pid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
                    person_list.append((ncx, ncy, nw, nh))

    if "person" in name_to_id and "no-vest" in name_to_id:
        nvid = name_to_id["no-vest"]
        for cx, cy, w, h in person_list:
            p_xyxy = _cxcywh_to_xyxy(cx, cy, w, h)
            has_vest = any(_iou_xyxy(p_xyxy, v) >= iou_thr for v in vest_xyxy)
            already = any(_iou_xyxy(p_xyxy, nv) >= iou_thr for nv in no_vest_xyxy)
            if not has_vest and not already:
                tcx, tcy, tw, th = _person_torso_cxcywh(cx, cy, w, h)
                out.append(f"{nvid} {tcx:.6f} {tcy:.6f} {tw:.6f} {th:.6f}")
                no_vest_xyxy.append(_cxcywh_to_xyxy(tcx, tcy, tw, th))

    return out
