"""Complete ontology co-labels driven by pluggable absence_rules.

SAM3 cannot detect negative / absence classes (e.g. no-vest). Rules come from
bridge packs (``bridges/*.json`` → ``absence_rules``). With no rules, this is a no-op.

Built-in geometric helpers:
  - ensure_person_for: invent a person box from a head/gear detection
  - infer_absence + box_from=torso_from_anchor: invent absence box on anchor torso
  - infer_absence + box_from=copy_anchor: copy the anchor box as the absence class
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lib.synonyms import AbsenceRules, BridgePack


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


def _torso_from_anchor(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    nh = max(0.02, h * 0.55)
    nw = max(0.02, min(1.0, w * 0.85))
    ncy = max(nh / 2.0, min(1.0 - nh / 2.0, cy - h * 0.12))
    ncx = max(nw / 2.0, min(1.0 - nw / 2.0, cx))
    return ncx, ncy, nw, nh


def complete_absence_labels(
    lines: list[str],
    class_names: list[str],
    rules: "AbsenceRules | BridgePack | None" = None,
    *,
    iou_thr: float | None = None,
) -> list[str]:
    """Apply pluggable absence rules. No-op when rules are empty / None.

    ``rules`` may be an ``AbsenceRules`` instance or a ``BridgePack`` (uses
    ``.absence``). Legacy call ``complete_absence_labels(lines, names)`` with
    no rules is a no-op (object-agnostic default).
    """
    absence: AbsenceRules | None
    if rules is None:
        return [ln.strip() for ln in lines if ln.strip()]
    # BridgePack duck-type
    if hasattr(rules, "absence"):
        absence = rules.absence  # type: ignore[assignment]
    else:
        absence = rules  # type: ignore[assignment]

    if not absence.ensure_person_for and not absence.infer_absence:
        return [ln.strip() for ln in lines if ln.strip()]

    thr = float(iou_thr if iou_thr is not None else absence.iou_thr)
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
    person_name = absence.person_class
    person_list = boxes_of(person_name)

    if person_name in name_to_id and absence.ensure_person_for:
        pid = name_to_id[person_name]
        for pname in absence.ensure_person_for:
            for cx, cy, w, h in boxes_of(pname):
                xyxy = _cxcywh_to_xyxy(cx, cy, w, h)
                has_person = any(
                    _iou_xyxy(xyxy, _cxcywh_to_xyxy(*pb)) >= thr for pb in person_list
                )
                if not has_person:
                    ncx, ncy, nw, nh = _person_from_head(cx, cy, w, h)
                    out.append(f"{pid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
                    person_list.append((ncx, ncy, nw, nh))

    for rule in absence.infer_absence:
        if rule.anchor not in name_to_id or rule.absence not in name_to_id:
            continue
        if rule.presence not in name_to_id:
            continue
        abs_id = name_to_id[rule.absence]
        presence_xyxy = [_cxcywh_to_xyxy(*b) for b in boxes_of(rule.presence)]
        absence_xyxy = [_cxcywh_to_xyxy(*b) for b in boxes_of(rule.absence)]
        # Refresh anchor list after ensure_person (person_list may have grown)
        anchors = person_list if rule.anchor == person_name else boxes_of(rule.anchor)
        for cx, cy, w, h in anchors:
            a_xyxy = _cxcywh_to_xyxy(cx, cy, w, h)
            has_presence = any(_iou_xyxy(a_xyxy, v) >= thr for v in presence_xyxy)
            already = any(_iou_xyxy(a_xyxy, nv) >= thr for nv in absence_xyxy)
            if has_presence or already:
                continue
            if rule.box_from == "copy_anchor":
                tcx, tcy, tw, th = cx, cy, w, h
            else:
                tcx, tcy, tw, th = _torso_from_anchor(cx, cy, w, h)
            out.append(f"{abs_id} {tcx:.6f} {tcy:.6f} {tw:.6f} {th:.6f}")
            absence_xyxy.append(_cxcywh_to_xyxy(tcx, tcy, tw, th))

    return out
