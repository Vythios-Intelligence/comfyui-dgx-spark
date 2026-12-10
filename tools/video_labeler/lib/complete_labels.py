"""Complete ontology co-labels driven by pluggable absence_rules.

SAM3 cannot detect negative / absence classes (e.g. no-vest). Rules come from
bridge packs (``bridges/*.json`` → ``absence_rules``). With no host_class and
no infer_absence, this is a no-op.

Pipeline when host_class is set:
  match attachments contained in real hosts → invent a host for every
  orphan in ensure_host_for → drop invented hosts that overlap a kept
  host → optional bare_host_min_score → drop attachments whose host was
  removed → infer_absence → mutex hygiene.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lib.synonyms import AbsenceRules, BridgePack, HostGeom


def _cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    return cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0


def _containment_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Fraction of box ``a`` that lies inside box ``b``."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    if area_a <= 0.0:
        return 0.0
    return inter / area_a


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


def _scale_anchor(
    cx: float,
    cy: float,
    w: float,
    h: float,
    *,
    scale_w: float = 1.0,
    scale_h: float = 1.0,
    shift_y: float = 0.0,
    shift_ref: str = "old_h",
) -> tuple[float, float, float, float]:
    """Expand/shrink a box; ``shift_ref`` is ``old_h`` or ``new_h``."""
    nw = max(1e-6, min(1.0, w * scale_w))
    nh = max(1e-6, min(1.0, h * scale_h))
    if shift_ref == "new_h":
        ncy = cy + nh * shift_y
    else:
        ncy = cy + h * shift_y
    ncy = max(nh / 2.0, min(1.0 - nh / 2.0, ncy))
    ncx = max(nw / 2.0, min(1.0 - nw / 2.0, cx))
    return ncx, ncy, nw, nh


def _fmt(cid: int, cx: float, cy: float, w: float, h: float) -> str:
    return f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _box_area(cx: float, cy: float, w: float, h: float) -> float:
    return max(0.0, w) * max(0.0, h)


def _iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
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


def _host_attachment_count(
    host: tuple[float, float, float, float],
    attachments: list[tuple[float, float, float, float]],
    thr: float,
) -> int:
    hxy = _cxcywh_to_xyxy(*host)
    return sum(1 for a in attachments if _containment_xyxy(_cxcywh_to_xyxy(*a), hxy) >= thr)


def _drop_overlapping_invented(
    hosts: list[tuple],
    *,
    iou_thr: float,
) -> tuple[list[tuple], int]:
    """Drop invented hosts that overlap a kept host. Detected hosts stay.

    ``hosts`` items are ``(cid, cx, cy, w, h, score, invented)``.
    """
    if iou_thr <= 0.0 or len(hosts) <= 1:
        return list(hosts), 0
    detected = [h for h in hosts if not h[6]]
    invented = [h for h in hosts if h[6]]
    kept = list(detected)
    dropped = 0
    for host in invented:
        hxy = _cxcywh_to_xyxy(*host[1:5])
        if any(
            _iou_xyxy(hxy, _cxcywh_to_xyxy(*other[1:5])) >= iou_thr
            for other in kept
        ):
            dropped += 1
            continue
        kept.append(host)
    return kept, dropped


def _hygiene(
    boxes: list[tuple[int, float, float, float, float]],
    class_names: list[str],
    mutex_pairs: list[tuple[str, str]],
) -> list[tuple[int, float, float, float, float]]:
    """Drop the smaller box when a bridge mutex pair overlaps.

    Area and nesting are not filtered here. A campaign that wants either
    writes it in the label policy.
    """
    collapsed = list(boxes)

    # Mutex: for each pair, if boxes overlap by containment, keep larger area
    name_to_id = {n: i for i, n in enumerate(class_names)}
    drop_idx: set[int] = set()
    indexed = list(enumerate(collapsed))
    for a_name, b_name in mutex_pairs:
        aid = name_to_id.get(a_name)
        bid = name_to_id.get(b_name)
        if aid is None or bid is None:
            continue
        for i, bi in indexed:
            if i in drop_idx or bi[0] != aid:
                continue
            a_xy = _cxcywh_to_xyxy(*bi[1:])
            for j, bj in indexed:
                if j in drop_idx or j == i or bj[0] != bid:
                    continue
                b_xy = _cxcywh_to_xyxy(*bj[1:])
                if (
                    _containment_xyxy(a_xy, b_xy) >= 0.3
                    or _containment_xyxy(b_xy, a_xy) >= 0.3
                ):
                    if _box_area(*bi[1:]) >= _box_area(*bj[1:]):
                        drop_idx.add(j)
                    else:
                        drop_idx.add(i)
                        break
    return [b for i, b in indexed if i not in drop_idx]


def complete_absence_labels(
    lines: list[str],
    class_names: list[str],
    rules: "AbsenceRules | BridgePack | None" = None,
    *,
    contain_thr: float | None = None,
    scores: list[float | None] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Apply pluggable absence / host rules. Returns (lines, stats).

    No-op when rules are empty / None or host_class is unset and there are
    no infer_absence rules. ``scores`` aligns with ``lines`` (blank lines
    included) and is only used for ``bare_host_min_score``.
    """
    empty_stats: dict[str, Any] = {
        "n_dropped": 0,
        "n_invented": 0,
        "n_hosts_pruned": 0,
        "flagged": False,
    }
    if rules is None:
        return [ln.strip() for ln in lines if ln.strip()], empty_stats

    pack: BridgePack | None = None
    if hasattr(rules, "absence"):
        pack = rules  # type: ignore[assignment]
        absence = rules.absence  # type: ignore[union-attr]
    else:
        absence = rules  # type: ignore[assignment]

    has_host = bool(absence.host_class)
    if (
        not has_host
        and not absence.infer_absence
        and not absence.ensure_host_for
        and not absence.require_host_containment
    ):
        return [ln.strip() for ln in lines if ln.strip()], empty_stats

    chosen_thr = contain_thr if contain_thr is not None else absence.contain_thr
    if chosen_thr is None:
        raise ValueError("absence rules need contain_thr")
    thr = float(chosen_thr)
    if scores is not None and len(scores) != len(lines):
        raise ValueError(
            f"scores length {len(scores)} != lines length {len(lines)}"
        )
    name_to_id = {n: i for i, n in enumerate(class_names)}
    # cid, cx, cy, w, h, score, invented
    parsed: list[tuple] = []
    for index, ln in enumerate(lines):
        raw_ln = ln.strip()
        if not raw_ln:
            continue
        p = _parse_detect_line(raw_ln)
        if p is None or not (0 <= p[0] < len(class_names)):
            continue
        score = None if scores is None else scores[index]
        parsed.append((*p, score, False))

    def boxes_of(
        name: str,
        pool: list | None = None,
    ) -> list[tuple[float, float, float, float]]:
        if name not in name_to_id:
            return []
        cid = name_to_id[name]
        src = pool if pool is not None else parsed
        return [(b[1], b[2], b[3], b[4]) for b in src if b[0] == cid]

    host_name = absence.host_class
    host_id = name_to_id.get(host_name) if host_name else None
    require = set(absence.require_host_containment)
    ensure = dict(absence.ensure_host_for)

    # Start with all detections
    working = list(parsed)
    n_dropped = 0
    n_invented = 0
    flagged = False

    if has_host and host_id is not None and (require or ensure):
        real_hosts = boxes_of(host_name, working)

        def contained_in_host(cx: float, cy: float, w: float, h: float) -> bool:
            xyxy = _cxcywh_to_xyxy(cx, cy, w, h)
            return any(
                _containment_xyxy(xyxy, _cxcywh_to_xyxy(*hb)) >= thr
                for hb in real_hosts
            )

        kept: list[tuple] = []
        orphans: list[tuple[tuple, str]] = []
        for b in working:
            cname = class_names[b[0]]
            if cname == host_name:
                kept.append(b)
                continue
            if cname not in require and cname not in ensure:
                kept.append(b)
                continue
            if contained_in_host(*b[1:5]):
                kept.append(b)
            else:
                orphans.append((b, cname))

        inventable = [item for item in orphans if item[1] in ensure]
        other_orphans = [item for item in orphans if item[1] not in ensure]
        for box, cname in inventable:
            cid, cx, cy, w, h, score, _invented = box
            geom = ensure[cname]
            if geom.box_from == "copy_anchor":
                ncx, ncy, nw, nh = cx, cy, w, h
            else:
                ncx, ncy, nw, nh = _scale_anchor(
                    cx,
                    cy,
                    w,
                    h,
                    scale_w=geom.scale_w,
                    scale_h=geom.scale_h,
                    shift_y=geom.shift_y,
                    shift_ref=geom.shift_ref,
                )
            kept.append((host_id, ncx, ncy, nw, nh, None, True))
            kept.append((cid, cx, cy, w, h, score, False))
            n_invented += 1
            real_hosts.append((ncx, ncy, nw, nh))
        n_dropped += len(other_orphans)
        working = kept

    n_hosts_pruned = 0
    if has_host and host_id is not None and require:
        att_boxes = [
            b[1:5] for b in working if class_names[b[0]] in require
        ]
        hosts_b = [b for b in working if b[0] == host_id]
        others_b = [b for b in working if b[0] != host_id]
        iou_thr = (
            float(absence.host_nms_iou)
            if absence.host_nms_iou is not None
            else 0.0
        )
        pruned_hosts, n_inv_dropped = _drop_overlapping_invented(
            hosts_b, iou_thr=iou_thr
        )
        n_hosts_pruned += n_inv_dropped
        n_dropped += n_inv_dropped

        bare_min = absence.bare_host_min_score
        if bare_min is not None:
            kept_hosts = []
            for host in pruned_hosts:
                invented = bool(host[6])
                attached = (
                    _host_attachment_count(host[1:5], att_boxes, thr) > 0
                )
                score = host[5]
                if (
                    not invented
                    and not attached
                    and (score is None or float(score) < float(bare_min))
                ):
                    n_hosts_pruned += 1
                    n_dropped += 1
                    continue
                kept_hosts.append(host)
            pruned_hosts = kept_hosts

        working = others_b + pruned_hosts
        real_hosts = [h[1:5] for h in pruned_hosts]

        def still_contained(cx: float, cy: float, w: float, h: float) -> bool:
            xyxy = _cxcywh_to_xyxy(cx, cy, w, h)
            return any(
                _containment_xyxy(xyxy, _cxcywh_to_xyxy(*hb)) >= thr
                for hb in real_hosts
            )

        trimmed: list[tuple] = []
        for b in working:
            cname = class_names[b[0]]
            if cname == host_name or (
                cname not in require and cname not in ensure
            ):
                trimmed.append(b)
                continue
            if still_contained(*b[1:5]):
                trimmed.append(b)
            else:
                n_dropped += 1
        working = trimmed

    working = [b[:5] for b in working]

    # infer_absence on final hosts
    host_list = boxes_of(host_name, working) if host_name else []
    for rule in absence.infer_absence:
        if rule.anchor not in name_to_id or rule.absence not in name_to_id:
            continue
        if rule.presence not in name_to_id:
            continue
        abs_id = name_to_id[rule.absence]
        presence_xyxy = [
            _cxcywh_to_xyxy(*b) for b in boxes_of(rule.presence, working)
        ]
        absence_xyxy = [
            _cxcywh_to_xyxy(*b) for b in boxes_of(rule.absence, working)
        ]
        anchors = (
            host_list
            if rule.anchor == host_name
            else boxes_of(rule.anchor, working)
        )
        for cx, cy, w, h in anchors:
            a_xyxy = _cxcywh_to_xyxy(cx, cy, w, h)
            has_presence = any(
                _containment_xyxy(v, a_xyxy) >= thr for v in presence_xyxy
            )
            already = any(
                _containment_xyxy(nv, a_xyxy) >= thr
                or _containment_xyxy(a_xyxy, nv) >= thr
                for nv in absence_xyxy
            )
            if has_presence or already:
                continue
            if rule.box_from == "copy_anchor":
                tcx, tcy, tw, th = cx, cy, w, h
            else:
                tcx, tcy, tw, th = _scale_anchor(
                    cx,
                    cy,
                    w,
                    h,
                    scale_w=rule.scale_w,
                    scale_h=rule.scale_h,
                    shift_y=rule.shift_y,
                    shift_ref=rule.shift_ref,
                )
            working.append((abs_id, tcx, tcy, tw, th))
            absence_xyxy.append(_cxcywh_to_xyxy(tcx, tcy, tw, th))

    # Hygiene
    mutex = pack.effective_mutex_pairs() if pack is not None else list(
        absence.mutex_pairs
    )
    # Also add infer presence/absence pairs when no pack
    if pack is None:
        for rule in absence.infer_absence:
            mutex.append((rule.presence, rule.absence))
    working = _hygiene(working, class_names, mutex)

    out = [_fmt(c, cx, cy, w, h) for c, cx, cy, w, h in working]
    stats = {
        "n_dropped": n_dropped,
        "n_invented": n_invented,
        "n_hosts_pruned": n_hosts_pruned,
        "flagged": flagged,
    }
    return out, stats
