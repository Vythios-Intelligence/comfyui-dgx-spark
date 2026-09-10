"""Score Qwen zoom views vs train seed boxes (COCO JSON only; no FID).

PASS per seed (all of):
  - target class present in SAM3 views used for scoring
  - medium-zoom median area stays in the same COCO-S/M/L bin as the seed
  - mediana area: wide < medium < close (non-flat)
  - box count per positive seed class stays ≤ ``max_count_ratio`` vs the seed
  - extra *positive* classes (not on the seed) are absent
  - when the seed bin is M/L, views that add boxes are not a majority of COCO-S fragments
  - matched bridge packs were used (and absence completion when the pack needs it)

Near-black luma or missing class drops that view from PASS (does not count as success).
Luma looks up ``synth_*`` COCO names and on-disk ``angle_*`` files.
Run PASS = strict majority of scored seeds (≥3/5, ≥2/3, …).
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from lib.camera_zoom import ZOOM_CLOSE, ZOOM_MEDIUM, ZOOM_WIDE, zoom_token

# Absolute COCO bins (must match synth_annotations.audit).
_COCO_S = 32 * 32
_COCO_M = 96 * 96

# Flat span: max/min area ratio below this → FAIL (noise, not real distance).
DEFAULT_MIN_AREA_SPAN = 1.15
# Near-black mean luminance (matches generate_angles warning threshold).
DEFAULT_LUMA_MIN = 2.0
# SAM3 fragment / hallucination caps (count matching vs seed; no IoU).
DEFAULT_MAX_COUNT_RATIO = 2.0
DEFAULT_MAX_TINY_RATE = 0.5

_SYNTH_PREFIX = "synth_"


def is_absence_class(name: str, absence_classes: set[str] | None = None) -> bool:
    """True when ``name`` is in the pack-derived absence set (injected by caller)."""
    if not absence_classes:
        return False
    fold = {c.casefold().replace("_", "-") for c in absence_classes}
    return name.casefold().replace("_", "-") in fold


def class_counts(
    coco: dict[str, Any],
    *,
    image_id: int | None = None,
) -> dict[str, int]:
    names = category_name_map(coco)
    out: dict[str, int] = {}
    for ann in coco.get("annotations") or []:
        if image_id is not None and ann.get("image_id") != image_id:
            continue
        cid = ann.get("category_id")
        try:
            name = names.get(int(cid), "")
        except (TypeError, ValueError):
            continue
        if not name:
            continue
        out[name] = out.get(name, 0) + 1
    return out


def resolve_view_image(file_name: str, *dirs: Path | None) -> Path | None:
    """Find a view PNG given COCO ``synth_*`` names or on-disk ``angle_*`` names."""
    name = Path(file_name).name
    alts = [name]
    if name.startswith(_SYNTH_PREFIX):
        alts.append(name[len(_SYNTH_PREFIX) :])
    else:
        alts.append(_SYNTH_PREFIX + name)
    for d in dirs:
        if d is None:
            continue
        root = Path(d)
        for alt in alts:
            p = root / alt
            if p.is_file():
                return p
    return None


def classify_coco_size(area: float) -> str:
    if area < _COCO_S:
        return "S"
    if area < _COCO_M:
        return "M"
    return "L"


def ann_area(ann: dict[str, Any]) -> float:
    if "area" in ann and ann["area"] is not None:
        try:
            return float(ann["area"])
        except (TypeError, ValueError):
            pass
    bbox = ann.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return float(bbox[2]) * float(bbox[3])
    return 0.0


def category_name_map(coco: dict[str, Any]) -> dict[int, str]:
    out: dict[int, str] = {}
    for cat in coco.get("categories") or []:
        try:
            out[int(cat["id"])] = str(cat.get("name") or "")
        except (KeyError, TypeError, ValueError):
            continue
    return out


def areas_for_class(
    coco: dict[str, Any],
    clase: str,
    *,
    image_id: int | None = None,
) -> list[float]:
    names = category_name_map(coco)
    want = clase.casefold()
    areas: list[float] = []
    for ann in coco.get("annotations") or []:
        cid = ann.get("category_id")
        try:
            name = names.get(int(cid), "")
        except (TypeError, ValueError):
            continue
        if name.casefold() != want:
            continue
        if image_id is not None and ann.get("image_id") != image_id:
            continue
        a = ann_area(ann)
        if a > 0:
            areas.append(a)
    return areas


def median_area(areas: list[float]) -> float | None:
    if not areas:
        return None
    return float(statistics.median(areas))


def image_id_by_file_name(coco: dict[str, Any], file_name: str) -> int | None:
    base = Path(file_name).name
    for img in coco.get("images") or []:
        fn = str(img.get("file_name") or "")
        if fn == file_name or Path(fn).name == base:
            try:
                return int(img["id"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


def mean_luma(path: Path) -> float | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        im = Image.open(path).convert("L")
        sample = list(im.resize((64, 64)).getdata())
        return float(statistics.fmean(sample))
    except Exception:  # noqa: BLE001
        return None


def parse_view_meta(file_name: str) -> dict[str, Any]:
    """Extract angle / zoom / seed from ``angle_000_zoom_5_seed_1000.jpg``."""
    stem = Path(file_name).stem
    parts = stem.split("_")
    meta: dict[str, Any] = {"file_name": Path(file_name).name}
    # angle_XXX[_zoom_Y]_seed_Z
    try:
        if "angle" in parts:
            i = parts.index("angle")
            meta["angle"] = float(parts[i + 1])
        if "zoom" in parts:
            i = parts.index("zoom")
            meta["zoom"] = float(parts[i + 1])
            meta["zoom_token"] = zoom_token(meta["zoom"])
        if "pitch" in parts:
            i = parts.index("pitch")
            from lib.camera_zoom import parse_cam_num

            meta["pitch"] = parse_cam_num(parts[i + 1])
        if "seed" in parts:
            i = parts.index("seed")
            meta["seed"] = int(parts[i + 1])
    except (ValueError, IndexError):
        pass
    return meta


def _view_class_counts(clase: str, view: dict[str, Any]) -> dict[str, int]:
    raw = view.get("class_counts")
    if isinstance(raw, dict):
        out: dict[str, int] = {}
        for name, n in raw.items():
            try:
                count = int(n)
            except (TypeError, ValueError):
                continue
            if count > 0 and name:
                out[str(name)] = count
        return out
    return {clase: len(view.get("areas") or [])}


def score_seed_zoom(
    *,
    clase: str,
    seed_areas: list[float],
    views: list[dict[str, Any]],
    min_area_span: float = DEFAULT_MIN_AREA_SPAN,
    luma_min: float = DEFAULT_LUMA_MIN,
    max_count_ratio: float = DEFAULT_MAX_COUNT_RATIO,
    max_tiny_rate: float = DEFAULT_MAX_TINY_RATE,
    seed_class_counts: dict[str, int] | None = None,
    complete_absence: bool = False,
    bridge_ok: bool = True,
    bridge_reason: str | None = None,
    absence_classes: set[str] | None = None,
    host_class: str | None = None,
    kit_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Score one seed's wide/medium/close views.

    Each entry in ``views``::
        {"zoom_token": "wide"|"medium"|"close", "areas": [...],
         "luma": float|None, "file_name": str,
         "class_counts": {name: n}  # optional; defaults to {clase: len(areas)}}
    """
    from lib.view_judge import judge_view

    if is_absence_class(clase, absence_classes):
        return {
            "clase": clase,
            "pass": False,
            "drop_reason": "absence_class",
            "notes": ["absence classes are not SAM3-measurable for zoom"],
        }

    seed_med = median_area(seed_areas)
    if seed_med is None:
        return {
            "clase": clase,
            "pass": False,
            "drop_reason": "no_seed_boxes",
            "seed_median_area": None,
        }

    seed_bin = classify_coco_size(seed_med)
    seed_n = len(seed_areas)
    seed_counts = {
        str(k): int(v)
        for k, v in (seed_class_counts or {clase: seed_n}).items()
        if int(v) > 0
    }
    seed_positive = {k for k in seed_counts if not is_absence_class(k, absence_classes)}
    by_token: dict[str, dict[str, Any]] = {}
    for v in views:
        tok = str(v.get("zoom_token") or "")
        if tok not in ("wide", "medium", "close"):
            continue
        luma = v.get("luma")
        areas = list(v.get("areas") or [])
        counts = _view_class_counts(clase, v)
        verdict = judge_view(
            view_class_counts=counts,
            seed_class_counts=seed_counts,
            host_class=host_class,
            absence_classes=absence_classes,
            areas=areas,
            seed_areas=seed_areas,
            luma=luma,
            luma_min=luma_min,
            max_count_ratio=max_count_ratio,
            max_tiny_rate=max_tiny_rate,
            n_invented=int(v.get("n_invented") or 0),
            max_invented=v.get("max_invented"),
            flagged=bool(v.get("flagged")),
            clase=clase,
            kit_classes=kit_classes,
        )
        dropped = False
        drop_reason = None
        if "near_black_luma" in verdict["reasons"]:
            dropped = True
            drop_reason = "near_black_luma"
        elif "class_absent" in verdict["reasons"] or not areas:
            dropped = True
            drop_reason = "class_absent"
        med = None if dropped else median_area(areas)
        n_tiny = sum(1 for a in areas if classify_coco_size(a) == "S")
        tiny_rate = (n_tiny / len(areas)) if areas else 0.0
        n_cls = counts.get(clase, len(areas))
        count_ratio = (n_cls / seed_n) if seed_n else float("inf")
        extra_pos = verdict["details"].get("extra_positive") or []
        explode = verdict["details"].get("count_explode") or {}
        floor = verdict["details"].get("count_floor") or {}
        missing_abs = []
        if complete_absence:
            missing_abs = sorted(
                n
                for n in seed_counts
                if is_absence_class(n, absence_classes) and n not in counts
            )
        by_token[tok] = {
            "file_name": v.get("file_name"),
            "luma": luma,
            "n_boxes": len(areas),
            "median_area": med,
            "bin": None if med is None else classify_coco_size(med),
            "dropped": dropped,
            "drop_reason": drop_reason,
            "tiny_rate": round(tiny_rate, 4),
            "count_ratio": round(count_ratio, 4) if count_ratio != float("inf") else None,
            "extra_positive": extra_pos,
            "count_explode": explode,
            "count_floor": floor,
            "missing_absence": missing_abs,
            "class_counts": counts,
            "judge_reasons": verdict["reasons"],
        }

    required = ("wide", "medium", "close")
    missing = [t for t in required if t not in by_token]
    if missing:
        return {
            "clase": clase,
            "pass": False,
            "drop_reason": "missing_views",
            "missing": missing,
            "seed_median_area": seed_med,
            "seed_bin": seed_bin,
            "views": by_token,
        }

    if any(by_token[t]["dropped"] for t in required):
        return {
            "clase": clase,
            "pass": False,
            "drop_reason": "view_dropped",
            "seed_median_area": seed_med,
            "seed_bin": seed_bin,
            "views": by_token,
            "class_alive": all(
                not by_token[t]["dropped"] or by_token[t]["drop_reason"] != "class_absent"
                for t in required
            ),
        }

    areas_ord = [float(by_token[t]["median_area"]) for t in required]
    order_ok = areas_ord[0] < areas_ord[1] < areas_ord[2]
    span = (max(areas_ord) / min(areas_ord)) if min(areas_ord) > 0 else 0.0
    flat = span < float(min_area_span)
    medium_bin = by_token["medium"]["bin"]
    same_bin = medium_bin == seed_bin
    class_alive = all(by_token[t]["n_boxes"] > 0 for t in required)

    count_ok = all(
        not by_token[t]["count_explode"] and not by_token[t].get("count_floor")
        for t in required
    )
    extra_ok = all(not by_token[t]["extra_positive"] for t in required)
    tiny_ok = True
    if seed_bin in ("M", "L"):
        for t in required:
            n_view = by_token[t]["n_boxes"]
            tiny_rate = float(by_token[t]["tiny_rate"] or 0.0)
            if n_view > seed_n and tiny_rate > float(max_tiny_rate):
                tiny_ok = False
                break
    absence_ok = all(not by_token[t]["missing_absence"] for t in required)

    passed = bool(
        class_alive
        and same_bin
        and order_ok
        and not flat
        and count_ok
        and extra_ok
        and tiny_ok
        and absence_ok
        and bridge_ok
    )
    notes = [
        n
        for n, ok in (
            ("class_not_alive", class_alive),
            ("medium_bin_mismatch", same_bin),
            ("area_order_fail", order_ok),
            ("area_flat", not flat),
            ("count_explode", count_ok),
            ("extra_class", extra_ok),
            ("tiny_fragments", tiny_ok),
            ("missing_absence", absence_ok),
            (bridge_reason or "missing_bridges", bridge_ok),
        )
        if not ok
    ]
    drop_reason = None
    if not bridge_ok:
        drop_reason = bridge_reason or "missing_bridges"
    return {
        "clase": clase,
        "pass": passed,
        "seed_median_area": seed_med,
        "seed_bin": seed_bin,
        "class_alive": class_alive,
        "medium_same_bin": same_bin,
        "area_order_ok": order_ok,
        "area_span": round(span, 4),
        "area_flat": flat,
        "count_ok": count_ok,
        "extra_class_ok": extra_ok,
        "tiny_rate_ok": tiny_ok,
        "absence_ok": absence_ok,
        "bridge_ok": bridge_ok,
        "min_area_span": float(min_area_span),
        "max_count_ratio": float(max_count_ratio),
        "max_tiny_rate": float(max_tiny_rate),
        "views": by_token,
        "notes": notes,
        "drop_reason": drop_reason,
        "seed_positive": sorted(seed_positive),
    }


def majority_pass(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Run-level PASS: strict majority of seeds (≥3/5, ≥2/3, …)."""
    n = len(seed_results)
    n_pass = sum(1 for r in seed_results if r.get("pass"))
    if n <= 0:
        need = 1
        verdict = "FAIL"
    else:
        need = n // 2 + 1
        verdict = "PASS" if n_pass >= need else "FAIL"
    return {
        "verdict": verdict,
        "n_seeds": n,
        "n_pass": n_pass,
        "need_pass": need,
        "seeds": seed_results,
    }


def score_run_from_cocos(
    *,
    train_coco: dict[str, Any],
    staging_coco: dict[str, Any],
    clase: str,
    seed_file_name: str,
    images_dir: Path | None = None,
    extra_image_dirs: list[Path] | None = None,
    min_area_span: float = DEFAULT_MIN_AREA_SPAN,
    luma_min: float = DEFAULT_LUMA_MIN,
    max_count_ratio: float = DEFAULT_MAX_COUNT_RATIO,
    max_tiny_rate: float = DEFAULT_MAX_TINY_RATE,
    complete_absence: bool = False,
    bridge_ok: bool = True,
    bridge_reason: str | None = None,
    absence_classes: set[str] | None = None,
    host_class: str | None = None,
    kit_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Score one staging run whose images are zoom views of ``seed_file_name``."""
    seed_id = image_id_by_file_name(train_coco, seed_file_name)
    seed_areas = areas_for_class(train_coco, clase, image_id=seed_id)
    if not seed_areas and seed_id is None:
        # Fall back to all boxes of class in train (caller may pass a crop name).
        seed_areas = areas_for_class(train_coco, clase)
    seed_counts = class_counts(train_coco, image_id=seed_id) if seed_id is not None else None

    search_dirs: list[Path | None] = [images_dir]
    if extra_image_dirs:
        search_dirs.extend(extra_image_dirs)

    views: list[dict[str, Any]] = []
    for img in staging_coco.get("images") or []:
        fn = str(img.get("file_name") or "")
        meta = parse_view_meta(fn)
        tok = meta.get("zoom_token")
        if not tok and meta.get("zoom") is not None:
            tok = zoom_token(float(meta["zoom"]))
        if not tok:
            continue
        try:
            iid = int(img["id"])
        except (KeyError, TypeError, ValueError):
            continue
        areas = areas_for_class(staging_coco, clase, image_id=iid)
        luma = None
        p = resolve_view_image(fn, *search_dirs)
        if p is not None:
            luma = mean_luma(p)
        views.append(
            {
                "zoom_token": tok,
                "areas": areas,
                "luma": luma,
                "file_name": Path(fn).name,
                "class_counts": class_counts(staging_coco, image_id=iid),
            }
        )

    return score_seed_zoom(
        clase=clase,
        seed_areas=seed_areas,
        views=views,
        min_area_span=min_area_span,
        luma_min=luma_min,
        max_count_ratio=max_count_ratio,
        max_tiny_rate=max_tiny_rate,
        seed_class_counts=seed_counts,
        complete_absence=complete_absence,
        bridge_ok=bridge_ok,
        bridge_reason=bridge_reason,
        absence_classes=absence_classes,
        host_class=host_class,
        kit_classes=kit_classes,
    )


def canonical_zoom_for_token(token: str) -> float:
    return {
        "wide": ZOOM_WIDE,
        "medium": ZOOM_MEDIUM,
        "close": ZOOM_CLOSE,
    }[token]
