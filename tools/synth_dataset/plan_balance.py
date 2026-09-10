"""Dry-run planner: class × bbox-size gaps → generation actions.

Staging only. Never promote/merge into train.

Qwen multiangle samples stratified yaw, CCTV pitch, and far-biased zoom in
[2, 8] for appearance. That does NOT equalize COCO-S/M/L bbox sizes — size
fill remains copy-paste / Isaac standoff.
"""

from __future__ import annotations

from typing import Any

# Absolute COCO size bin → Isaac CCTV view (standoff / framing).
COCO_BIN_TO_VIEW = {
    "S": "cctv_far",   # farther → smaller boxes
    "M": "cctv_high",
    "L": "cctv_end",   # closer framing → larger boxes
}

DEFAULT_USD = {
    "brick": "brick_standard",
}


def _absence_classes_from_bridges() -> set[str]:
    """Union of skip_sam3 ∪ infer_absence.absence across shipped packs."""
    try:
        from lib.synonyms import BRIDGES_DIR, load_bridge_pack
    except ImportError:
        return set()
    out: set[str] = set()
    if not BRIDGES_DIR.is_dir():
        return out
    for path in BRIDGES_DIR.glob("*.json"):
        try:
            pack = load_bridge_pack(path)
        except Exception:  # noqa: BLE001
            continue
        out |= pack.absence_class_names()
    return out


def _is_absence_gap(clase: str, absence_classes: set[str] | None = None) -> bool:
    abs_set = absence_classes if absence_classes is not None else _absence_classes_from_bridges()
    if not abs_set:
        return False
    fold = {c.casefold().replace("_", "-") for c in abs_set}
    return clase.casefold().replace("_", "-") in fold


def _usd_for(clase: str, usd_available: dict[str, str] | set[str] | None) -> str | None:
    if usd_available is None:
        usd_available = DEFAULT_USD
    if isinstance(usd_available, dict):
        if clase in usd_available:
            return str(usd_available[clase])
        return None
    # set of class names that have USD, with default id mapping
    if clase in usd_available:
        return DEFAULT_USD.get(clase, f"{clase}_standard")
    return None


def _has_seeds(clase: str, seed_images_available: set[str] | None) -> bool:
    if not seed_images_available:
        return False
    return clase in seed_images_available


def _is_collapsed_to_s(coverage_for_class: dict[str, Any] | None) -> bool:
    """True when almost all boxes sit in COCO-S (size collapsed small)."""
    if not coverage_for_class:
        return False
    coco = coverage_for_class.get("coco_size") or {}
    s = int(coco.get("S") or 0)
    m = int(coco.get("M") or 0)
    l = int(coco.get("L") or 0)
    n = s + m + l
    if n <= 0:
        return False
    return s > 0 and m == 0 and l == 0


def plan_balance(
    audit_report: dict[str, Any],
    *,
    usd_available: dict[str, str] | set[str] | None = None,
    seed_images_available: set[str] | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Build a dry-run action plan from an audit report.

    Parameters
    ----------
    audit_report:
        Output of ``synth_annotations.audit.audit_path`` / ``audit_dataset``.
    usd_available:
        Mapping class→USD asset id, or a set of class names that have USD.
        Defaults to ``{brick: brick_standard}`` when None.
    seed_images_available:
        Classes with real seed images for Qwen multiangle appearance fills.
    """
    if usd_available is None:
        usd_available = dict(DEFAULT_USD)
    seed_images_available = set(seed_images_available or ())

    raw_gaps = list(audit_report.get("gaps") or [])
    _bin_rank = {"ALL": -1, "S": 0, "M": 1, "L": 2}
    gaps = sorted(
        raw_gaps,
        key=lambda g: (
            0 if g.get("eje") == "class_images" else 1,
            _bin_rank.get(str(g.get("bin") or "").upper(), 9),
            int(g.get("tienen") or 0),
            -int(g.get("faltan") or 0),
            str(g.get("clase") or ""),
            str(g.get("bin") or ""),
        ),
    )
    coverage = audit_report.get("coverage") or {}
    actions: list[dict[str, Any]] = []

    for gap in gaps:
        clase = str(gap.get("clase") or "")
        eje = str(gap.get("eje") or "")
        bin_name = str(gap.get("bin") or "")
        tienen = int(gap.get("tienen") or 0)
        faltan = int(gap.get("faltan") or 0)
        gap_obj = {
            "clase": clase,
            "eje": eje,
            "bin": bin_name,
            "tienen": tienen,
            "faltan": faltan,
        }

        # Absence labels filled only via bridge pack completion (skip_sam3)
        if _is_absence_gap(clase):
            actions.append(
                {
                    "gap": gap_obj,
                    "engine": "bridges_ppe",
                    "reason": "absence class needs bridge pack negative completion",
                    "params": {
                        "bridges": "ppe",
                        "complete_absence": True,
                        "n": faltan,
                        "clase": clase,
                    },
                    "notes": [
                        "Use --bridges ppe --complete-absence",
                        "Staging only; merge_train=false",
                    ],
                }
            )
            continue

        usd = _usd_for(clase, usd_available)
        class_cov = coverage.get(clase)
        collapsed_s = _is_collapsed_to_s(class_cov)

        # Size-axis gaps with USD → Isaac standoff views (never Qwen yaw for scale)
        if eje == "coco_size" and bin_name in COCO_BIN_TO_VIEW and usd:
            view = COCO_BIN_TO_VIEW[bin_name]
            # Explicit rule: class collapsed to COCO-S + USD → cctv_far
            if collapsed_s or bin_name == "S":
                view = "cctv_far"
            elif bin_name == "M":
                view = "cctv_high"
            elif bin_name == "L":
                view = "cctv_end"
            actions.append(
                {
                    "gap": gap_obj,
                    "engine": "isaac",
                    "reason": (
                        f"bbox size gap {clase}/{bin_name} with USD {usd} "
                        f"→ Isaac view {view} (standoff); Qwen appearance zoom "
                        f"does not equalize COCO size"
                    ),
                    "params": {
                        "usd": usd,
                        "views": [view],
                        "VIEWS": view,
                        "n": faltan,
                        "standoff": True,
                        "object_class": clase,
                    },
                    "notes": [
                        "Qwen samples yaw/pitch/zoom for appearance; does NOT equalize COCO-S/M/L size",
                        "More yaw angles of a large seed ≠ fill COCO-S",
                        f"S→cctv_far, M→cctv_high, L→cctv_end (chose {view})",
                        "Staging only; merge_train=false",
                    ],
                }
            )
            continue

        # Missing class (n==0) or non-size gaps
        n_cls = int((class_cov or {}).get("n") or 0)
        missing = n_cls == 0

        if missing and usd is None and not _has_seeds(clase, seed_images_available):
            actions.append(
                {
                    "gap": gap_obj,
                    "engine": "t2i_sam3",
                    "reason": "class absent with no USD and no real seeds → T2I+SAM3 staging",
                    "params": {
                        "n": max(faltan, 1),
                        "clase": clase,
                        "labels": "noisy",
                    },
                    "notes": [
                        "Labels from SAM3 are noisy; staging only",
                        "merge_train=false",
                    ],
                }
            )
            continue

        if (missing or eje != "coco_size") and _has_seeds(clase, seed_images_available):
            actions.append(
                {
                    "gap": gap_obj,
                    "engine": "qwen_multiangle",
                    "reason": "appearance fill from real seeds via Qwen multiangle",
                    "params": {
                        "n": max(faltan, 1),
                        "clase": clase,
                        "seed_images": True,
                    },
                    "notes": [
                        "Qwen samples stratified yaw + CCTV pitch + far-biased zoom [2,8] for appearance",
                        "Explicit: zoom appearance does NOT move scale / bbox size (copy-paste / Isaac)",
                        "Do not use Qwen yaw/zoom to fill COCO-S size gaps",
                        "Staging only; merge_train=false",
                    ],
                }
            )
            continue

        if missing and usd:
            # Have USD but gap wasn't a coco_size bin — still prefer Isaac
            view = COCO_BIN_TO_VIEW.get(bin_name, "cctv_high")
            actions.append(
                {
                    "gap": gap_obj,
                    "engine": "isaac",
                    "reason": f"class {clase} has USD {usd}; use Isaac (not Qwen) for geometry-aware fill",
                    "params": {
                        "usd": usd,
                        "views": [view],
                        "VIEWS": view,
                        "n": max(faltan, 1),
                        "object_class": clase,
                    },
                    "notes": [
                        "Qwen appearance zoom does NOT equalize bbox size (copy-paste / Isaac for scale)",
                        "Staging only; merge_train=false",
                    ],
                }
            )
            continue

        # Fallback: size gap without USD
        if eje == "coco_size" and not usd:
            if _has_seeds(clase, seed_images_available):
                actions.append(
                    {
                        "gap": gap_obj,
                        "engine": "qwen_multiangle",
                        "reason": "size gap without USD; seeds available for appearance only — scale still unresolved",
                        "params": {"n": faltan, "clase": clase},
                        "notes": [
                            "WARNING: Qwen cannot fill bbox size; prefer obtaining USD/Isaac",
                            "Explicit: does NOT move scale / bbox size",
                            "Staging only; merge_train=false",
                        ],
                    }
                )
            else:
                actions.append(
                    {
                        "gap": gap_obj,
                        "engine": "t2i_sam3",
                        "reason": "size gap without USD or seeds → T2I+SAM3 staging",
                        "params": {"n": faltan, "clase": clase, "labels": "noisy"},
                        "notes": ["Staging only; merge_train=false"],
                    }
                )
            continue

        # Generic fallback
        actions.append(
            {
                "gap": gap_obj,
                "engine": "t2i_sam3",
                "reason": "no USD/seeds routing matched; default T2I+SAM3 staging",
                "params": {"n": max(faltan, 1), "clase": clase},
                "notes": ["Staging only; merge_train=false"],
            }
        )

    return {
        "merge_train": False,
        "dry_run": bool(dry_run),
        "source": audit_report.get("source"),
        "verdict_in": audit_report.get("verdict"),
        "actions": actions,
    }
