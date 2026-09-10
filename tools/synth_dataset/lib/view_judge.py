"""Deterministic per-view label quality gates (no VLM).

Gates that need a train dump (seed counts) only run when seed_class_counts
is provided. Luma / invented-host gates always apply when those fields are set.
"""

from __future__ import annotations

from typing import Any

from lib.measure_zoom import (
    DEFAULT_LUMA_MIN,
    DEFAULT_MAX_COUNT_RATIO,
    DEFAULT_MAX_TINY_RATE,
    classify_coco_size,
)


def is_absence_name(name: str, absence_classes: set[str] | None) -> bool:
    if not absence_classes:
        return False
    fold = {c.casefold().replace("_", "-") for c in absence_classes}
    return name.casefold().replace("_", "-") in fold


def judge_view(
    *,
    view_class_counts: dict[str, int],
    seed_class_counts: dict[str, int] | None = None,
    host_class: str | None = None,
    absence_classes: set[str] | None = None,
    areas: list[float] | None = None,
    seed_areas: list[float] | None = None,
    luma: float | None = None,
    luma_min: float = DEFAULT_LUMA_MIN,
    max_count_ratio: float = DEFAULT_MAX_COUNT_RATIO,
    max_tiny_rate: float = DEFAULT_MAX_TINY_RATE,
    n_invented: int = 0,
    max_invented: int | None = None,
    flagged: bool = False,
    clase: str | None = None,
    kit_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Return ``{pass, reasons[], details}`` for one view.

    Count floor (symmetric band) applies only to ``host_class`` when set.
    Other positive seed classes get a ceiling only.
    """
    reasons: list[str] = []
    details: dict[str, Any] = {}

    if luma is not None and float(luma) < float(luma_min):
        reasons.append("near_black_luma")
        details["luma"] = luma

    if flagged:
        reasons.append("invent_flagged")
    if max_invented is not None and n_invented > int(max_invented):
        reasons.append("too_many_invented")
        details["n_invented"] = n_invented

    counts = {str(k): int(v) for k, v in (view_class_counts or {}).items() if int(v) > 0}

    if clase and seed_class_counts is not None:
        if counts.get(clase, 0) <= 0 and not (areas and len(areas) > 0):
            reasons.append("class_absent")

    if seed_class_counts is not None:
        seed_counts = {
            str(k): int(v) for k, v in seed_class_counts.items() if int(v) > 0
        }
        seed_positive = {
            k for k in seed_counts if not is_absence_name(k, absence_classes)
        }
        explode: dict[str, float] = {}
        floor_fail: dict[str, float] = {}
        for name in seed_positive:
            sn = seed_counts.get(name, 0)
            vn = counts.get(name, 0)
            if not sn:
                continue
            ratio = vn / sn
            if ratio > float(max_count_ratio):
                explode[name] = round(ratio, 3)
            # Floor only for host_class
            if host_class and name == host_class and ratio < 1.0 / float(max_count_ratio):
                floor_fail[name] = round(ratio, 3)
        if explode:
            reasons.append("count_explode")
            details["count_explode"] = explode
        if floor_fail:
            reasons.append("count_floor")
            details["count_floor"] = floor_fail

        extra = sorted(
            n
            for n in counts
            if n not in seed_counts
            and not is_absence_name(n, absence_classes)
            and not (kit_classes and n in kit_classes)
        )
        if extra:
            reasons.append("extra_class")
            details["extra_positive"] = extra

        if seed_areas:
            seed_med = sorted(seed_areas)[len(seed_areas) // 2]
            seed_bin = classify_coco_size(float(seed_med))
            if seed_bin in ("M", "L") and areas:
                n_tiny = sum(1 for a in areas if classify_coco_size(a) == "S")
                tiny_rate = n_tiny / len(areas) if areas else 0.0
                seed_n = len(seed_areas)
                if len(areas) > seed_n and tiny_rate > float(max_tiny_rate):
                    reasons.append("tiny_fragments")
                    details["tiny_rate"] = round(tiny_rate, 4)

        if absence_classes:
            missing_abs = sorted(
                n for n in seed_counts if is_absence_name(n, absence_classes) and n not in counts
            )
            # Only flag missing absence when seed had them (caller opts in via seed counts)
            if missing_abs:
                # Soft: record but do not fail unless caller wants — plan says
                # measure_zoom checks missing_absence when complete_absence.
                details["missing_absence"] = missing_abs

    return {
        "pass": len(reasons) == 0,
        "reasons": reasons,
        "details": details,
        "class_counts": counts,
    }
