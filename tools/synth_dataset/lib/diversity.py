"""Offline diversity helpers: luma + pose span for staging vs train (no GPU)."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lib.measure_zoom import mean_luma


def _finite(xs: Sequence[float]) -> list[float]:
    return [float(x) for x in xs if x is not None and math.isfinite(float(x))]


def poses_from_run_meta(meta: Mapping[str, Any]) -> list[dict[str, float]]:
    """Build pose dicts from sampler ``run_meta.json`` (yaws; optional pitches/zooms)."""
    yaws = list(meta.get("yaws") or [])
    pitches = list(meta.get("pitches") or meta.get("vertical_angles") or [])
    zooms = list(meta.get("zooms") or [])
    out: list[dict[str, float]] = []
    for i, yaw in enumerate(yaws):
        pose: dict[str, float] = {"yaw": float(yaw)}
        if i < len(pitches) and pitches[i] is not None:
            pose["pitch"] = float(pitches[i])
        if i < len(zooms) and zooms[i] is not None:
            pose["zoom"] = float(zooms[i])
        out.append(pose)
    return out


def diversity_report(
    staging_images: Sequence[Path],
    *,
    poses: Sequence[Mapping[str, float]] | None = None,
    train_lumas: Sequence[float] | None = None,
    yaw_bin_deg: float = 45.0,
) -> dict[str, Any]:
    """Summarize luma / yaw diversity for synthetic staging (PIL only).

    Returns keys: ``luma_mean``, ``luma_std``, ``n_luma``, ``yaw_span``,
    ``n_unique_yaw_bins``, ``n_poses``, and when ``train_lumas`` is given
    ``train_luma_mean`` / ``train_luma_std``.
    """
    lumas = _finite(
        [v for p in staging_images if (v := mean_luma(Path(p))) is not None]
    )
    report: dict[str, Any] = {
        "luma_mean": float(statistics.fmean(lumas)) if lumas else None,
        "luma_std": float(statistics.pstdev(lumas)) if len(lumas) >= 2 else (0.0 if lumas else None),
        "n_luma": len(lumas),
        "yaw_span": None,
        "n_unique_yaw_bins": 0,
        "n_poses": 0,
    }

    pose_list = list(poses or [])
    report["n_poses"] = len(pose_list)
    yaws = _finite([float(p["yaw"]) for p in pose_list if "yaw" in p])
    if yaws:
        report["yaw_span"] = float(max(yaws) - min(yaws))
        bin_w = float(yaw_bin_deg) if yaw_bin_deg > 0 else 45.0
        bins = {int(math.floor((y % 360.0) / bin_w)) for y in yaws}
        report["n_unique_yaw_bins"] = len(bins)

    if train_lumas is not None:
        tl = _finite(list(train_lumas))
        report["train_luma_mean"] = float(statistics.fmean(tl)) if tl else None
        report["train_luma_std"] = (
            float(statistics.pstdev(tl)) if len(tl) >= 2 else (0.0 if tl else None)
        )
        report["n_train_luma"] = len(tl)

    return report
