"""Offline diversity: staging luma/pose span vs flat train (synthetic PIL only)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from lib.diversity import diversity_report, poses_from_run_meta


def _gray_png(path: Path, value: int) -> Path:
    Image.new("L", (32, 32), value).save(path)
    return path


def test_diversity_staging_beats_flat_train(tmp_path: Path) -> None:
    staging = [
        _gray_png(tmp_path / "s0.png", 20),
        _gray_png(tmp_path / "s1.png", 90),
        _gray_png(tmp_path / "s2.png", 180),
        _gray_png(tmp_path / "s3.png", 240),
    ]
    # Flat "train": near-identical lumas
    train_lumas = [100.0, 101.0, 99.5, 100.5]
    poses = [
        {"yaw": 10.0, "pitch": -5.0, "zoom": 3.0},
        {"yaw": 95.0, "pitch": 0.0, "zoom": 4.0},
        {"yaw": 190.0, "pitch": 4.0, "zoom": 6.0},
        {"yaw": 280.0, "pitch": -10.0, "zoom": 7.0},
    ]
    report = diversity_report(
        staging, poses=poses, train_lumas=train_lumas, yaw_bin_deg=45.0
    )
    assert report["n_luma"] == 4
    assert report["luma_std"] is not None and report["luma_std"] > 50.0
    assert report["train_luma_std"] is not None and report["train_luma_std"] < 5.0
    assert report["luma_std"] > report["train_luma_std"]
    assert report["yaw_span"] == 270.0
    assert report["n_unique_yaw_bins"] >= 4
    assert report["n_poses"] == 4


def test_poses_from_run_meta_yaws() -> None:
    meta = {
        "yaws": [12.0, 100.0, 200.0],
        "zoom_mode": "far_prior[2,8]",
        "pitch_mode": "sample_cctv[-22,8]",
    }
    poses = poses_from_run_meta(meta)
    assert [p["yaw"] for p in poses] == [12.0, 100.0, 200.0]
    report = diversity_report([], poses=poses)
    assert report["yaw_span"] == 188.0
    assert report["n_unique_yaw_bins"] == 3
    assert report["luma_mean"] is None


def test_diversity_empty() -> None:
    report = diversity_report([])
    assert report["n_luma"] == 0
    assert report["luma_std"] is None
    assert report["yaw_span"] is None
    assert report["n_unique_yaw_bins"] == 0
