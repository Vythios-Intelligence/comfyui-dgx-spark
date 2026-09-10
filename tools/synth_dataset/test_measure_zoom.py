"""Tests for measure-zoom scorer (synthetic COCO; no Comfy / no JPG Read)."""

from __future__ import annotations

from lib.measure_zoom import (
    classify_coco_size,
    majority_pass,
    parse_view_meta,
    resolve_view_image,
    score_run_from_cocos,
    score_seed_zoom,
)


def _views(wide: float, medium: float, close: float, *, luma: float = 50.0):
    return [
        {"zoom_token": "wide", "areas": [wide], "luma": luma, "file_name": "w.jpg"},
        {"zoom_token": "medium", "areas": [medium], "luma": luma, "file_name": "m.jpg"},
        {"zoom_token": "close", "areas": [close], "luma": luma, "file_name": "c.jpg"},
    ]


def test_classify_coco_size_bins():
    assert classify_coco_size(500) == "S"
    assert classify_coco_size(2000) == "M"
    assert classify_coco_size(20000) == "L"


def test_score_pass_order_and_same_bin():
    # Seed L (~20000), medium stays L, wide < med < close with span > 1.15
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0],
        views=_views(12000.0, 20000.0, 28000.0),
    )
    assert r["pass"] is True
    assert r["seed_bin"] == "L"
    assert r["medium_same_bin"] is True
    assert r["area_order_ok"] is True
    assert r["area_flat"] is False


def test_score_fail_flat_order():
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0],
        views=_views(19900.0, 20000.0, 20100.0),
    )
    assert r["pass"] is False
    assert r["area_flat"] is True
    assert "area_flat" in r["notes"]


def test_score_fail_medium_bin_mismatch():
    # Seed L; medium drops to M
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0],
        views=_views(800.0, 5000.0, 20000.0),
    )
    assert r["pass"] is False
    assert r["medium_same_bin"] is False


def test_score_drop_class_absent():
    views = _views(10000.0, 20000.0, 30000.0)
    views[0]["areas"] = []
    r = score_seed_zoom(clase="person", seed_areas=[20000.0], views=views)
    assert r["pass"] is False
    assert r["drop_reason"] == "view_dropped"
    assert r["views"]["wide"]["drop_reason"] == "class_absent"


def test_score_drop_near_black_luma():
    views = _views(10000.0, 20000.0, 30000.0, luma=50.0)
    views[1]["luma"] = 0.5
    r = score_seed_zoom(clase="person", seed_areas=[20000.0], views=views)
    assert r["pass"] is False
    assert r["views"]["medium"]["drop_reason"] == "near_black_luma"


def test_score_rejects_absence_class():
    r = score_seed_zoom(
        clase="no-vest",
        seed_areas=[20000.0],
        views=_views(10000.0, 20000.0, 30000.0),
        absence_classes={"no-vest"},
    )
    assert r["pass"] is False
    assert r["drop_reason"] == "absence_class"


def test_majority_pass_three_of_five():
    seeds = [{"pass": True}] * 3 + [{"pass": False}] * 2
    m = majority_pass(seeds)
    assert m["verdict"] == "PASS"
    assert m["need_pass"] == 3
    assert m["n_pass"] == 3


def test_majority_fail_one_of_three():
    seeds = [{"pass": True}, {"pass": False}, {"pass": False}]
    m = majority_pass(seeds)
    assert m["verdict"] == "FAIL"
    assert m["need_pass"] == 2


def test_majority_two_of_two():
    m = majority_pass([{"pass": True}, {"pass": False}])
    assert m["verdict"] == "FAIL"
    assert m["need_pass"] == 2
    assert majority_pass([{"pass": True}, {"pass": True}])["verdict"] == "PASS"


def test_parse_view_meta():
    m = parse_view_meta("angle_000_zoom_5_seed_1000.jpg")
    assert m["angle"] == 0.0
    assert m["zoom"] == 5.0
    assert m["zoom_token"] == "medium"
    assert m["seed"] == 1000
    m2 = parse_view_meta("angle_000_zoom_0_pitch_m15_seed_42.png")
    assert m2["zoom"] == 0.0
    assert m2["pitch"] == -15.0
    assert m2["zoom_token"] == "wide"


def test_score_run_from_cocos_synthetic():
    train = {
        "images": [{"id": 1, "file_name": "seed.jpg", "width": 640, "height": 480}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 200, 100], "area": 20000}
        ],
    }
    staging = {
        "images": [
            {"id": 10, "file_name": "angle_000_zoom_0_seed_1000.jpg"},
            {"id": 11, "file_name": "angle_000_zoom_5_seed_1001.jpg"},
            {"id": 12, "file_name": "angle_000_zoom_8_seed_1002.jpg"},
        ],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            {"id": 1, "image_id": 10, "category_id": 1, "bbox": [0, 0, 100, 120], "area": 12000},
            {"id": 2, "image_id": 11, "category_id": 1, "bbox": [0, 0, 200, 100], "area": 20000},
            {"id": 3, "image_id": 12, "category_id": 1, "bbox": [0, 0, 200, 140], "area": 28000},
        ],
    }
    r = score_run_from_cocos(
        train_coco=train,
        staging_coco=staging,
        clase="person",
        seed_file_name="seed.jpg",
        images_dir=None,
    )
    assert r["pass"] is True


def test_score_fail_count_explode():
    views = _views(12000.0, 20000.0, 28000.0)
    views[0]["class_counts"] = {"person": 2, "helmet": 21}
    views[1]["class_counts"] = {"person": 2, "helmet": 2}
    views[2]["class_counts"] = {"person": 2, "helmet": 2}
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0, 21000.0],
        views=views,
        seed_class_counts={"person": 2, "helmet": 2},
    )
    assert r["pass"] is False
    assert r["count_ok"] is False
    assert "count_explode" in r["notes"]
    assert "helmet" in r["views"]["wide"]["count_explode"]


def test_score_fail_tiny_fragments():
    tiny = [140.0] * 5
    views = [
        {"zoom_token": "wide", "areas": tiny, "luma": 50.0, "file_name": "w.jpg"},
        {"zoom_token": "medium", "areas": [20000.0, 21000.0], "luma": 50.0, "file_name": "m.jpg"},
        {"zoom_token": "close", "areas": [28000.0, 29000.0], "luma": 50.0, "file_name": "c.jpg"},
    ]
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0, 21000.0],
        views=views,
    )
    assert r["pass"] is False
    assert r["tiny_rate_ok"] is False
    assert "tiny_fragments" in r["notes"]


def test_score_fail_extra_positive_class():
    views = _views(12000.0, 20000.0, 28000.0)
    views[2]["class_counts"] = {"person": 1, "vest": 3}
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0],
        views=views,
        seed_class_counts={"person": 1},
    )
    assert r["pass"] is False
    assert r["extra_class_ok"] is False
    assert "extra_class" in r["notes"]
    assert "vest" in r["views"]["close"]["extra_positive"]


def test_score_fail_missing_bridges():
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0],
        views=_views(12000.0, 20000.0, 28000.0),
        bridge_ok=False,
        bridge_reason="missing_bridges",
    )
    assert r["pass"] is False
    assert r["drop_reason"] == "missing_bridges"
    assert "missing_bridges" in r["notes"]


def test_score_fail_missing_absence_when_complete():
    views = _views(12000.0, 20000.0, 28000.0)
    r = score_seed_zoom(
        clase="person",
        seed_areas=[20000.0],
        views=views,
        seed_class_counts={"person": 1, "no-vest": 1},
        complete_absence=True,
        absence_classes={"no-vest"},
    )
    assert r["pass"] is False
    assert r["absence_ok"] is False
    assert "missing_absence" in r["notes"]


def test_resolve_view_image_strips_synth_prefix(tmp_path):
    disk = tmp_path / "angle_000_zoom_0_seed_2000.png"
    disk.write_bytes(b"x")
    hit = resolve_view_image("synth_angle_000_zoom_0_seed_2000.png", tmp_path)
    assert hit == disk
    coco_dir = tmp_path / "coco"
    coco_dir.mkdir()
    synth = coco_dir / "synth_angle_000_zoom_5_seed_2001.png"
    synth.write_bytes(b"y")
    hit2 = resolve_view_image("synth_angle_000_zoom_5_seed_2001.png", tmp_path, coco_dir)
    assert hit2 == synth
