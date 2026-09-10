"""Tests for plan_balance dry-run routing."""

from __future__ import annotations

from plan_balance import plan_balance


def _gap(clase, eje, bin_name, tienen, faltan):
    return {
        "clase": clase,
        "eje": eje,
        "bin": bin_name,
        "tienen": tienen,
        "faltan": faltan,
    }


def test_brick_m_routes_to_isaac_cctv_high():
    report = {
        "coverage": {
            "brick": {
                "coco_size": {"S": 16, "M": 7, "L": 19},
                "rel_size": {"tiny": 16, "small": 9, "medium": 12, "large": 5},
                "n": 42,
            }
        },
        "gaps": [_gap("brick", "coco_size", "M", 7, 1)],
        "verdict": "FAIL",
        "merge_train": False,
        "source": "patio",
    }
    plan = plan_balance(report, usd_available={"brick": "brick_standard"})
    assert plan["merge_train"] is False
    assert plan["dry_run"] is True
    assert len(plan["actions"]) == 1
    act = plan["actions"][0]
    assert act["engine"] == "isaac"
    assert act["params"]["views"] == ["cctv_high"]
    assert act["params"]["VIEWS"] == "cctv_high"
    assert act["params"]["usd"] == "brick_standard"
    assert act["engine"] != "qwen_multiangle"
    assert any(
        "does NOT equalize COCO-S/M/L size" in n or "NOT equalize" in n for n in act["notes"]
    )


def test_only_s_with_usd_uses_isaac_far_not_qwen():
    report = {
        "coverage": {
            "brick": {
                "coco_size": {"S": 20, "M": 0, "L": 0},
                "rel_size": {"tiny": 20, "small": 0, "medium": 0, "large": 0},
                "n": 20,
            }
        },
        "gaps": [
            _gap("brick", "coco_size", "M", 0, 8),
            _gap("brick", "coco_size", "L", 0, 8),
        ],
        "verdict": "FAIL",
    }
    plan = plan_balance(report, usd_available={"brick": "brick_standard"}, seed_images_available={"brick"})
    assert plan["actions"]
    for act in plan["actions"]:
        assert act["engine"] == "isaac", act
        assert act["params"]["VIEWS"] == "cctv_far"
        assert act["engine"] != "qwen_multiangle"


def test_missing_class_with_seeds_uses_qwen_appearance_note():
    report = {
        "coverage": {"widget": {"coco_size": {"S": 0, "M": 0, "L": 0}, "rel_size": {"tiny": 0, "small": 0, "medium": 0, "large": 0}, "n": 0}},
        "gaps": [_gap("widget", "coco_size", "M", 0, 8)],
        "verdict": "FAIL",
    }
    plan = plan_balance(report, usd_available={}, seed_images_available={"widget"})
    act = plan["actions"][0]
    assert act["engine"] == "qwen_multiangle"
    assert any(
        "does NOT move scale" in n or "NOT move scale" in n for n in act["notes"]
    )
    assert any("far-biased zoom" in n or "[2,8]" in n for n in act["notes"])


def test_missing_no_usd_no_seeds_t2i():
    report = {
        "coverage": {"foo": {"coco_size": {"S": 0, "M": 0, "L": 0}, "rel_size": {"tiny": 0, "small": 0, "medium": 0, "large": 0}, "n": 0}},
        "gaps": [_gap("foo", "coco_size", "S", 0, 8)],
        "verdict": "FAIL",
    }
    plan = plan_balance(report, usd_available={}, seed_images_available=set())
    assert plan["actions"][0]["engine"] == "t2i_sam3"


def test_no_vest_bridges():
    report = {
        "coverage": {"no-vest": {"coco_size": {"S": 0, "M": 0, "L": 0}, "rel_size": {"tiny": 0, "small": 0, "medium": 0, "large": 0}, "n": 0}},
        "gaps": [_gap("no-vest", "coco_size", "M", 0, 8)],
        "verdict": "FAIL",
    }
    plan = plan_balance(report)
    act = plan["actions"][0]
    assert act["engine"] == "bridges_ppe"
    assert act["params"]["complete_absence"] is True
