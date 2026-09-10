"""Tests for view_judge (symmetric host floor / ceiling)."""

from __future__ import annotations

from lib.view_judge import judge_view


def test_host_floor_fails():
    v = judge_view(
        view_class_counts={"person": 1, "helmet": 1},
        seed_class_counts={"person": 3, "helmet": 3},
        host_class="person",
        max_count_ratio=2.0,
    )
    assert v["pass"] is False
    assert "count_floor" in v["reasons"]


def test_host_ceiling_fails():
    v = judge_view(
        view_class_counts={"person": 7},
        seed_class_counts={"person": 3},
        host_class="person",
        max_count_ratio=2.0,
    )
    assert v["pass"] is False
    assert "count_explode" in v["reasons"]


def test_attachment_no_floor():
    # helmet 1 vs seed 3 is OK (no floor on attachments)
    v = judge_view(
        view_class_counts={"person": 3, "helmet": 1},
        seed_class_counts={"person": 3, "helmet": 3},
        host_class="person",
        max_count_ratio=2.0,
    )
    assert v["pass"] is True


def test_near_black():
    v = judge_view(
        view_class_counts={"person": 1},
        luma=0.5,
        luma_min=2.0,
    )
    assert v["pass"] is False
    assert "near_black_luma" in v["reasons"]


def test_without_seed_counts_only_luma_invented():
    v = judge_view(
        view_class_counts={"person": 1},
        n_invented=1,
        max_invented=3,
    )
    assert v["pass"] is True


def test_flagged_fails():
    v = judge_view(view_class_counts={}, flagged=True)
    assert v["pass"] is False
    assert "invent_flagged" in v["reasons"]


def test_extra_positive():
    v = judge_view(
        view_class_counts={"person": 1, "vest": 2},
        seed_class_counts={"person": 1},
        host_class="person",
        absence_classes={"no-vest"},
    )
    assert v["pass"] is False
    assert "extra_class" in v["reasons"]


def test_kit_attachment_not_extra():
    v = judge_view(
        view_class_counts={"person": 1, "vest": 1},
        seed_class_counts={"person": 1},
        host_class="person",
        absence_classes={"no-vest"},
        kit_classes={"helmet", "no-helmet", "vest"},
    )
    assert v["pass"] is True
