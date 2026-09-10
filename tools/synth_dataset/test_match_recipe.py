"""Ontology/bridge matching is by category overlap, not hardcoded class names."""

from __future__ import annotations

from pathlib import Path

import json

from lib.match_recipe import (
    assert_bridges_for_ontology,
    best_bridge,
    best_ontology,
    bridge_status_from_meta,
    match_recipe,
    ontology_names,
)

HERE = Path(__file__).resolve().parent
ONTOLOGIES = HERE / "ontologies"
BRIDGES = HERE / "bridges"


def test_unknown_classes_match_nothing() -> None:
    assert best_ontology({"widget", "gizmo"}, ONTOLOGIES) is None
    assert best_bridge({"widget", "gizmo"}, BRIDGES) is None
    recipe = match_recipe(
        {"categories": [{"id": 1, "name": "widget"}, {"id": 2, "name": "gizmo"}]}
    )
    assert recipe["ontology"] is None
    assert recipe["bridge"] is None


def test_overlap_picks_an_in_repo_ontology() -> None:
    paths = sorted(ONTOLOGIES.glob("*.json"))
    assert paths, "expected in-repo ontologies/*.json"
    sample = next(iter(ontology_names(paths[0])))
    hit = best_ontology({sample}, ONTOLOGIES)
    assert hit is not None
    assert hit["n_overlap"] >= 1
    assert Path(hit["path"]).is_file()


def test_assert_bridges_noop_when_no_pack() -> None:
    assert_bridges_for_ontology(
        {"categories": [{"id": 1, "name": "widget"}]},
        bridges_arg=None,
        complete_absence=False,
        bridges_dir=BRIDGES,
    )


def test_assert_bridges_required_when_pack_overlaps() -> None:
    coco = json.loads((ONTOLOGIES / "construction_ppe.json").read_text(encoding="utf-8"))
    try:
        assert_bridges_for_ontology(
            coco, bridges_arg=None, complete_absence=False, bridges_dir=BRIDGES
        )
    except ValueError as exc:
        assert "--bridges" in str(exc)
    else:
        raise AssertionError("expected ValueError for empty --bridges")


def test_assert_bridges_requires_absence_flag() -> None:
    coco = json.loads((ONTOLOGIES / "construction_ppe.json").read_text(encoding="utf-8"))
    try:
        assert_bridges_for_ontology(
            coco, bridges_arg=["ppe"], complete_absence=False, bridges_dir=BRIDGES
        )
    except ValueError as exc:
        assert "--complete-absence" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing --complete-absence")


def test_assert_bridges_ok_with_both_flags() -> None:
    coco = json.loads((ONTOLOGIES / "construction_ppe.json").read_text(encoding="utf-8"))
    assert_bridges_for_ontology(
        coco, bridges_arg=["ppe"], complete_absence=True, bridges_dir=BRIDGES
    )


def test_bridge_status_from_meta_empty_bridges() -> None:
    coco = json.loads((ONTOLOGIES / "construction_ppe.json").read_text(encoding="utf-8"))
    st = bridge_status_from_meta(coco, {"bridges": [], "complete_absence": False})
    assert st["ok"] is False
    assert st["reason"] == "missing_bridges"


def test_bridge_status_from_meta_ok() -> None:
    coco = json.loads((ONTOLOGIES / "construction_ppe.json").read_text(encoding="utf-8"))
    st = bridge_status_from_meta(
        coco, {"bridges": [str(BRIDGES / "ppe.json")], "complete_absence": True}
    )
    assert st["ok"] is True
