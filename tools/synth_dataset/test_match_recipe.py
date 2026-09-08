"""Ontology/bridge matching is by category overlap, not hardcoded class names."""

from __future__ import annotations

from pathlib import Path

from lib.match_recipe import best_bridge, best_ontology, match_recipe, ontology_names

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
