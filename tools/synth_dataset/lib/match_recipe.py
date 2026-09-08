"""Pick in-repo SAM3 ontology / bridge pack by category-name overlap.

No dataset-specific class names. Returns None when nothing matches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ONTOLOGIES_DIR = HERE.parent / "ontologies"
BRIDGES_DIR = HERE.parent / "bridges"


def _cat_names(coco: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for c in coco.get("categories") or []:
        if isinstance(c, dict) and c.get("name"):
            names.add(str(c["name"]).strip())
    return {n for n in names if n}


def _fold(names: set[str]) -> set[str]:
    return {n.casefold() for n in names}


def ontology_names(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return set()
    return _cat_names(data)


def best_ontology(
    dump_classes: set[str],
    ont_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Ontology JSON with the most overlapping category names, or None."""
    wanted = _fold(dump_classes)
    if not wanted:
        return None
    root = ont_dir or ONTOLOGIES_DIR
    best: dict[str, Any] | None = None
    for path in sorted(root.glob("*.json")):
        names = ontology_names(path)
        overlap = wanted & _fold(names)
        if not overlap:
            continue
        row = {
            "path": str(path),
            "n_overlap": len(overlap),
            "overlap": sorted(overlap),
        }
        if best is None or row["n_overlap"] > best["n_overlap"]:
            best = row
    return best


def bridge_class_names(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return set()
    names: set[str] = set()
    names.update(str(k) for k in (data.get("bridges") or {}))
    names.update(str(x) for x in (data.get("skip_sam3") or []))
    abs_rules = data.get("absence_rules") or {}
    if isinstance(abs_rules, dict):
        if abs_rules.get("person_class"):
            names.add(str(abs_rules["person_class"]))
        names.update(str(x) for x in (abs_rules.get("ensure_person_for") or []))
        for rule in abs_rules.get("infer_absence") or []:
            if isinstance(rule, dict):
                for key in ("anchor", "presence", "absence"):
                    if rule.get(key):
                        names.add(str(rule[key]))
    return {n.strip() for n in names if str(n).strip()}


def best_bridge(
    dump_classes: set[str],
    bridges_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Bridge pack stem with the most overlapping class names, or None."""
    wanted = _fold(dump_classes)
    if not wanted:
        return None
    root = bridges_dir or BRIDGES_DIR
    best: dict[str, Any] | None = None
    for path in sorted(root.glob("*.json")):
        names = bridge_class_names(path)
        overlap = wanted & _fold(names)
        if not overlap:
            continue
        row = {
            "id": path.stem,
            "path": str(path),
            "n_overlap": len(overlap),
            "overlap": sorted(overlap),
        }
        if best is None or row["n_overlap"] > best["n_overlap"]:
            best = row
    return best


def match_recipe(coco: dict[str, Any]) -> dict[str, Any]:
    classes = _cat_names(coco)
    return {
        "classes": sorted(classes),
        "ontology": best_ontology(classes),
        "bridge": best_bridge(classes),
    }
