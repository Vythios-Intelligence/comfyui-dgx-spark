"""Optional SAM3 open-vocab bridges for COCO ontology class names.

Absence-style or domain-specific COCO names may fail as SAM3 text prompts.
Map only *safe* bridges ontology_name → sam3_phrase, then remap back.
Classes without a safe bridge are omitted from SAM3 annotation.
"""

from __future__ import annotations

# Roboflow root category — never treat as an object.
ROOT_IGNORE = {"construction-safety"}

SAFE_ONTOLOGY_TO_SAM3: dict[str, str] = {
    # PPE
    "helmet": "hard hat",
    "no-helmet": "bare head",
    "vest": "safety vest",
    "person": "person",
    # Construction rebar (first inventory object). Empirically SAM3 needs
    # "circular metal end" — "rebar" / "rebar end" often return 0 dets.
    "rebar": "circular metal end",
    "steel bar": "circular metal end",
    "rebar end": "circular metal end",
    "rebar_end": "circular metal end",
}

SAM3_TO_ONTOLOGY: dict[str, str] = {v: k for k, v in SAFE_ONTOLOGY_TO_SAM3.items()}


def to_sam3(ontology_name: str, *, allow_identity: bool = False) -> str | None:
    if ontology_name in ROOT_IGNORE:
        return None
    if ontology_name in SAFE_ONTOLOGY_TO_SAM3:
        return SAFE_ONTOLOGY_TO_SAM3[ontology_name]
    if allow_identity:
        return ontology_name
    return None


def to_ontology(sam3_or_name: str) -> str | None:
    if sam3_or_name in SAM3_TO_ONTOLOGY:
        return SAM3_TO_ONTOLOGY[sam3_or_name]
    if sam3_or_name in SAFE_ONTOLOGY_TO_SAM3:
        return sam3_or_name
    return None


def sam3_classes_for(
    allowed_ontology: list[str] | set[str],
    *,
    allow_identity: bool = False,
) -> tuple[list[str], list[str]]:
    """Return (sam3_phrases, bridged_ontology_names)."""
    sam3: list[str] = []
    bridged: list[str] = []
    seen: set[str] = set()
    for name in allowed_ontology:
        phrase = to_sam3(name, allow_identity=allow_identity)
        if phrase is None:
            continue
        if phrase not in seen:
            sam3.append(phrase)
            seen.add(phrase)
        if name not in bridged:
            bridged.append(name)
    return sam3, bridged
