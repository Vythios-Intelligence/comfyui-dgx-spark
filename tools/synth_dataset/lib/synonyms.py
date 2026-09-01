"""Pluggable ontology → SAM3 bridges and optional absence-completion rules.

Domain knowledge (PPE hard-hat phrasing, negative labels SAM3 cannot detect,
rebar end phrasing, …) lives in JSON packs under ``bridges/``, not in code.

Default behaviour with no pack: identity mapping (class name = SAM3 phrase),
no absence completion. Load one or more packs with ``--bridges``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BRIDGES_DIR = HERE.parent / "bridges"


@dataclass
class AbsenceInferRule:
    """Infer an absence class when an anchor lacks a presence class.

    Example (PPE): for each ``person`` without overlapping ``vest``,
    invent a ``no-vest`` torso box. SAM3 cannot detect negative labels.
    """

    anchor: str
    presence: str
    absence: str
    box_from: str = "torso_from_anchor"  # or "copy_anchor"


@dataclass
class AbsenceRules:
    """Post-SAM3 label completion for classes the detector cannot see."""

    iou_thr: float = 0.05
    ensure_person_for: list[str] = field(default_factory=list)
    person_class: str = "person"
    infer_absence: list[AbsenceInferRule] = field(default_factory=list)


@dataclass
class BridgePack:
    """Merged bridge pack (possibly from several JSON files)."""

    root_ignore: set[str] = field(default_factory=set)
    bridges: dict[str, str] = field(default_factory=dict)
    skip_sam3: set[str] = field(default_factory=set)
    absence: AbsenceRules = field(default_factory=AbsenceRules)
    sources: list[str] = field(default_factory=list)

    def merge(self, other: "BridgePack") -> "BridgePack":
        self.root_ignore |= other.root_ignore
        self.bridges.update(other.bridges)
        self.skip_sam3 |= other.skip_sam3
        if other.absence.ensure_person_for:
            # de-dupe preserve order
            seen = set(self.absence.ensure_person_for)
            for n in other.absence.ensure_person_for:
                if n not in seen:
                    self.absence.ensure_person_for.append(n)
                    seen.add(n)
        if other.absence.infer_absence:
            self.absence.infer_absence.extend(other.absence.infer_absence)
        if other.absence.iou_thr != 0.05:
            self.absence.iou_thr = other.absence.iou_thr
        if other.absence.person_class != "person":
            self.absence.person_class = other.absence.person_class
        self.sources.extend(other.sources)
        return self


def _parse_absence(raw: dict[str, Any] | None) -> AbsenceRules:
    if not raw:
        return AbsenceRules()
    infer: list[AbsenceInferRule] = []
    for item in raw.get("infer_absence") or []:
        if not isinstance(item, dict):
            continue
        anchor = str(item.get("anchor") or "").strip()
        presence = str(item.get("presence") or "").strip()
        absence = str(item.get("absence") or "").strip()
        if not (anchor and presence and absence):
            continue
        infer.append(
            AbsenceInferRule(
                anchor=anchor,
                presence=presence,
                absence=absence,
                box_from=str(item.get("box_from") or "torso_from_anchor"),
            )
        )
    return AbsenceRules(
        iou_thr=float(raw.get("iou_thr", 0.05)),
        ensure_person_for=[
            str(x).strip() for x in (raw.get("ensure_person_for") or []) if str(x).strip()
        ],
        person_class=str(raw.get("person_class") or "person").strip() or "person",
        infer_absence=infer,
    )


def load_bridge_pack(path: Path | str) -> BridgePack:
    p = Path(path)
    if not p.is_file():
        # allow short names: ppe → bridges/ppe.json
        alt = BRIDGES_DIR / f"{p.name}.json" if not str(path).endswith(".json") else BRIDGES_DIR / p.name
        if alt.is_file():
            p = alt
        else:
            raise FileNotFoundError(f"bridge pack not found: {path}")
    data = json.loads(p.read_text(encoding="utf-8"))
    bridges_raw = data.get("bridges") or {}
    bridges: dict[str, str] = {}
    skip: set[str] = set()
    for k, v in bridges_raw.items():
        key = str(k).strip()
        if not key:
            continue
        if v is None or (isinstance(v, str) and not v.strip()):
            skip.add(key)
            continue
        bridges[key] = str(v).strip()
    for name in data.get("skip_sam3") or []:
        n = str(name).strip()
        if n:
            skip.add(n)
    return BridgePack(
        root_ignore={str(x).strip() for x in (data.get("root_ignore") or []) if str(x).strip()},
        bridges=bridges,
        skip_sam3=skip,
        absence=_parse_absence(data.get("absence_rules")),
        sources=[str(p)],
    )


def load_bridge_packs(paths: list[Path | str] | None) -> BridgePack:
    """Load and merge packs. Empty / None → empty pack (identity labelling)."""
    merged = BridgePack()
    if not paths:
        return merged
    for raw in paths:
        if raw is None:
            continue
        merged.merge(load_bridge_pack(raw))
    return merged


def parse_bridges_arg(values: list[str] | None) -> list[Path]:
    """CLI ``--bridges`` may be repeated or comma-separated short names/paths."""
    out: list[Path] = []
    if not values:
        return out
    for v in values:
        for part in str(v).split(","):
            part = part.strip()
            if not part:
                continue
            p = Path(part)
            if p.is_file():
                out.append(p)
                continue
            alt = BRIDGES_DIR / (part if part.endswith(".json") else f"{part}.json")
            if alt.is_file():
                out.append(alt)
            else:
                raise SystemExit(f"--bridges not found: {part} (tried {alt})")
    return out


# ---------------------------------------------------------------------------
# Mapping API (used by annotate)
# ---------------------------------------------------------------------------


def ontology_aliases(source_coco: dict) -> dict[str, list[str]]:
    """category name → aliases[] from ontology JSON (optional field)."""
    out: dict[str, list[str]] = {}
    for c in source_coco.get("categories") or []:
        name = str(c.get("name") or "").strip()
        if not name:
            continue
        raw = c.get("aliases") or []
        aliases = [str(a).strip() for a in raw if str(a).strip() and str(a).strip() != name]
        if aliases:
            out[name] = aliases
    return out


def to_sam3(
    ontology_name: str,
    pack: BridgePack | None = None,
    *,
    allow_identity: bool = True,
    aliases: dict[str, list[str]] | None = None,
) -> str | None:
    """Map ontology class → primary SAM3 phrase, or None to skip SAM3."""
    pack = pack or BridgePack()
    if ontology_name in pack.root_ignore:
        return None
    if ontology_name in pack.skip_sam3:
        return None
    if ontology_name in pack.bridges:
        return pack.bridges[ontology_name]
    # Prefer first ontology alias as SAM3 phrase when present (domain-neutral).
    if aliases and ontology_name in aliases and aliases[ontology_name]:
        return aliases[ontology_name][0]
    if allow_identity:
        return ontology_name
    return None


def sam3_phrases_for_class(
    ontology_name: str,
    pack: BridgePack | None = None,
    *,
    allow_identity: bool = True,
    aliases: dict[str, list[str]] | None = None,
) -> list[str]:
    """All SAM3 phrases that should write into this ontology class.

    Order: explicit bridge (if any), else identity / first alias, then remaining aliases.
    """
    pack = pack or BridgePack()
    primary = to_sam3(
        ontology_name, pack, allow_identity=allow_identity, aliases=aliases
    )
    if primary is None:
        return []
    phrases: list[str] = [primary]
    for a in (aliases or {}).get(ontology_name, []):
        if a not in phrases:
            phrases.append(a)
    return phrases


def sam3_classes_for(
    allowed_ontology: list[str] | set[str],
    pack: BridgePack | None = None,
    *,
    allow_identity: bool = True,
    aliases: dict[str, list[str]] | None = None,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Return (sam3_phrases, bridged_ontology_names, phrase→ontology).

    Multiple phrases may map to the same ontology class (aliases).
    """
    pack = pack or BridgePack()
    sam3: list[str] = []
    bridged: list[str] = []
    phrase_to_ont: dict[str, str] = {}
    seen_phrase: set[str] = set()
    for name in allowed_ontology:
        phrases = sam3_phrases_for_class(
            name, pack, allow_identity=allow_identity, aliases=aliases
        )
        if not phrases:
            continue
        if name not in bridged:
            bridged.append(name)
        for ph in phrases:
            if ph in seen_phrase:
                continue
            seen_phrase.add(ph)
            sam3.append(ph)
            phrase_to_ont.setdefault(ph, name)
    return sam3, bridged, phrase_to_ont


# Back-compat names used by older imports / docs
ROOT_IGNORE: set[str] = set()  # empty unless a pack is loaded
SAFE_ONTOLOGY_TO_SAM3: dict[str, str] = {}
SAM3_TO_ONTOLOGY: dict[str, str] = {}
