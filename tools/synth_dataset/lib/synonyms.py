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

# Legacy list ``ensure_person_for`` → copy_anchor (no anthropometry in code).
_COPY_ANCHOR_GEOM: dict[str, Any] = {
    "scale_w": 1.0,
    "scale_h": 1.0,
    "shift_y": 0.0,
    "shift_ref": "old_h",
    "box_from": "copy_anchor",
}


@dataclass
class HostGeom:
    """How to invent a host box from an attachment (or scale an absence box)."""

    scale_w: float = 1.0
    scale_h: float = 1.0
    shift_y: float = 0.0
    shift_ref: str = "old_h"  # "old_h" | "new_h"
    box_from: str = "scale_anchor"  # or "copy_anchor"


@dataclass
class AbsenceInferRule:
    """Infer an absence class when an anchor lacks a presence class.

    Example (PPE): for each host without overlapping ``vest``, invent a
    ``no-vest`` box. SAM3 cannot detect negative labels.
    """

    anchor: str
    presence: str
    absence: str
    box_from: str = "scale_anchor"
    scale_w: float = 0.85
    scale_h: float = 0.55
    shift_y: float = -0.12
    shift_ref: str = "old_h"


@dataclass
class AbsenceRules:
    """Post-SAM3 label completion for classes the detector cannot see.

    Empty ``host_class`` → no host invention / orphan filter (object-agnostic).
    """

    contain_thr: float = 0.6
    host_class: str = ""
    max_invented_hosts_per_image: int = 3
    max_bare_hosts_per_image: int = 3
    host_nms_iou: float = 0.5
    host_max_detections: int | None = None
    host_crop_attachments: bool = False
    require_host_containment: list[str] = field(default_factory=list)
    ensure_host_for: dict[str, HostGeom] = field(default_factory=dict)
    mutex_pairs: list[tuple[str, str]] = field(default_factory=list)
    infer_absence: list[AbsenceInferRule] = field(default_factory=list)

    # Back-compat aliases (read by call sites during transition)
    @property
    def iou_thr(self) -> float:
        return self.contain_thr

    @property
    def person_class(self) -> str:
        return self.host_class

    @property
    def ensure_person_for(self) -> list[str]:
        return list(self.ensure_host_for.keys())


@dataclass
class BridgePack:
    """Merged bridge pack (possibly from several JSON files)."""

    root_ignore: set[str] = field(default_factory=set)
    bridges: dict[str, str] = field(default_factory=dict)
    skip_sam3: set[str] = field(default_factory=set)
    absence: AbsenceRules = field(default_factory=AbsenceRules)
    sources: list[str] = field(default_factory=list)

    def absence_class_names(self) -> set[str]:
        """Classes the detector cannot see (skip_sam3 ∪ infer_absence.absence)."""
        out: set[str] = set(self.skip_sam3)
        for rule in self.absence.infer_absence:
            if rule.absence:
                out.add(rule.absence)
        return out

    def effective_mutex_pairs(self) -> list[tuple[str, str]]:
        """Explicit mutex_pairs plus (presence, absence) from infer rules."""
        seen: set[tuple[str, str]] = set()
        out: list[tuple[str, str]] = []
        for a, b in self.absence.mutex_pairs:
            key = (a, b) if a <= b else (b, a)
            if key not in seen:
                seen.add(key)
                out.append((a, b))
        for rule in self.absence.infer_absence:
            if not rule.presence or not rule.absence:
                continue
            key = (
                (rule.presence, rule.absence)
                if rule.presence <= rule.absence
                else (rule.absence, rule.presence)
            )
            if key not in seen:
                seen.add(key)
                out.append((rule.presence, rule.absence))
        return out

    def merge(self, other: "BridgePack") -> "BridgePack":
        self.root_ignore |= other.root_ignore
        self.bridges.update(other.bridges)
        self.skip_sam3 |= other.skip_sam3
        oa = other.absence
        sa = self.absence
        if oa.host_class:
            sa.host_class = oa.host_class
        if oa.contain_thr != 0.6:
            sa.contain_thr = oa.contain_thr
        if oa.max_invented_hosts_per_image != 3:
            sa.max_invented_hosts_per_image = oa.max_invented_hosts_per_image
        if oa.max_bare_hosts_per_image != 3:
            sa.max_bare_hosts_per_image = oa.max_bare_hosts_per_image
        if oa.host_nms_iou != 0.5:
            sa.host_nms_iou = oa.host_nms_iou
        if oa.host_max_detections is not None:
            sa.host_max_detections = oa.host_max_detections
        if oa.host_crop_attachments:
            sa.host_crop_attachments = True
        for n in oa.require_host_containment:
            if n not in sa.require_host_containment:
                sa.require_host_containment.append(n)
        sa.ensure_host_for.update(oa.ensure_host_for)
        for pair in oa.mutex_pairs:
            if pair not in sa.mutex_pairs and (pair[1], pair[0]) not in sa.mutex_pairs:
                sa.mutex_pairs.append(pair)
        if oa.infer_absence:
            sa.infer_absence.extend(oa.infer_absence)
        self.sources.extend(other.sources)
        return self


def _parse_geom(raw: dict[str, Any] | None, *, defaults: HostGeom | None = None) -> HostGeom:
    d = defaults or HostGeom()
    if not raw:
        return HostGeom(
            scale_w=d.scale_w,
            scale_h=d.scale_h,
            shift_y=d.shift_y,
            shift_ref=d.shift_ref,
            box_from=d.box_from,
        )
    return HostGeom(
        scale_w=float(raw.get("scale_w", d.scale_w)),
        scale_h=float(raw.get("scale_h", d.scale_h)),
        shift_y=float(raw.get("shift_y", d.shift_y)),
        shift_ref=str(raw.get("shift_ref") or d.shift_ref),
        box_from=str(raw.get("box_from") or d.box_from),
    )


def _parse_ensure_host_for(raw: Any) -> dict[str, HostGeom]:
    """Accept map {name: geom} or legacy list [name, ...] → copy_anchor."""
    out: dict[str, HostGeom] = {}
    if raw is None:
        return out
    if isinstance(raw, list):
        for item in raw:
            name = str(item).strip()
            if name:
                out[name] = HostGeom(**_COPY_ANCHOR_GEOM)
        return out
    if isinstance(raw, dict):
        for k, v in raw.items():
            name = str(k).strip()
            if not name:
                continue
            if isinstance(v, dict):
                out[name] = _parse_geom(v)
            else:
                out[name] = HostGeom(**_COPY_ANCHOR_GEOM)
    return out


def _parse_absence(raw: dict[str, Any] | None) -> AbsenceRules:
    if not raw:
        return AbsenceRules()

    # host_class: only if key present (person_class alias only if key present)
    host_class = ""
    if "host_class" in raw:
        host_class = str(raw.get("host_class") or "").strip()
    elif "person_class" in raw:
        host_class = str(raw.get("person_class") or "").strip()

    contain_thr = 0.6
    if "contain_thr" in raw:
        contain_thr = float(raw["contain_thr"])
    elif "iou_thr" in raw:
        # Legacy IoU threshold was 0.05; map to containment default unless
        # caller already migrated. Prefer contain_thr when both present.
        contain_thr = 0.6

    ensure_raw = raw.get("ensure_host_for")
    if ensure_raw is None and "ensure_person_for" in raw:
        ensure_raw = raw.get("ensure_person_for")
    ensure_host_for = _parse_ensure_host_for(ensure_raw)

    require = [
        str(x).strip()
        for x in (raw.get("require_host_containment") or [])
        if str(x).strip()
    ]

    mutex: list[tuple[str, str]] = []
    for item in raw.get("mutex_pairs") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            a, b = str(item[0]).strip(), str(item[1]).strip()
            if a and b:
                mutex.append((a, b))

    infer: list[AbsenceInferRule] = []
    for item in raw.get("infer_absence") or []:
        if not isinstance(item, dict):
            continue
        anchor = str(item.get("anchor") or "").strip()
        presence = str(item.get("presence") or "").strip()
        absence = str(item.get("absence") or "").strip()
        if not (anchor and presence and absence):
            continue
        box_from = str(item.get("box_from") or "scale_anchor")
        # Preset: torso_from_anchor → legacy torso scales
        if box_from == "torso_from_anchor":
            infer.append(
                AbsenceInferRule(
                    anchor=anchor,
                    presence=presence,
                    absence=absence,
                    box_from="scale_anchor",
                    scale_w=float(item.get("scale_w", 0.85)),
                    scale_h=float(item.get("scale_h", 0.55)),
                    shift_y=float(item.get("shift_y", -0.12)),
                    shift_ref=str(item.get("shift_ref") or "old_h"),
                )
            )
        elif box_from == "copy_anchor":
            infer.append(
                AbsenceInferRule(
                    anchor=anchor,
                    presence=presence,
                    absence=absence,
                    box_from="copy_anchor",
                    scale_w=1.0,
                    scale_h=1.0,
                    shift_y=0.0,
                    shift_ref="old_h",
                )
            )
        else:
            infer.append(
                AbsenceInferRule(
                    anchor=anchor,
                    presence=presence,
                    absence=absence,
                    box_from="scale_anchor",
                    scale_w=float(item.get("scale_w", 0.85)),
                    scale_h=float(item.get("scale_h", 0.55)),
                    shift_y=float(item.get("shift_y", -0.12)),
                    shift_ref=str(item.get("shift_ref") or "old_h"),
                )
            )

    host_max_det = raw.get("host_max_detections")
    return AbsenceRules(
        contain_thr=contain_thr,
        host_class=host_class,
        max_invented_hosts_per_image=int(
            raw.get("max_invented_hosts_per_image", 3)
        ),
        max_bare_hosts_per_image=int(raw.get("max_bare_hosts_per_image", 3)),
        host_nms_iou=float(raw.get("host_nms_iou", 0.5)),
        host_max_detections=int(host_max_det) if host_max_det is not None else None,
        host_crop_attachments=bool(raw.get("host_crop_attachments", False)),
        require_host_containment=require,
        ensure_host_for=ensure_host_for,
        mutex_pairs=mutex,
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
