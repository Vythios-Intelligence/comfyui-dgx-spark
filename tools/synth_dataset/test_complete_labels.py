"""Tests for complete_absence_labels (host/attachment, no Comfy)."""

from __future__ import annotations

from dataclasses import replace

from lib.complete_labels import complete_absence_labels
from lib.synonyms import (
    AbsenceInferRule,
    AbsenceRules,
    BridgePack,
    HostGeom,
    load_bridge_pack,
)


CLASSES = ["helmet", "no-helmet", "vest", "no-vest", "person"]


def _line(cid: int, cx: float, cy: float, w: float, h: float) -> str:
    return f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def test_noop_without_host():
    lines = [_line(0, 0.5, 0.5, 0.1, 0.1)]
    out, stats = complete_absence_labels(lines, CLASSES, BridgePack())
    assert out == lines
    assert stats["n_invented"] == 0


def test_contained_attachment_does_not_invent():
    # person covers helmet fully
    lines = [
        _line(4, 0.5, 0.5, 0.4, 0.8),  # person
        _line(0, 0.5, 0.25, 0.1, 0.1),  # helmet inside person
    ]
    pack = load_bridge_pack("ppe")
    out, stats = complete_absence_labels(lines, CLASSES, pack)
    persons = [ln for ln in out if ln.startswith("4 ")]
    assert len(persons) == 1
    assert stats["n_invented"] == 0


def test_orphan_cap_drops_all():
    # 5 orphan helmets, max_invented=3 → drop all, invent none
    lines = [_line(0, 0.1 * (i + 1), 0.1, 0.05, 0.05) for i in range(5)]
    pack = load_bridge_pack("ppe")
    out, stats = complete_absence_labels(lines, CLASSES, pack)
    assert stats["flagged"] is True
    assert stats["n_invented"] == 0
    assert all(not ln.startswith("0 ") for ln in out)


def test_single_orphan_invents_host():
    lines = [_line(0, 0.5, 0.2, 0.08, 0.08)]  # helmet alone
    pack = load_bridge_pack("ppe")
    out, stats = complete_absence_labels(lines, CLASSES, pack)
    assert stats["n_invented"] == 1
    assert any(ln.startswith("4 ") for ln in out)  # person
    assert any(ln.startswith("0 ") for ln in out)  # helmet kept
    # no-vest should appear on invented person (no vest)
    assert any(ln.startswith("3 ") for ln in out)


def test_vest_geometry_differs_from_helmet():
    helmet_lines = [_line(0, 0.5, 0.2, 0.08, 0.08)]
    vest_lines = [_line(2, 0.5, 0.5, 0.15, 0.2)]
    pack = load_bridge_pack("ppe")
    h_out, _ = complete_absence_labels(helmet_lines, CLASSES, pack)
    v_out, _ = complete_absence_labels(vest_lines, CLASSES, pack)
    h_person = next(ln for ln in h_out if ln.startswith("4 "))
    v_person = next(ln for ln in v_out if ln.startswith("4 "))
    _, _, _, hw, hh = h_person.split()
    _, _, _, vw, vh = v_person.split()
    # helmet → tall person (h*6), vest → shorter (h*1.9)
    assert float(hh) > float(vh)


def test_generic_shelf_ontology():
    names = ["shelf", "price_tag", "no_tag"]
    rules = AbsenceRules(
        contain_thr=0.6,
        host_class="shelf",
        max_invented_hosts_per_image=3,
        require_host_containment=["price_tag"],
        ensure_host_for={
            "price_tag": HostGeom(scale_w=3.0, scale_h=2.0, shift_y=0.0, shift_ref="old_h"),
        },
        infer_absence=[
            AbsenceInferRule(
                anchor="shelf",
                presence="price_tag",
                absence="no_tag",
                box_from="copy_anchor",
            )
        ],
    )
    pack = BridgePack(absence=rules, skip_sam3={"no_tag"})
    # orphan price_tag → invent shelf + keep tag; no_tag not added (has presence)
    lines = [_line(1, 0.5, 0.5, 0.1, 0.05)]
    out, stats = complete_absence_labels(lines, names, pack)
    assert stats["n_invented"] == 1
    assert any(ln.startswith("0 ") for ln in out)  # shelf
    assert any(ln.startswith("1 ") for ln in out)  # price_tag
    # shelf with tag should not get no_tag
    assert not any(ln.startswith("2 ") for ln in out)


def test_ppe_host_crop_flag():
    pack = load_bridge_pack("ppe")
    assert pack.absence.host_crop_attachments is True


def test_ppe_absence_classes_only_novest():
    pack = load_bridge_pack("ppe")
    assert pack.absence_class_names() == {"no-vest"}
    assert pack.absence.host_class == "person"


def test_bare_hosts_over_cap_all_dropped():
    # 1 supported person + 4 bare → drop all bare (cap 3)
    lines = [
        _line(4, 0.2, 0.5, 0.2, 0.4),
        _line(0, 0.2, 0.35, 0.08, 0.08),  # helmet in first person
        _line(4, 0.5, 0.2, 0.15, 0.3),
        _line(4, 0.5, 0.6, 0.15, 0.3),
        _line(4, 0.8, 0.3, 0.15, 0.3),
        _line(4, 0.8, 0.7, 0.15, 0.3),
    ]
    pack = load_bridge_pack("ppe")
    out, stats = complete_absence_labels(lines, CLASSES, pack)
    persons = [ln for ln in out if ln.startswith("4 ")]
    assert len(persons) == 1
    assert stats["n_hosts_pruned"] >= 4
    assert stats["flagged"] is True


def test_few_bare_hosts_kept():
    # 1 supported + 1 bare ≤ cap → keep both; bare gets no-vest
    lines = [
        _line(4, 0.25, 0.5, 0.25, 0.5),
        _line(0, 0.25, 0.3, 0.08, 0.08),
        _line(4, 0.75, 0.5, 0.25, 0.5),
    ]
    pack = load_bridge_pack("ppe")
    out, stats = complete_absence_labels(lines, CLASSES, pack)
    persons = [ln for ln in out if ln.startswith("4 ")]
    assert len(persons) == 2
    assert stats["flagged"] is False
    assert any(ln.startswith("3 ") for ln in out)


def test_overlapping_hosts_nms_keeps_tighter():
    # Two overlapping persons; helmet only in the smaller one
    lines = [
        _line(4, 0.5, 0.5, 0.6, 0.8),  # large
        _line(4, 0.5, 0.4, 0.2, 0.35),  # small, contains helmet
        _line(0, 0.5, 0.32, 0.08, 0.08),
    ]
    pack = load_bridge_pack("ppe")
    out, _ = complete_absence_labels(lines, CLASSES, pack)
    persons = [ln for ln in out if ln.startswith("4 ")]
    assert len(persons) == 1
    _, cx, cy, w, h = persons[0].split()
    assert float(w) < 0.4


def test_nms_drops_attachment_only_in_removed_host():
    # Partial overlap: helmet in the tighter host, vest only in the other.
    # Lower NMS IoU so these two count as duplicates; vest must drop.
    lines = [
        _line(4, 0.38, 0.55, 0.40, 0.55),
        _line(4, 0.58, 0.42, 0.28, 0.42),
        _line(0, 0.62, 0.28, 0.08, 0.08),
        _line(2, 0.22, 0.62, 0.12, 0.16),
    ]
    pack = load_bridge_pack("ppe")
    pack = BridgePack(
        root_ignore=pack.root_ignore,
        bridges=pack.bridges,
        skip_sam3=pack.skip_sam3,
        absence=replace(pack.absence, host_nms_iou=0.15),
        sources=pack.sources,
    )
    out, stats = complete_absence_labels(lines, CLASSES, pack)
    persons = [ln for ln in out if ln.startswith("4 ")]
    assert len(persons) == 1
    _, _, _, w, _h = persons[0].split()
    assert float(w) < 0.35
    assert not any(ln.startswith("2 ") for ln in out)
    assert stats["n_dropped"] >= 1
