# Bridge packs (optional)

Object-agnostic labelling uses **class names as SAM3 phrases** by default.
When a COCO/ontology name is a bad open-vocab prompt (or SAM3 cannot see a
negative class), load an optional **bridge pack**:

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py label \
  --image /srv/vythios/shared/comfy/input/YOUR.png \
  --source-coco tools/synth_dataset/ontologies/construction_ppe.json \
  --bridges ppe \
  --complete-absence
```

Short names resolve to files in this directory (`ppe` → `ppe.json`).
Repeat `--bridges` or pass comma-separated names to merge packs.

## Schema

```json
{
  "root_ignore": ["construction-safety"],
  "bridges": {
    "helmet": "hard hat",
    "person": "person"
  },
  "skip_sam3": ["no-vest"],
  "absence_rules": {
    "contain_thr": 0.6,
    "host_class": "person",
    "max_invented_hosts_per_image": 3,
    "require_host_containment": ["helmet", "vest"],
    "ensure_host_for": {
      "helmet": {"scale_w": 2.2, "scale_h": 6.0, "shift_y": 0.28, "shift_ref": "new_h"},
      "vest": {"scale_w": 1.15, "scale_h": 1.9, "shift_y": 0.15, "shift_ref": "new_h"}
    },
    "mutex_pairs": [["helmet", "no-helmet"], ["vest", "no-vest"]],
    "infer_absence": [
      {
        "anchor": "person",
        "presence": "vest",
        "absence": "no-vest",
        "box_from": "scale_anchor",
        "scale_w": 0.85,
        "scale_h": 0.55,
        "shift_y": -0.12,
        "shift_ref": "old_h"
      }
    ]
  }
}
```

| Field | Meaning |
|---|---|
| `bridges` | ontology name → SAM3 text prompt |
| `skip_sam3` | classes never sent to SAM3 (filled only by absence rules) |
| `absence_rules.host_class` | host / container class (empty → no host filter) |
| `absence_rules.require_host_containment` | drop attachments not contained in a host |
| `absence_rules.max_bare_hosts_per_image` | if more hosts lack any attachment, drop all bare hosts |
| `absence_rules.host_nms_iou` | NMS overlapping/nested hosts (prefer more attachments, then tighter box) |
| `absence_rules.host_max_detections` | SAM3 `max_detections` only for `host_class` (optional) |
| `absence_rules.host_crop_attachments` | run attachment phrases on padded host crops, not the full frame |
| `absence_rules.ensure_host_for` | invent a host from these attachments (geom per class) |
| `absence_rules.infer_absence` | if `anchor` lacks `presence`, invent `absence` box |
| `box_from` | `scale_anchor` (default), `copy_anchor`, or legacy `torso_from_anchor` |
| `shift_ref` | `old_h` (shift by original height) or `new_h` (shift by scaled height) |

Legacy aliases still parse: `person_class` → `host_class`, `ensure_person_for`
(list) → `ensure_host_for` with `copy_anchor` per entry, `iou_thr` ignored in
favour of `contain_thr` (default 0.6).

`--complete-absence` is **opt-in** and requires a pack that defines host /
`infer_absence` rules. Use this for negative labels SAM3 cannot detect
(e.g. `no-vest`). Add new exception packs here without changing core code.

## Shipped packs

| File | Use |
|---|---|
| `ppe.json` | hard-hat / vest phrasing + `no-vest` absence completion |
| `rebar_ends.json` | map rebar names → `circular metal end` (optional; ontology `aliases[]` also work) |

Ontology JSON may also list `aliases[]` on a category; those become extra SAM3
phrases for the same class without a bridge pack.
