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
    "iou_thr": 0.05,
    "person_class": "person",
    "ensure_person_for": ["helmet", "vest", "no-vest"],
    "infer_absence": [
      {
        "anchor": "person",
        "presence": "vest",
        "absence": "no-vest",
        "box_from": "torso_from_anchor"
      }
    ]
  }
}
```

| Field | Meaning |
|---|---|
| `bridges` | ontology name → SAM3 text prompt |
| `skip_sam3` | classes never sent to SAM3 (filled only by absence rules) |
| `absence_rules.ensure_person_for` | invent a person box overlapping these detections |
| `absence_rules.infer_absence` | if `anchor` lacks `presence`, invent `absence` box |
| `box_from` | `torso_from_anchor` (default) or `copy_anchor` |

`--complete-absence` is **opt-in** and requires a pack that defines `absence_rules`.
Use this for negative labels SAM3 cannot detect (e.g. `no-vest`). Add new
exception packs here without changing core code.

## Shipped packs

| File | Use |
|---|---|
| `ppe.json` | hard-hat / vest phrasing + `no-vest` absence completion |
| `rebar_ends.json` | map rebar names → `circular metal end` (optional; ontology `aliases[]` also work) |

Ontology JSON may also list `aliases[]` on a category; those become extra SAM3
phrases for the same class without a bridge pack.
