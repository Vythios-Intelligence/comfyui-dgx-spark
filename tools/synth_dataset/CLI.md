# CLI — structure and usage

Command-line client for **staging** generation and labeling on DGX Spark (Qwen multiangle, SAM3 → YOLO → COCO), plus Isaac handoff for synthetic inventory GT.

**Architecture / storage map:** [pipeline-generation-labeling.md](../../../synth_annotations/docs/pipeline-generation-labeling.md)  
**Operator guide:** [`README.md`](README.md)

**Entry point:** [`run_multiangle_coco.py`](run_multiangle_coco.py)  
**Low-level runners:** [`sam3_annotate_comfy.py`](sam3_annotate_comfy.py)

### Modes

| Priority | Modes | Purpose |
|---|---|---|
| **Primary** | `coco`, `label`, `validate`, `render` | Generate / label / validate staging COCO; Isaac smoke → `$ISAAC_DATA_ROOT` |
| **Secondary** | `masks` | SAM3 overlay only (no YOLO/COCO) |

Inventory **training GT** (RGB + masks + `count_gt`) is produced by the sibling **Isaac** project, not by Comfy SAM3.

The CLI is an HTTP client to ComfyUI (`http://127.0.0.1:8188`, override `COMFY_URL`). Comfy staging archives land under:

```text
/srv/vythios/shared/comfy/output/synth_runs/<run_id>/
```

Do not put seeds or run outputs in the git checkout — use `$COMFY_DATA_ROOT` (default `/srv/vythios/shared/comfy`).

---

## 1. Structure

```mermaid
flowchart TB
  subgraph entry [run_multiangle_coco.py]
    main[main + argparse subparsers]
    coco[coco]
    label[label]
    masks[masks]
    render[render]
    validate[validate]
  end
  subgraph infra [Shared infra]
    shared_wf["/srv/vythios/shared/comfy/user/default/workflows/"]
    synth_ann["synth_annotations (roboflow_coco)"]
  end
  subgraph runners [sam3_annotate_comfy.py]
    annotate[annotate_images_comfy]
    masks_ov[run_masks_overlay]
  end
  main --> coco & label & masks & render & validate
  label --> annotate
  masks --> masks_ov
  coco --> annotate
  coco & label --> synth_ann
  validate --> synth_ann
  coco & label --> shared_wf
```

### Invocation

```bash
cd /srv/vythios/shared/projects/gomez/comfyui-dgx-spark
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py <mode> [flags...]
```

### Fixed paths (defaults)

| Constant | Path |
|---|---|
| Runtime workflows | `/srv/vythios/shared/comfy/user/default/workflows/` (not in git) |
| Comfy input | `/srv/vythios/shared/comfy/input` |
| Output runs (`synth_runs`) | `/srv/vythios/shared/comfy/output/synth_runs` |
| Isaac data (`ISAAC_DATA_ROOT`) | `/srv/vythios/shared/isaac` |
| COCO ontology | **Required** `--source-coco` (no silent default); recipes in `ontologies/` |
| Bridge packs | `tools/synth_dataset/bridges/` via `--bridges` (optional) |

---

## 2. Modes

| Mode | Purpose | Workflow / runner |
|---|---|---|
| `coco` | Seed → N multiangle views → SAM3 → YOLO → staging COCO | `multiangle_qwen_edit_2511.json` + `sam3_label.json` |
| `label` | Image(s) → SAM3 → YOLO → COCO (+ viz) | `sam3_label.json` |
| `validate` | COCO integrity (via `synth_annotations`) | shared core |
| `render` | Handoff to Isaac `run_smoke.sh` → `$ISAAC_DATA_ROOT` | shell |
| `masks` | SAM3 mask overlay (no YOLO/COCO) | inline API |

**UI-first (no CLI):** label 1 img → `sam3_label`; export/validate/audit → `synth_annotations` CLI (no `ComfyUI-SynthCOCO` pack in `custom_nodes/`).

---

### `coco` — multiangle + SAM3 + staging COCO

1. Copy seed → Comfy input.
2. For each `--angles` value: run Qwen multiangle; save views under `run_dir/images/`.
3. SAM3 label each view → YOLO.
4. Export staging COCO + visualizations (**no** train merge).

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image /srv/vythios/shared/comfy/input/YOUR_SEED.png \
  --source-coco tools/synth_dataset/ontologies/construction_ppe.json \
  --bridges ppe --complete-absence \
  --angles 0,72,144,216,288
```

Batch seeds: `--image-list` (one path per line; one `run_id` per seed).

### `label` — SAM3 only → YOLO → staging COCO

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py label \
  --image /srv/vythios/shared/comfy/input/rebar_bundle_test.png \
  --classes "steel bar" \
  --sam3-confidence 0.2
```

Or ontology + optional bridge: `--source-coco …/construction_ppe.json --bridges ppe --complete-absence`.

### `masks`

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py masks \
  --image /srv/vythios/shared/comfy/input/rebar_stack_clean.png \
  --prompt "circular metal end"
```

### `validate`

```bash
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py validate \
  path/to/instances.json --images-dir path/to/rgb
```

### `render` — Isaac handoff

Writes under `$ISAAC_DATA_ROOT` (RGB + masks + inventory `count_gt`), not under Comfy:

```bash
export ISAAC_DATA_ROOT=/srv/vythios/shared/isaac
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py render \
  --num-objects 3 --category rebar
```

See `/srv/vythios/shared/projects/gomez/isaac/README.md`.

---

## 3. Workflows (shared runtime)

| File | Role |
|---|---|
| `multiangle_qwen_edit_2511.json` | Qwen multiangle generation |
| `sam3_label.json` | SAM3 → YOLO labeling |
| `equirect_pano_v1.json` | Equirect 360 for Isaac env generation |

Sync / check shared only: `./tools/synth_dataset/sync_workflows.sh status` (workflows are not in git).

---

## 4. Notes

- Label / masks / coco read curated views from `synth_runs/<id>/images/` via `[output]`. Only external seeds stage under `input/seeds/`.
- Ontologies under `ontologies/`; bridge packs under `bridges/`.
- Staging never merges into train.


## audit

Count class × COCO-S/M/L (and relative size) coverage. Python is the judge; `merge_train` is always false.

```bash
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py audit <dataset_or_annotations_path>
# same via: uv run --project /srv/vythios/shared/projects/gomez/synth_annotations synth-annotations audit <path>
```

## balance

`audit` → `plan_balance` → write manifest under `synth_runs/<id>/`. **Default `--dry-run` (no GPU).** Never promote.

```bash
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py balance <dataset_path> \
  --source-coco tools/synth_dataset/ontologies/construction_rebar.json
# optional: --execute --max-iteraciones 3
```
