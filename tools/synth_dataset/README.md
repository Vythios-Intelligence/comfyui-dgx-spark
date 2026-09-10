# Synthetic multiangle → SAM3 → COCO

Staging tooling for DGX Spark: **Qwen multiangle generation**, **SAM3 labeling**, and **Roboflow-style COCO** export. **Staging only — never merges into train.**

Architecture and storage map (repo vs data roots):  
[../../../synth_annotations/docs/pipeline-generation-labeling.md](../../../synth_annotations/docs/pipeline-generation-labeling.md)

---

## Data roots (not the git checkout)

| What | Default path |
|---|---|
| `COMFY_DATA_ROOT` | `/srv/vythios/shared/comfy` |
| Input / seeds | `/srv/vythios/shared/comfy/input/` |
| Staging runs | `/srv/vythios/shared/comfy/output/synth_runs/<run_id>/` |
| Runtime workflows (SoT) | `/srv/vythios/shared/comfy/user/default/workflows/` |
| Models (SAM3, …) | `/srv/vythios/shared/comfy/models/` |
| `ISAAC_DATA_ROOT` | `/srv/vythios/shared/isaac` |
| Isaac runs / GT | `/srv/vythios/shared/isaac/output/runs/<run_id>/` |

Put engine images and run outputs under `$COMFY_DATA_ROOT` (or Isaac), **not** under this repository — except the **Grok dataset loop**, which stages under [`data/`](../../data/README.md) (`datasets/`, `exports/`, `synth_runs/`). That sandbox is gitignored. `/srv/vythios/shared/datasets` is out of the loop.

**Runtime workflows:** edit / load / test only from shared  
`/srv/vythios/shared/comfy/user/default/workflows/` (not stored in this git repo).  
Check: `./tools/synth_dataset/sync_workflows.sh status`

**Shared COCO contract:** `/srv/vythios/shared/projects/gomez/synth_annotations/`  
Layout SoT = Roboflow-style `_annotations.coco.json`.

```bash
uv run --project /srv/vythios/shared/projects/gomez/synth_annotations \
  synth-annotations validate /path/to/roboflow_coco_dir
```

---

## Repo layout

```text
tools/synth_dataset/
  run_multiangle_coco.py      # CLI: coco | label | masks | validate | render
  sam3_annotate_comfy.py      # ComfyUI-SAM3-DGX-Spark → YOLO / masks
  sync_workflows.sh           # status / list shared runtime workflows
  ontologies/                 # construction_ppe.json, construction_rebar.json
  lib/                        # bridges loader, absence completion, COCO helpers
  bridges/                    # optional domain packs (ppe, rebar_ends, …)
  workflows/README.md         # points at shared runtime (no JSON in git)
  CLI.md                      # detailed CLI reference
```

---

## UI vs CLI

| Task | Where |
|---|---|
| Generate multiangle (1 seed) | UI `multiangle_qwen_edit_2511` or CLI `coco` |
| Label 1 image | UI `sam3_label` + `SaveYOLOLabels` |
| Label after gen (batch) | CLI `label` on `synth_runs/<id>/images/` (loads via `[output]`) |
| Export / validate COCO | `synth_annotations` CLI / Python (`normalize-*`, `validate`, `audit`) — **not** a ComfyUI-SynthCOCO custom node (pack is not in `custom_nodes/`) |
| Batch / multiangle + label / Isaac | CLI `run_multiangle_coco.py` |

**Staging:** seeds → `input/seeds/` (CLI); curated views stay under `output/synth_runs/<id>/`. Label/masks read those with LoadImage `… [output]` — they do **not** re-copy into flat `input/`. UI LoadImage only lists top-level `input/` files; for batch post-gen labeling prefer the CLI. Step-by-step UI: [pipeline doc](../../../synth_annotations/docs/pipeline-generation-labeling.md) § UI.

Primary modes: **`coco`**, **`label`**, **`validate`**, **`render`**. `masks` is secondary (overlay only).

---

## Prerequisites

1. `.env` must **not** blacklist `ComfyUI-SAM3-DGX-Spark` (upstream `ComfyUI-SAM3` may stay blacklisted).
2. Custom nodes present for labeling/views: `ComfyUI-SAM3-DGX-Spark`, `ComfyUI-SynthYOLO`, `ComfyUI-qwenmultiangle`. **There is no `ComfyUI-SynthCOCO` pack in `custom_nodes/`** — COCO contract lives in `synth_annotations`.
3. Restart after env/node changes: `docker compose down && docker compose up -d` (mounts `synth_annotations` RO).
4. SAM3 weights: `$COMFY_DATA_ROOT/models/sam3/sam3.safetensors` (HF `apozz/sam3-safetensors` on first run).

---

## CLI overview

```bash
cd /srv/vythios/shared/projects/gomez/comfyui-dgx-spark
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py <mode> [flags...]
```

HTTP client → ComfyUI (`http://127.0.0.1:8188`, override `COMFY_URL`).  
Outputs under `/srv/vythios/shared/comfy/output/synth_runs/<run_id>/` (except `render` → Isaac).

| Subcommand | Role |
|---|---|
| `coco` | Seed → Qwen multiangle (± optional `--zooms`) → SAM3 → YOLO → staging COCO |
| `measure-zoom` | Score seed vs wide/medium/close staging (COCO); no fill until PASS |
| `label` | Image(s) → SAM3 → YOLO → staging COCO |
| `validate` | COCO / Roboflow validate via `synth_annotations` |
| `render` | Isaac smoke handoff → `$ISAAC_DATA_ROOT` |
| `masks` | SAM3 overlay only (no YOLO/COCO) |

Full flags: [`CLI.md`](CLI.md).

### Staging run layout (`coco` / `label`)

```text
/srv/vythios/shared/comfy/output/synth_runs/<run_id>/
  run_meta.json     # source: qwen_augmented | real; merge_train: false
  images/           # curated views
  gen/              # Comfy SaveImage prefix (multiangle)
  yolo/             # labels/train/, classes.txt, …
  coco/             # _annotations.coco.json + visualizations
```

`run_meta.json` includes `source`: `real` | `qwen_augmented` | `isaac_synthetic`.

---

## Generation + labeling

### Smoke: random CCTV poses + SAM3 → COCO

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image /srv/vythios/shared/comfy/input/YOUR_SEED.png \
  --source-coco tools/synth_dataset/ontologies/construction_ppe.json \
  --bridges ppe --complete-absence \
  --out-root data/synth_runs
```

`--source-coco` is **required**. Optional `--bridges` / `--complete-absence` for packs under `bridges/`.

### Rebar ontology

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image /srv/vythios/shared/comfy/input/rebar_stack_clean.png \
  --source-coco tools/synth_dataset/ontologies/construction_rebar.json
```

### Batch seeds (Lightly-style list)

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image-list data/exports/<name>_seeds_person_S.txt \
  --source-coco tools/synth_dataset/ontologies/construction_ppe.json \
  --bridges ppe --complete-absence \
  --out-root data/synth_runs
```

One path per line; each seed gets its own `run_id`. Seed lists for the Grok loop come from Lightly `pick_seeds.py` with `--coco` / `--out-dir` under `data/`. Operator guide: `/srv/vythios/shared/projects/lightly-studio/README.md` (seed loop). Staging for that loop: `--out-root data/synth_runs` — it does not write `datasets/raw/`.

### SAM3-only label → COCO

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py label \
  --image /srv/vythios/shared/comfy/input/rebar_bundle_test.png \
  --classes "steel bar" \
  --sam3-confidence 0.15
```

- `--classes a,b,c` — each name is the SAM3 text prompt (identity).
- Without `--classes`, use `--source-coco` (identity + optional `--bridges` / `--complete-absence`).

### Masks overlay only

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py masks \
  --image /srv/vythios/shared/comfy/input/rebar_stack_clean.png \
  --prompt "circular metal end" \
  --run-id rebar_stack_ends_masks
```

Writes `overlay_masks_no_boxes.png` (+ `run_meta.json`) under the run dir.

## Ontologies / bridges / absence

- Ontologies: `ontologies/construction_ppe.json`, `ontologies/construction_rebar.json` (pass with `--source-coco`; **no silent default**).
- Optional bridge packs: `bridges/` (see [`bridges/README.md`](bridges/README.md)). Short name: `--bridges ppe`.
- Default labelling = **identity** (class name = SAM3 phrase) + ontology `aliases[]` when present.
- Negative labels SAM3 cannot detect (e.g. `no-vest`): use `--bridges ppe --complete-absence`.
- Add future exception packs as new JSON under `bridges/` without changing core code.

```bash
# PPE with absence completion (no-vest)
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py label \
  --image /srv/vythios/shared/comfy/input/YOUR.png \
  --source-coco tools/synth_dataset/ontologies/construction_ppe.json \
  --bridges ppe --complete-absence

# Rebar via ontology aliases (or --bridges rebar_ends)
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py label \
  --image /srv/vythios/shared/comfy/input/YOUR.png \
  --source-coco tools/synth_dataset/ontologies/construction_rebar.json
```

Empirically for rebar **ends**, SAM3 often needs `"circular metal end"` (in aliases / `rebar_ends` pack).

---

## Isaac render / validate

```bash
export ISAAC_DATA_ROOT=/srv/vythios/shared/isaac
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py render --num-objects 3 --category rebar

# Or:
/srv/vythios/shared/projects/gomez/isaac/scripts/run_smoke.sh

./venv/bin/python tools/synth_dataset/run_multiangle_coco.py validate \
  path/to/instances.json --images-dir path/to/rgb
```

Isaac RGB + masks + instance GT (including inventory `count_gt`) land under `/srv/vythios/shared/isaac/output/runs/`.  
See `/srv/vythios/shared/projects/gomez/isaac/README.md`.

---

## Notes

- Generation: ComfyUI Qwen-Image-Edit 2511 multiangle (`multiangle_qwen_edit_2511.json`).
- Labeling: **ComfyUI-SAM3-DGX-Spark** (`SAM3Grounding`) + `SaveYOLOLabels`.
- Weights: `$COMFY_DATA_ROOT/models/sam3/sam3.safetensors` (not Comfy-Org `sam3.1_multiplex_*`).
- If Qwen yields black images after enabling a SAM3 node, re-check blacklist / restart.
- COCO export/validate/audit SoT: `synth_annotations` (CLI). No `ComfyUI-SynthCOCO` custom node in this checkout.
- **No `promote` in this CLI yet** — staging never merges into train.


## Workspace sandbox (Grok bot)

Canonical write/delete map: [`data/README.md`](../../data/README.md). Skill: `.cursor/skills/improve-dataset/SKILL.md`.

Cursor Windows → SSH to spark-node1. Open **this** checkout. Two venvs: Lightly `lightly-studio/.venv` (cwd owns the DB) and this repo’s `venv`. One chat = one dataset name.

| Step | Where | Command sketch |
|---|---|---|
| Dump | Operator | `data/datasets/<name>/train/_annotations.coco.json` (if missing, stop — do not search `shared/datasets`) |
| Tag / pick | lightly-studio `.venv` | `--coco` and `--out` / `--out-dir` under `data/` |
| Generate | this `venv`, Comfy up | `coco --image-list data/exports/… --out-root data/synth_runs` + in-repo `--source-coco` |
| Gate | this `venv`, no GPU | `compare_audit.py` train vs `data/synth_runs/<run>/coco` |
| Promote | Human | Optional copy to `datasets/raw/` after the JSON looks good |

Never `fetch --force` on `raw/`. Never `git push --force`. Qwen does not change bbox scale; `no-vest` → `--bridges ppe --complete-absence`.

```bash
./venv/bin/python tools/synth_dataset/compare_audit.py \
  data/datasets/<name>/train \
  data/synth_runs/<run_id>/coco \
  --target person:S \
  --out data/exports/<name>_compare.json
```


## Balance (class × bbox size)

Staging-only loop: audit coverage → plan engines → dry-run by default (no GPU) → optional `--execute` staging under `$COMFY_DATA_ROOT/output/synth_runs/<id>/`. **Never promote/merge into train.**

```bash
# Audit only
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py audit \
  /srv/vythios/shared/isaac/output/clients/patio/iter10/train

# Plan + manifest (default dry-run, no GPU)
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py balance \
  /srv/vythios/shared/isaac/output/clients/patio/iter10/train \
  --source-coco tools/synth_dataset/ontologies/construction_rebar.json
```

Routing (see `plan_balance.py`): brick/M + USD → Isaac `cctv_high`; COCO-S fills → Isaac `cctv_far` (not Qwen yaw). Qwen multiangle is appearance-only (stratified-random yaw, CCTV pitch, far-biased zoom in [2, 8], never wide). `--zooms 0,5,8` is a LoRA-token probe for measurement; do **not** use it to fill COCO-S/M/L — copy-paste remains the size fill.
