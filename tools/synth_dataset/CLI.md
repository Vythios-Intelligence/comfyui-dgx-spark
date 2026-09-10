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
| **Secondary** | `masks`, `audit`, `compare-audit`, `balance` | Overlay, coverage audit, dry-union gate, dry-run planner |

Inventory **training GT** (RGB + masks + `count_gt`) is produced by the sibling **Isaac** project, not by Comfy SAM3.

The CLI is an HTTP client to ComfyUI (`http://127.0.0.1:8188`, override `COMFY_URL`). Engine default staging is:

```text
/srv/vythios/shared/comfy/output/synth_runs/<run_id>/
```

The **Grok dataset loop** must pass `--out-root data/synth_runs` so runs land in this checkout’s sandbox, not the engine default. See [`data/README.md`](../../data/README.md).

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
2. For each camera cell (default: stratified-random yaw × sampled pitch/zoom): run Qwen multiangle; save views under `run_dir/images/`.
3. SAM3 label each view → YOLO.
4. Export staging COCO + visualizations (**no** train merge).

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image /srv/vythios/shared/comfy/input/YOUR_SEED.png \
  --source-coco tools/synth_dataset/ontologies/construction_ppe.json \
  --bridges ppe --complete-absence \
  --out-root data/synth_runs
```

Default camera is a CCTV pose sampler (`--seed` RNG): `--n-views` yaws jittered over 360° (not `0,72,144…`), pitch Uniform[-22, 8], zoom in [2, 8] far-biased (never wide). Judge retries lerp zoom→5 and pitch→0. Photometric jitter is applied **after** SAM3/judge on kept views (`--no-photometric` to disable). `--looks random` is opt-in illumination text only; retries drop the look. `--zooms 0,5,8` and `--angles 0,72,…` are closed lattices for `measure-zoom` only. Do **not** use Qwen zoom to fill COCO-S/M/L; copy-paste remains the size fill.

**Looks acceptance (GPU, not CI):** with Comfy up, run 1–2 seeds twice under `data/synth_runs` — once without `--looks`, once with `--looks sodium` (or `random`) and judge on. Compare `run_meta.json` / judge tallies (`n_invented`, `count_explode` or equivalent reject reasons). Keep looks only if invent/explode do not rise vs the no-looks baseline. Never write under `/srv/vythios/shared/datasets` or promote to `raw/`.

**Smoke GPU (coco → validate, not CI):** Comfy must be up. One seed under `data/synth_runs`; done when `validate` exits 0. Wrapper: `tools/synth_dataset/scripts/smoke_coco_validate.sh`.

```bash
# Comfy up. 1 seed, out under data/synth_runs (sandbox).
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image <seed.png> \
  --source-coco tools/synth_dataset/ontologies/<ontology>.json \
  --out-root data/synth_runs --run-id smoke_p2
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py validate \
  data/synth_runs/smoke_p2/coco/_annotations.coco.json
```

Do not touch `datasets/raw/` or `/srv/vythios/shared/datasets`.

Batch seeds: `--image-list` (one path per line; one `run_id` per seed). For the Grok loop, build the list with Lightly `pick_seeds.py --coco data/datasets/<name>/train --out-dir data/exports`. `--source-coco` is the SAM3 ontology of generated views, not the train JSON. **Always** pass `--out-root data/synth_runs`.

### `measure-zoom` — score seed vs wide/medium/close staging

Scores train seed boxes against staging views named `angle_*_zoom_{0|5|8}_*` (COCO may prefix `synth_`; luma resolves either name). PASS = strict majority of seeds with class alive, medium in the same COCO bin as the seed, non-flat `área(wide) < medium < close`, host-class counts within `[seed/r, seed*r]` (`--max-count-ratio`), other positive classes ≤ ceiling, no extra positive classes, and no COCO-S fragment majority on views that add boxes. Absence classes come from the bridge pack (`skip_sam3` ∪ `infer_absence`), not a hardcoded list. Runs whose ontology overlaps a bridge pack FAIL if `run_meta.bridges` is empty (or `--complete-absence` was skipped when the pack needs it). Near-black luma or missing class drops that view. Does not promote; does not change size routing.

```bash
./venv/bin/python tools/synth_dataset/measure_zoom.py \
  --name construction_safety_candidate_v2 \
  --clase person \
  --staging data/synth_runs/<run_id>/coco \
  --out data/exports/construction_safety_candidate_v2_zoom_measure.json
```

### `label` — SAM3 only → YOLO → staging COCO

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py label \
  --image /srv/vythios/shared/comfy/input/rebar_bundle_test.png \
  --classes "steel bar" \
  --sam3-confidence 0.15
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

Count class × COCO-S/M/L **boxes and unique images**. Presence among **variable** classes after coverage peel (scene defaults skipped). Python is the judge; `merge_train` is always false. A TSV goes to stderr (`n_boxes` vs `n_images`, `scene_default`, `hosted_by`); JSON to stdout.

```bash
./venv/bin/python tools/synth_dataset/audit.py --name <name> \
  --out data/exports/<name>_distribution.json
./venv/bin/python tools/synth_dataset/balance_review.py --name <name> \
  --out data/exports/<name>_balance.json
# same: run_multiangle_coco.py audit data/datasets/<name>/train
# same: synth-annotations balance-review …
```

## compare-audit

Dry-union sandbox **train** with `data/synth_runs/<run>/coco`. Categories match by name; `construction-safety` is ignored. Never writes train or `raw/`.

```bash
./venv/bin/python tools/synth_dataset/compare_audit.py \
  data/datasets/<name>/train \
  data/synth_runs/<run_id>/coco \
  --out data/exports/<name>_compare.json
# same: run_multiangle_coco.py compare-audit …
# optional: --target clase:S|M|L|all (repeatable). Default: class_images gaps.
```

Exit 0 if the target cell improves (boxes for S/M/L, `n_images` for `:all`), `:all` stays ≤ presence floor + `--target-overshoot` (default 32; S/M/L have no box-count cap), no new FAIL cells appear, and off-target **variable** classes do not gain more than `--collateral-max` boxes (default 8). Scene-default dest labels and `implies_on_fill` (host + siblings) are not collateral. `--target-overshoot -1` disables the class cap. Majority-class share may rise. Boxes are not equalized.

## copy-paste

Fill variable-class image gaps by pasting **this host instance** (not the whole photo) onto other train photos. Within a class, sources are S then M then L (small boxes first). Cluster = boxes contained in that host; mutex siblings dropped. Dest strictly larger if it exists, otherwise downscale ≤ 1 to fit (never upscale). The paste rectangle is the new box (no SAM3, no Qwen). Staging under `data/synth_runs`. Never writes `raw/`.

```bash
./venv/bin/python tools/synth_dataset/copy_paste.py --name <name> \
  --label-mode scene \
  --out-root data/synth_runs \
  --visualize
```

Omit `--target` to fill every `class_images` audit gap (sources S then M then L). Optional `--target clase:bin` restricts cells (`clase:all` = any bbox size, small first). `--grow-target N` pastes until each target class has N images and ignores `--max-per-gap` (use with `compare_audit --target-overshoot -1`). Photometric jitter is on by default (`--no-photometric` to disable). `--label-mode scene` copies background labels + paste (use this if a human may promote). `pasted-only` emits only the new boxes. Then `compare_audit` the run’s `coco/`.

## balance

`audit` → `plan_balance` → write manifest under `synth_runs/<id>/`. **Default `--dry-run` (no GPU).** Never promote.

```bash
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py balance <dataset_path> \
  --source-coco tools/synth_dataset/ontologies/construction_rebar.json
# optional: --execute --max-iteraciones 3
```
