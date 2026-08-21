# Synthetic multiangle → SAM3 → COCO

Internal smoke tooling for DGX Spark. **Staging only — never merges into train.**

## Layout

```text
tools/synth_dataset/
  run_multiangle_coco.py      # CLI batch: coco | label | masks | count | render | validate
  sam3_annotate_comfy.py      # ComfyUI-SAM3-DGX-Spark → YOLO / masks / count
  sync_workflows.sh           # pull (optional git snapshot) | push (seed shared) | status
  presets/count_presets.json  # optional recipes (rebar_ends, brick_faces, …)
  eval/                       # inventory QA (bench stability/overlays; no hand-count GT)
  AUDIT_SAM3_COUNT.md         # technical audit + change log
  ontologies/construction_ppe.json
  ontologies/construction_rebar.json
  lib/                        # thin re-exports → synth_annotations for COCO
  workflows/                  # optional git snapshot only — not runtime
```

**Shared COCO contract:** `/srv/vythios/shared/projects/gomez/synth_annotations/`
(uv). Layout SoT = Roboflow-style `_annotations.coco.json`. Validate / normalize via:

```bash
uv run --project /srv/vythios/shared/projects/gomez/synth_annotations \
  synth-annotations validate /path/to/roboflow_coco_dir
```

## UI-first vs CLI-batch

| Trabajo diario | Dónde |
| --- | --- |
| Count 1 imagen | ComfyUI workflow `sam3_count_tiled` |
| Label 1 imagen | ComfyUI `sam3_label` + `SaveYOLOLabels` |
| Export + validate COCO | Nodo **Export Roboflow COCO** / **Validate Roboflow COCO** (`ComfyUI-SynthCOCO`) |
| Batch N imágenes / multiangle / eval / Isaac handoff | CLI `run_multiangle_coco.py` |

**Object model:** nodes/CLI are object-agnostic. **Prompt is mandatory** (`--prompt` or
`--preset` that supplies one). One `--prompt` = one object; synonyms: `--prompt 'a | b'`.
UI: one object per line in `text_prompts` (`SAM3TiledCountByObject`). Optional recipes in
`presets/count_presets.json` + `ontologies/*.json` — no silent default object.

**How to add an object:** (1) pass `--prompt "…"` or a new line in the UI widget,
(2) optionally copy a preset entry + ontology + `lib/synonyms.py` bridge if the COCO
name is a bad SAM3 phrase. No code fork.

**Runtime workflows (always):** `/srv/vythios/shared/comfy/user/default/workflows/`  
Edit / load / test only from shared. CLI count/label/coco also read from shared.  
Optional git snapshot: `./tools/synth_dataset/sync_workflows.sh pull`

## Prerequisites

1. `.env` must **not** blacklist `ComfyUI-SAM3-DGX-Spark` (commented out for this experiment).
2. Custom nodes loaded: `ComfyUI-SAM3-DGX-Spark`, `ComfyUI-SynthYOLO` (`SaveYOLOLabels`), `ComfyUI-SynthCOCO`, `ComfyUI-qwenmultiangle`.
3. Restart after env/node changes: `docker compose down && docker compose up -d` (mounts `synth_annotations` RO).
4. First SAM3 run downloads `models/sam3/sam3.safetensors` (HF `apozz/sam3-safetensors`).

## Isaac render / COCO validate (phase: until COCO)

```bash
# After admin adds you to docker group + re-login:
export ISAAC_DATA_ROOT=/srv/vythios/shared/isaac
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py render --num-objects 3 --category rebar

# Or:
/srv/vythios/shared/projects/gomez/isaac/scripts/run_smoke.sh

# Validate any COCO JSON (delegates to synth_annotations):
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py validate path/to/instances.json --images-dir path/to/rgb
# Or Roboflow dir:
uv run --project /srv/vythios/shared/projects/gomez/synth_annotations \
  synth-annotations validate path/to/roboflow_coco_dir
```

Qwen multiangle gate (rejects views whose SAM3 count drifts from seed):

```bash
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py coco \
  --image /srv/vythios/shared/comfy/input/rebar_stack_clean.png \
  --count-gate --max-count-delta 5 \
  --source-coco tools/synth_dataset/ontologies/construction_rebar.json
```

`run_meta.json` now includes `source`: `real` | `qwen_augmented` | `isaac_synthetic`.

See also: `/srv/vythios/shared/projects/gomez/isaac/README.md`.

## CLI overview

Entry: `run_multiangle_coco.py` (HTTP client → ComfyUI `http://127.0.0.1:8188`, override `COMFY_URL`).
Outputs under `/srv/vythios/shared/comfy/output/synth_runs/<run_id>/`.
Runtime workflows: `/srv/vythios/shared/comfy/user/default/workflows/` (not the git snapshot).

| Subcommand | Role |
|---|---|
| `coco` | Multiangle Qwen + optional SAM3 label → COCO |
| `label` | SAM3 → YOLO → COCO staging |
| `masks` | Overlay only (no YOLO/COCO) |
| `count` | Tiled inventory count (default shared `sam3_count_tiled.json`; `--two-stage` / preset `rebar_pile_roi` → `sam3_count_twostage.json`) |
| `render` | Isaac synthetic smoke |
| `validate` | COCO / Roboflow validate via `synth_annotations` |

`count` requires `--prompt` (repeatable) or `--preset`. Useful flags: `--tile-grid`, `--no-auto-grid`, `--max-side`, `--clahe` / `--unsharp`, `--two-stage`, `--count-workflow`.

## Smoke (5 angles + SAM3)

```bash
cd /srv/vythios/shared/projects/gomez/comfyui-dgx-spark
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image /srv/vythios/shared/comfy/input/ppe_0000_jpg.rf.dCaRuILBQc5ayAR7EILL.jpg \
  --angles 0,72,144,216,288
```

## SAM3-only (no multiangle) → COCO + viz

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py label \
  --image /srv/vythios/shared/comfy/input/rebar_bundle_test.png \
  --classes "steel bar" \
  --sam3-confidence 0.2
```

- `--classes a,b,c` — open-vocab prompts (each name is used as SAM3 text).
- Without `--classes`, uses `--source-coco` PPE ontology + synonym bridges.

## SAM3 masks overlay only (no YOLO/COCO)

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py masks \
  --image /srv/vythios/shared/comfy/input/rebar_stack_clean.png \
  --prompt "circular metal end" \
  --sam3-confidence 0.22 \
  --run-id rebar_stack_ends_masks
```

Writes only `overlay_masks_no_boxes.png` (+ `run_meta.json`) under the run dir.
Per-instance mask PNGs are temporary and deleted after the overlay is built.

## Open-vocab count (UI or CLI)

**Operación diaria / inventario = UI** con el workflow shared `sam3_count_tiled.json`  
(nodo `SAM3TiledCountByObject`: 1 objeto por línea; sinónimos con `|`; Scale 1280 → overlay + `count.json` con `objects[]`).

**CLI** (`run_multiangle_coco.py count`) = batch / presets / `run_meta` / eval. **Requiere**
`--prompt` (repetible) o `--preset`. Ejemplo:

```bash
./venv/bin/python tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/example.png \
  --prompt "circular metal end" --prompt brick \
  --run-id multi_obj_demo
```

N objetos = N pases tiled (puede tardar). Un overlay con leyenda `a: N | b: M`.

| Workflow | Rol |
|---|---|
| `sam3_count_tiled.json` | **Canónico** — producción e inventario (ByObject) |
| `sam3_count_twostage.json` | Path B experimental (`rebar_pile_roi`; single-objeto) |
| `sam3_count.json` | **Debug only** 1×1 — no usar en inventario |

### Recetas UI (sin CLI)

| Escena | Widgets en `sam3_count_tiled` |
|---|---|
| **rebar_ends** | ejemplo: prompt `circular metal end`, thr 0.15, auto_grid ON, Scale 1280 |
| **rebar_ends_soft** | + Unsharp amount **0.35** |
| **brick_faces** | prompt `brick`, max_aspect **3**, CLAHE **2.0**, auto_grid ON |
| **rebar_pile** | auto_grid **OFF**, grid **4×4**, overlap **0.3**, Scale **2048**, centroid_dedup **8** |
| **rebar_pile_roi** | abrir **`sam3_count_twostage`** (no este grafo) |
| **multi-objeto** | varias líneas en `text_prompts` (1 objeto/línea) |

### Presets (`presets/count_presets.json`)

| Escena | prompt | thr | max_aspect | grid / max_side | preprocess default |
|---|---|---|---|---|---|
| **rebar_ends** | `circular metal end` | 0.15 | **5.0** | auto / 1280 | off |
| **rebar_ends_soft** | same | 0.15 | 5.0 | auto / 1280 | unsharp 0.35 |
| **rebar_pile** | `circular metal end` | 0.15 | 5.0 | **4x4 / 2048** + centroid_dedup 8 | off |
| **rebar_pile_roi** | same (+ stage-1 ROI) | 0.15 | 5.0 | **two-stage** → 4x4 / 2048 | off |
| **brick_faces** | `brick` | 0.15 | 3.0 | auto / 1280 | CLAHE 2.0 (override `--clahe 0`) |

Evitar prompts largos tipo `concrete paving brick` (fragmentan textura → sobrecuento).

**Prompt para varilla: usar siempre `circular metal end`.** Empíricamente `rebar end` devuelve **0 detecciones** en SAM3 (ver `eval/tune_rebar.py`).

### Pilas densas de varilla (`rebar_pile`)

En pilas densas/desenfocadas el `auto_grid` colapsa (probe `median_px=0`) y subcuenta. Forzar resolución + grid fino sube mucho el recall de la pila nítida:

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/rebar_pile_new.png \
  --preset rebar_pile \
  --run-id rebar_pile_demo
```

Barrido A/B (max_side × grid × prompt × preprocess) sobre el workflow shared:

```bash
./venv/bin/python -u tools/synth_dataset/eval/tune_rebar.py \
  --images rebar_pile_new.png rebar_stack_clean.png \
  --max-sides 2048 --grids auto 4x4 5x5
```

Resultados (`rebar_pile_new`, harness `eval/tune_rebar.py`): auto=225 → **4x4=456** → 5x5=490 (disperso, +208s y peor en escenas simples: stack 4x4=85 vs 5x5=58). Ganador **4x4 @ 2048**. Runs posteriores (`ab_native` / Path B smoke) reportan auto≈192 y `rebar_pile`≈464 — misma escena, harness distinto; no mezclar tablas.

**Techo de recall:** aun con 4x4, los haces laterales muy desenfocados / en ángulo siguen sin contarse. Path B (`rebar_pile_roi`) ya está implementado (experimental); el siguiente experimento es path C (detector dedicado).

### Path B — two-stage crop-a-ROI (`rebar_pile_roi`)

Workflow shared: `sam3_count_twostage.json` (nodo `SAM3TwoStageCount`). Stage-1 localiza extremos en canvas probe 1280 (fallback 2×2), elige ROI con cobertura ~0.30–0.75 (grow si queda demasiado apretado), crop + upscale 2048 → `SAM3TiledCount` 4×4.

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/rebar_pile_new.png \
  --preset rebar_pile_roi \
  --run-id path_b_demo
```

Smoke Path B (2026-08-11) vs baselines del mismo día (`ab_native` / CLI count; no `tune_rebar`):

| imagen | `rebar_ends` auto | `rebar_pile` 4×4 | **B `rebar_pile_roi`** |
|---|---:|---:|---:|
| `rebar_pile_new` | ~192 | **464** | 329–370 (cov≈0.44, ~165s) |
| `rebar_two_bundles` | **117** | 191 (+shaft FPs) | **121** (cov=0.45 grow, ~29s) |

**No es default de producción** hasta que la pila densa iguale o supere `rebar_pile` con overlays limpios. Mejor run B en pila: `path_b_pile_new_v8` (370).

### CLI (batch / eval / presets)

```bash
# Named preset + archive under synth_runs/<run_id>/
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/YOUR.png \
  --preset rebar_ends \
  --run-id my_auto

# Brick
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/pavers_bricks.png \
  --preset brick_faces \
  --run-id my_bricks

# Bench (stability + latency + overlays — no hand-counting)
./tools/synth_dataset/eval/run_count_bench.py --dry-run
```

Validación orientada a inventario: ver [`eval/README.md`](eval/README.md).

Tiling: ROI/density auto-grid + overlap + NMS hybrid; **max grid 5×5**.

See [`AUDIT_SAM3_COUNT.md`](AUDIT_SAM3_COUNT.md) for the full audit.

**Depth-guided tiling** queda **diferido**: solo si, tras ROI tiling + presets, el rebar lejano sigue fallando de forma sistemática.

Outputs under `/srv/vythios/shared/comfy/output/synth_runs/<run_id>/`:

- `images/` — input copies (or multiangle gens in `coco` mode)
- `yolo/` — labels + `classes.txt`
- `coco/_annotations.coco.json` + `visualizations/boxes/*_boxes.jpg`
- `masks` mode: `overlay_masks_no_boxes.png` only

## Notes

- Generation: ComfyUI Qwen-Image-Edit 2511 Multiangle API.
- Labeling: **ComfyUI-SAM3-DGX-Spark** (`SAM3Grounding`) + `SaveYOLOLabels` (pixel xyxy JSON → YOLO).
- Weights (Comfy path): `models/sam3/sam3.safetensors` (not Comfy-Org `sam3.1_multiplex_*`).
- Meta `sam3.pt` (OpenFabrik / Python loader) is kept locally for future use — see [`weights/README.md`](weights/README.md) (`facebook_sam3.pt`, gitignored; also under `/srv/vythios/shared/comfy/models/sam3/`).
- If Qwen yields black images after enabling the SAM3 custom node, re-blacklist and restart.
- COCO export/validate SoT: `synth_annotations` (shared); UI via `ComfyUI-SynthCOCO`.
