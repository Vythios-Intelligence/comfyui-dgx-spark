# Synthetic multiangle → SAM3 → COCO

Internal smoke tooling for DGX Spark. **Staging only — never merges into train.**

## Layout

```text
tools/synth_dataset/
  run_multiangle_coco.py      # CLI: coco | label | masks | count | record(stub)
  sam3_annotate_comfy.py      # ComfyUI-SAM3-DGX-Spark → YOLO / masks / count
  sync_workflows.sh           # Comfy ↔ repo (3 JSON whitelist only)
  ontologies/construction_ppe.json
  lib/
  workflows/                  # mirror of Comfy user/default/workflows (whitelist)
```

**Canonical workflows:** `/srv/vythios/shared/comfy/user/default/workflows/`  
Sync: `./tools/synth_dataset/sync_workflows.sh pull|push|status`

## Prerequisites

1. `.env` must **not** blacklist `ComfyUI-SAM3-DGX-Spark` (commented out for this experiment).
2. Custom nodes loaded: `ComfyUI-SAM3-DGX-Spark`, `ComfyUI-SynthYOLO` (`SaveYOLOLabels`), `ComfyUI-qwenmultiangle`.
3. Restart after env/node changes: `docker compose down && docker compose up -d`.
4. First SAM3 run downloads `models/sam3/sam3.safetensors` (HF `apozz/sam3-safetensors`).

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

**Canonical UI workflow:** `sam3_count_tiled`  
(preproceso CLAHE + unsharp → upscale 1280 → `SAM3TiledCount` con `auto_grid` → un PNG).

`sam3_count` queda como **atajo 1×1** (sin tiling) para escenas simples.

### Presets (prompt corto > frase larga)

| Escena | prompt | thr | max_aspect | grid |
|---|---|---|---|---|
| **rebar_ends** (puntas; perspectiva/ángulo) | `circular metal end` | 0.12–0.15 | **5.0** (elipses) | auto / 2–5 |
| **rebar** limpio / puntas grandes | `circular metal end` | 0.18 | 3.0 | 1×1 |
| **brick_faces** (solo caras visibles) | `brick` | 0.15 | 3.0 | auto (~2×2) |

Evitar prompts largos tipo `concrete paving brick` (fragmentan textura → sobrecuento).

Preproceso (bypass: `clip_limit=0` / `amount=0`):
- **CLAHE** — caras quemadas por sol (ladrillos).
- **Unsharp** suave — bordes blandos (rebar con DoF).

### CLI

```bash
# Canonical: auto-grid (+ shape filter + hybrid NMS)
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/YOUR.png \
  --prompt "circular metal end" \
  --auto-grid \
  --sam3-confidence 0.15 \
  --max-aspect 5.0 \
  --run-id my_auto

# Atajo 1x1
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/YOUR.png \
  --prompt "brick" \
  --tile-grid 1x1 \
  --sam3-confidence 0.15 \
  --run-id my_1x1
```

Tiling: overlap + NMS hybrid; **max grid 5×5**. Escalera: `1 → 2 → 3 → 5`.

(Uses the ComfyUI venv for Pillow/numpy on the host CLI; no OpenFabrik venv.)

**Depth-guided tiling** (DepthAnything → tiles por banda near/far) queda **diferido**: solo si, tras CLAHE/unsharp + `max_aspect` relajado, el rebar lejano sigue fallando de forma sistemática.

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
- Mode `record` is stubbed for later.
