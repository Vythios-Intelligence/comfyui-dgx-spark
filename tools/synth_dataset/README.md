# Synthetic multiangle → SAM3 → COCO

Internal smoke tooling for DGX Spark. **Staging only — never merges into train.**

## Layout

```text
tools/synth_dataset/
  run_multiangle_coco.py      # CLI: coco | label | masks | count | record(stub)
  sam3_annotate_comfy.py      # ComfyUI-SAM3-DGX-Spark → YOLO / masks / count
  sync_workflows.sh           # pull (optional git snapshot) | push (seed shared) | status
  presets/count_presets.json  # rebar_ends / brick_faces / …
  eval/                       # inventory QA (bench stability/overlays; no hand-count GT)
  AUDIT_SAM3_COUNT.md         # technical audit + change log
  ontologies/construction_ppe.json
  lib/
  workflows/                  # optional git snapshot only — not runtime
```

**Runtime workflows (always):** `/srv/vythios/shared/comfy/user/default/workflows/`  
Edit / load / test only from shared. CLI count/label/coco also read from shared.  
Optional git snapshot: `./tools/synth_dataset/sync_workflows.sh pull`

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

**Canonical UI workflow (shared):** `sam3_count_tiled.json`  
(preprocess **OFF** by default → upscale 1280 → ROI `SAM3TiledCount` → PNG + `count.json`).

CLI `count` con tiling ejecuta ese mismo workflow shared (no reimplementa tiles en el host).

`sam3_count` queda como **atajo 1×1** (sin tiling) para escenas simples.

### Presets (`presets/count_presets.json`)

| Escena | prompt | thr | max_aspect | grid / max_side | preprocess default |
|---|---|---|---|---|---|
| **rebar_ends** | `circular metal end` | 0.15 | **5.0** | auto / 1280 | off |
| **rebar_ends_soft** | same | 0.15 | 5.0 | auto / 1280 | unsharp 0.35 |
| **rebar_pile** | `circular metal end` | 0.15 | 5.0 | **4x4 / 2048** + centroid_dedup 8 | off |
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

Resultados (`rebar_pile_new`): auto=225 → **4x4=456** → 5x5=490 (disperso, +208s y peor en escenas simples: stack 4x4=85 vs 5x5=58). Ganador **4x4 @ 2048**.

**Techo de recall:** aun con 4x4, los haces laterales muy desenfocados / en ángulo siguen sin contarse. Superarlo requiere 2-etapas (recorte a ROI del haz) o un detector dedicado entrenado con sintéticos — fuera de esta iteración.

### CLI

```bash
# Canonical: named preset + ROI auto-grid
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/YOUR.png \
  --preset rebar_ends \
  --run-id my_auto

# Brick
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py count \
  --image /srv/vythios/shared/comfy/input/pavers_bricks.png \
  --preset brick_faces \
  --clahe 2.0 \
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
- Mode `record` is stubbed for later.
