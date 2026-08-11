# Auditoría técnica — conteo SAM3 (DGX Spark)

Fecha: 2026-08-11  
Rama local: `gomez` (sin push remoto)

## Estado del workflow (producción)

```text
LoadImage
  → ImageCLAHE (default bypass clip_limit=0)
  → ImageUnsharp (default bypass amount=0)
  → ImageScaleToMaxDimension (lanczos ≤1280)
  → LoadSAM3Model (sam3.safetensors, precision=auto)
  → SAM3TiledCount (ROI auto_grid, hybrid NMS, shape filter)
  → SaveImage (overlay) + SaveCountJSON
```

**Runtime source of truth:** `/srv/vythios/shared/comfy/user/default/workflows/sam3_count_tiled.json`  
(Editar / probar solo ahí. CLI `count` tiled también lo lee desde shared.)  
Repo `tools/synth_dataset/workflows/` = snapshot opcional (`sync_workflows.sh pull`). ComfyUI no lista symlinks.

## Diagrama lógico

```mermaid
flowchart LR
  img[InputImage] --> prep[CLAHE_Unsharp_optional]
  prep --> scale[MaxSide1280]
  scale --> load[LoadSAM3Model]
  load --> probe[Probe1x1]
  probe --> roi[ROI_density_tiles]
  roi --> sam[PerTile_SAM3Grounding]
  sam --> shape[ShapeFilter]
  shape --> nms[HybridNMS]
  nms --> count[CountEqualsKeptDets]
  count --> out[PNG_plus_JSON]
```

## Problemas encontrados

### Críticos (antes del cambio)

1. Conteo muy sensible al grid (p.ej. `rebar_stack_clean` 29 en 1×1 vs 84 en 5×5).
2. UI vs CLI con preprocess/defaults distintos.
3. `sam3_count.json` con prompt `"object"` / thr 0.2 / max_aspect 3.
4. Doble NMS (interno SAM3 + hybrid tiled).
5. Workflows duplicados repo ↔ shared.

### Secundarios

- Count INT no persistido (solo overlay).
- Depth diferido y no cableado (correcto no usarlo sin evidencia).
- Dos stacks SAM (DGX-Spark vs native SAM3.1) sin A/B formal.
- Sin GT formal en repo.

## Preprocessing

| Nodo | Veredicto |
|------|-----------|
| CLAHE | Condicional (bricks / sol); **OFF por defecto** |
| Unsharp | Condicional (DoF); **OFF por defecto** |
| Scale ≤1280 | Conservar |
| Depth / edge / lineart / denoise / bg-remove | **Fuera** de la ruta principal |

## Depth

No entra en SAM3 en el grafo de conteo. Se mantiene **diferido**. No aporta conditioning hoy.

## SAM3

- Pack: `ComfyUI-SAM3-DGX-Spark` + `sam3.safetensors`
- Resolución interna: 1008×1008
- Prompts cortos por preset (`circular metal end`, `brick`)
- Experimental: `sam3_count_native_experimental.json` (`SAM3_Detect` + `sam3.1_multiplex_fp16`)

## Máscaras / conteo

- Sin erode/dilate (bien).
- Shape filter + hybrid NMS (+ centroid dedup opcional).
- Conteo = `#detecciones` tras filtros.
- Objetivo: 1 objeto físico = 1 instancia = 1 máscara = 1 conteo.

## Contenedor / “cluster”

- Docker Compose single-host, CUDA 13 / PyTorch 2.10.0+cu130 / aarch64 sm_121.
- Datos en `/srv/vythios/shared/comfy/` (no git).
- Sin Kubernetes / multi-worker.

## Cambios realizados (esta rama)

1. Commit baseline local en `gomez` (sin push).
2. Workflows runtime = shared (archivos reales). Git snapshot opcional via `pull`. ComfyUI no lista symlinks.
3. ROI/density tiling (idea SAM3Count) en `mask_filters.choose_roi_tiling` + nodo `SAM3TiledCount`.
4. CLI tiled unificado: carga shared `sam3_count_tiled.json` (mismo grafo que la UI).
5. Presets `presets/count_presets.json`; CLI `--preset`; preprocess OFF por defecto en UI.
6. Probe endurecido (retry thr bajo + grid 2×2 si median=0 con dets).
7. `SaveCountJSON` (requiere reload de SynthYOLO) + archive / bench / experimental nativo.
8. Docs: shared = SoT; no es necesario commitear JSONs de workflows.
9. `centroid_dedup_px` cableado end-to-end (preset → CLI `--centroid-dedup` → nodo).
10. Preset `rebar_pile` + harness `eval/tune_rebar.py` (barrido max_side × grid × prompt × preprocess sobre workflow shared).

## Conteo de varilla — tuning A/B (2026-08-11)

`eval/tune_rebar.py` sobre workflow shared, `--centroid-dedup 8`, thr 0.15:

| escena | auto | 4x4@2048 | 5x5@2048 |
|---|---|---|---|
| `rebar_pile_new` | 225 | **456** | 490 (disperso, 208s) |
| `rebar_stack_clean` | 28 | **85** | 58 |

Conclusiones:
- **Resolución + grid fino** es la mayor palanca de recall en pilas densas: `auto` colapsa a probe débil (`median_px=0`), 4x4@2048 casi duplica cobertura.
- **4x4 gana** a 5x5: 5x5 sube el número en la pila grande pero disperso y ~+35s, y **empeora** escenas simples (fragmenta). Fijado en preset `rebar_pile`.
- **Prompt**: `circular metal end` es el único que responde; `rebar end` → **0 detecciones** (dato empírico, no usar).
- **Techo de recall**: los haces laterales muy desenfocados / en ángulo siguen sin contarse aun con 4x4. Preprocesado (CLAHE/unsharp) no lo resuelve (no recupera DoF).

### Siguientes pasos (fuera de esta iteración, por ROI)
- **B — 2-etapas crop-a-ROI**: máscara gruesa del haz (SAM3 "rebar bundle" o RMBG/BiRefNet, ya disponibles) → recorte + upscale → conteo tiled solo en el ROI. Concentra resolución donde están los extremos.
- **C — detector dedicado**: generar sintéticos con GT exacto (Blender procedural de cilindros → máscaras/conteo gratis) + labels que SAM3 arranca, y entrenar YOLO/RT-DETR de "extremo de varilla". **No** finetunear SAM3 (pack solo inferencia). Reusa la fábrica de datos YOLO existente.

## Cambios que NO se hicieron

- No push remoto.
- No cambio Docker/CUDA/PyTorch.
- No instalar Impact Pack / TBG-SAM3.
- No meter depth en producción.
- No migrar el canónico a SAM3.1 nativo (solo experimental).

## Criterio de éxito (inventario)

El sistema debe **sustituir el conteo manual**, no pedirlo. Validación = overlay creíble + conteo estable + latencia usable. No hay paso de “contar a mano para rellenar GT”.

## Pruebas

- Unit: `choose_roi_tiling` / `centroid_dedup_keep` (venv) OK.
- Smoke CLI (2026-08-11): `rebar_smoke_plan.png` + `--preset rebar_ends` → ROI 2×2 (`roi=35,380,1216,836`), **count=36** en 12s → `output/synth_runs/post_roi_rebar_smoke_plan/`. Vs run previo full-canvas 2×2 (`smoke_rebar_asp5`, n=48): divergencia → decidir por **inspección del overlay**, no contando el stack a mano.
- UI: reiniciar Comfy para `SaveCountJSON` + ROI en `SAM3TiledCount`.
- Bench: `eval/run_count_bench.py` (estabilidad × repeats, latencia, diagnósticos). Ver `eval/README.md`.

```bash
./tools/synth_dataset/eval/run_count_bench.py
./tools/synth_dataset/eval/run_count_bench.py --dry-run
```

## Próximos experimentos

1. Correr bench y revisar overlays (estabilidad `pred_span`, fantasmas, huecos).
2. Ajustar thr / max_aspect / ROI solo si el overlay falla de forma sistemática.
3. A/B nativo `sam3_count_native_experimental` si aporta overlays más limpios.
4. Reabrir depth **solo** si el rebar lejano sigue fallando tras ROI.
5. Implementar B (2-etapas crop-a-ROI) o C (detector dedicado) para romper el techo de recall en haces laterales.
