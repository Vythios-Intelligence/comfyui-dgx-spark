# Evaluación orientada a inventario

El objetivo del conteo SAM3 es **ahorrar el conteo manual** a quien hace inventario.
No pedimos rellenar ground truth contando a mano: eso derrota el propósito.

## Cómo validar (sin inventariar a mano)

Prioridad práctica:

1. **Revisión visual rápida del overlay** — ¿las máscaras caen sobre objetos reales? ¿faltan zonas obvias? ¿hay fantasmas?
2. **Estabilidad** — misma imagen + mismo preset, 2–3 runs: el conteo no debería saltar mucho.
3. **Consistencia entre variantes** — ROI auto vs 1×1 vs 2×2 fijo: si divergen mucho, inspeccionar overlays (no “elegir el número más grande”).
4. **Latencia** — tiempo aceptable para el flujo de inventario.
5. **Señales del pipeline** en `count.json` / `run_meta.json`: `n_raw_dets`, `n_nms_merged`, `n_shape_rejected`, `grid_reason`.

Métricas proxy útiles (automáticas):

| Señal | Lectura |
|-------|---------|
| `count` estable entre runs | reproducibilidad |
| `n_nms_merged` alto | posible solape/tiles duplicando |
| `n_shape_rejected` alto | filtro de forma agresivo o prompt fragmentando |
| latencia | coste operativo |

## Bench

```bash
# Compara variantes; escribe predicted counts + latency + stability (2 passes)
./tools/synth_dataset/eval/run_count_bench.py

./tools/synth_dataset/eval/run_count_bench.py --dry-run
```

Salida en `eval/bench_results_*.json` y overlays bajo `/srv/vythios/shared/comfy/output/synth_runs/bench_*`.

Referencias opcionales (`reference_counts.csv`) solo si alguien **ya** conoce un número de inventario por otro medio (albarán, conteo previo, etc.). No es un paso del flujo diario.
