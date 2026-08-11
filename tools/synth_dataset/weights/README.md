# Synth dataset weights (local / shared)

Large checkpoints live on disk here and under `${COMFY_DATA_ROOT}/models/`. They are **gitignored**.

## Facebook / Meta SAM3 (`sam3.pt`)

Copied from OpenFabrik HF cache so OpenFabrik can be removed later without losing the file.

| Path | Notes |
|------|--------|
| [`facebook_sam3.pt`](facebook_sam3.pt) (this dir) | Same bytes as Meta `sam3.pt` |
| `/srv/vythios/shared/comfy/models/sam3/facebook_sam3.pt` | Shared Comfy data root (preferred durable path) |

Source snapshot (OpenFabrik, optional after copy):

`OpenFabrik/my_cache_dir/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt`

**Not the same** as ComfyUI-SAM3-DGX-Spark / Comfy-Org weights:

- `models/sam3/sam3.safetensors` — custom node DGX-Spark (`LoadSAM3Model`)
- `models/checkpoints/sam3.1_multiplex_fp16.safetensors` — native Comfy `SAM3_Detect`

`LoadSAM3Model` (ComfyUI-SAM3-DGX-Spark) can select either file via the **checkpoint** combo (`sam3.safetensors` default, or `facebook_sam3.pt`). Same Meta key format expected; large accuracy gains are unlikely vs resolution/prompt.

Legacy note: OpenFabrik / Meta Python loaders historically used `facebook_sam3.pt` directly; native Comfy `SAM3_Detect` uses different multiplex weights under `models/checkpoints/`.
