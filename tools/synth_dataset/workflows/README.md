# Workflow snapshots (optional git)

**Runtime source of truth (always use this):**

```text
/srv/vythios/shared/comfy/user/default/workflows/
```

Edit, load, and test workflows **only from shared**. CLI count/label modes also read from shared.

This directory is an optional **git snapshot**, not what ComfyUI or the CLI use at runtime.

```bash
# After editing in Comfy UI / shared — optional backup into git:
./tools/synth_dataset/sync_workflows.sh pull

# Seed/recover shared from a git snapshot:
./tools/synth_dataset/sync_workflows.sh push

./tools/synth_dataset/sync_workflows.sh status
```

Whitelisted names:

| File | Role |
|------|------|
| `sam3_count_tiled.json` | **Canonical** inventory count (UI diaria; `SAM3TiledCountByObject`; 1 line=1 object; `|=` synonyms) |
| `sam3_count_twostage.json` | Path B experimental (`SAM3TwoStageCount` / `rebar_pile_roi`) |
| `sam3_count.json` | **Debug only** 1×1 — no inventario; prefer tiled `auto_grid` OFF + grid 1×1 |
| `sam3_count_native_experimental.json` | Discarded A/B (native SAM3.1; lost to DGX tiled 2026-08-11) |
| `sam3_label.json` | SAM3 → YOLO |
| `multiangle_qwen_edit_2511.json` | Multiangle synth |

Arquitectura: **2 workflows de conteo** (tiled + twostage). CLI = batch/presets/eval, no runtime diario.  
`archive/` = historical only (old prompts/thresholds).

A/B harness: `../eval/ab_native_sam3.py`.
