# Workflow snapshots (optional git)

**Runtime source of truth (always use this):**

```text
/srv/vythios/shared/comfy/user/default/workflows/
```

Edit, load, and test workflows **only from shared**. CLI `coco` / `label` / `masks` / `render` also read from shared.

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
| `sam3_label.json` | SAM3 → YOLO labeling |
| `multiangle_qwen_edit_2511.json` | Qwen multiangle synth |
| `equirect_pano_v1.json` | Equirect 360 for Isaac env generation |

`archive/` = historical only.
