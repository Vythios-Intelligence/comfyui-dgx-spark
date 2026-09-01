# ComfyUI workflows — shared runtime only

**Do not store workflow JSON in this git repo.**

Runtime source of truth (edit / load / test only here):

```text
/srv/vythios/shared/comfy/user/default/workflows/
```

Expected synth-related names:

| File | Role |
|------|------|
| `sam3_label.json` | SAM3 → YOLO labeling |
| `multiangle_qwen_edit_2511.json` | Qwen multiangle synth |
| `equirect_pano_v1.json` | Equirect 360 for Isaac env generation |

```bash
./tools/synth_dataset/sync_workflows.sh status
./tools/synth_dataset/sync_workflows.sh list
```

CLI modes (`coco` / `label` / …) always read from that shared path.
