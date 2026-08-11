# Synth dataset workflows

**Canonical (git):** this directory.

**Comfy UI path (symlink → repo):**

```text
/srv/vythios/shared/comfy/user/default/workflows/
```

## Sync / single copy

```bash
cd /srv/vythios/shared/projects/gomez/comfyui-dgx-spark

./tools/synth_dataset/sync_workflows.sh link    # preferred: shared → repo symlinks
./tools/synth_dataset/sync_workflows.sh status
# Escape hatches if the UI replaces a symlink with a real file:
./tools/synth_dataset/sync_workflows.sh pull   # Comfy file → repo
./tools/synth_dataset/sync_workflows.sh push   # repo → Comfy file (undoes link)
```

Whitelisted for link/status:

| File | Role |
|------|------|
| `sam3_count_tiled.json` | **Canonical count:** preprocess OFF → upscale → ROI `SAM3TiledCount` → PNG+JSON |
| `sam3_count.json` | Shortcut 1×1 (aligned with `rebar_ends`) |
| `sam3_label.json` | SAM3 → YOLO labels |
| `multiangle_qwen_edit_2511.json` | Qwen Edit 2511 + Multiangle |

Also in this folder (repo only, not auto-linked):

| File | Role |
|------|------|
| `sam3_count_native_experimental.json` | A/B native SAM3.1 — **not** production |
| `archive/` | Snapshots before accuracy changes |

### Count presets

See `../presets/count_presets.json` and `../AUDIT_SAM3_COUNT.md`.
