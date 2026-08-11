# Synth dataset workflows

**Canonical location (edit / load in ComfyUI):**

```text
/srv/vythios/shared/comfy/user/default/workflows/
```

This folder is a **versionable mirror** of whitelisted JSON files only.

## Sync (safe — whitelist only)

```bash
cd /srv/vythios/shared/projects/gomez/comfyui-dgx-spark

# After editing in Comfy UI → update repo mirror
./tools/synth_dataset/sync_workflows.sh pull

# After editing in the repo → update Comfy panel
./tools/synth_dataset/sync_workflows.sh push

./tools/synth_dataset/sync_workflows.sh status
```

Synced files only:

| File | Role |
|------|------|
| `sam3_count_tiled.json` | **Canonical count:** CLAHE → unsharp → upscale → SAM3TiledCount (auto_grid) |
| `sam3_count.json` | Shortcut 1×1 count (no tiling); same shape filter via CountSAM3Detections |
| `sam3_label.json` | SAM3 → YOLO labels |
| `multiangle_qwen_edit_2511.json` | Qwen Edit 2511 + Multiangle |

### Count presets (see Note inside `sam3_count_tiled`)

- **rebar_ends:** prompt `circular metal end`, thr ~0.12–0.15, `max_aspect` **5.0**
- **brick_faces:** prompt `brick`, thr ~0.15, `max_aspect` 3.0
- Prefer short prompts; bypass preprocess with CLAHE `clip_limit=0` / Unsharp `amount=0`

Does **not** touch other workflows, users, or cluster paths.
