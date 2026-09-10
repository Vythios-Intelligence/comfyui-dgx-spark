---
name: improve-dataset
description: Fill variable-class presence gaps on a workspace COCO dump via Lightly seed pick, Comfy staging, and dry compare_audit. Use when the user asks to improve dataset X, rellenar gaps de train, augment construction_safety / PPE train, or run the Grok dataset loop. Never reads /srv/vythios/shared/datasets or promotes to raw/.
---

# Improve dataset (workspace sandbox)

Loop input is **this repo**: `data/datasets/<name>/`. Shared `/srv/vythios/shared/datasets` (incl. `raw/`) is out of scope. One chat = one `<name>`.

Do not `Read` images. Do not paste full COCO JSON. Report counts from audit/compare.

## 1. Confirm the dump

`data/datasets/<name>/train/_annotations.coco.json` must exist.

If missing: **stop**. Ask Juan to drop the Roboflow COCO there. Do **not** search `/srv/vythios/shared/datasets`.

Train only. Leave `valid/` and `test/` alone.

## 1b. Distribution (before generate)

Print boxes **and** unique images per class × S/M/L (report only). Presence gaps (`class_images`, `clase:all`) use **variable** classes only after an iterative coverage peel (`n_images / n_train`; `--ubiquity-abs` 0.8, `--ubiquity-rel` 2.0). Scene-default classes (almost every photo) never get a presence gap. Fill order: rare class first, then small bboxes (S then M then L) as source ranking — not a box-count quota. There is no `--coco-size-threshold`. Do not equalize box counts. Do not paste full COCO. Do not Read JPGs.

Also run `balance_review` (counts, `hosted_by`, P0 class_images queue):

```bash
cd "$WS"
./venv/bin/python tools/synth_dataset/audit.py --name "$NAME" \
  --out data/exports/${NAME}_distribution.json
./venv/bin/python tools/synth_dataset/balance_review.py --name "$NAME" \
  --out data/exports/${NAME}_balance.json
```

Report the stderr TSV (`n_boxes` vs `n_images`, `scene_default`, `hosted_by`, `class_images_gap`). Then ingest / tag / pick.

## 2. Lightly ingest / tag / pick

Cwd = `/srv/vythios/shared/projects/lightly-studio`, its `.venv`. Pass **explicit** `--coco` / `--out` / `--out-dir` under this repo’s `data/`. Do not change Lightly’s `DEFAULT_RAW_ROOT`. Do not `fetch` without `--dest data/datasets/<name>`. Never `fetch --force` onto `raw/`.

```bash
LS=/srv/vythios/shared/projects/lightly-studio
WS=/srv/vythios/shared/projects/gomez/comfyui-dgx-spark
NAME=<name>

cd "$LS"
.venv/bin/python scripts/ingest.py "$WS/data/datasets/$NAME" --name "$NAME" --split train
.venv/bin/python scripts/tag_bbox_bins.py --name "$NAME" \
  --coco "$WS/data/datasets/$NAME/train" \
  --out "$WS/data/exports/${NAME}_bbox_bins.json"
.venv/bin/python scripts/pick_seeds.py --name "$NAME" \
  --coco "$WS/data/datasets/$NAME/train" \
  --out-dir "$WS/data/exports"
```

`n_seeds = min(per_gap, max(faltan, 1), n_candidatos)` is already in `pick_seeds`. Skip cells with `seeds=0`.

If the gap is **class_images** (`clase:all`, too few photos of a **variable** class vs the presence floor), prefer copy-paste over multiangle. Copy-paste ranks **host instances**, not whole photos: crop this host; labels are boxes contained in that host (mutex siblings dropped). Dest fit or downscale ≤ 1 (never upscale). Within a class, paste **S then M then L**. Destinations are shuffled among valid backgrounds (`--seed`). Photometric jitter is **on by default** (after paste; boxes unchanged). **Do not pass class names.** Omit `--target` so cells come from audit `class_images` gaps on this dump.

To grow a **small** dump toward a usable RF-DETR count (not just the relative floor), pass `--grow-target 200` (ignores `--max-per-gap`). Then `compare_audit --target-overshoot -1`. Do not put pastes in `valid/` or `test/`.

```bash
cd "$WS"
./venv/bin/python tools/synth_dataset/copy_paste.py --name "$NAME" \
  --label-mode scene \
  --out-root data/synth_runs \
  --visualize
```

`--label-mode scene` keeps background boxes + the paste rectangle (correct for training). `pasted-only` writes only the new box (easier collateral, missing labels if promoted). Then skip Comfy for those cells and go to compare_audit on `data/synth_runs/cpaste_*/coco`.

`--api-key` is discouraged (shows in `ps`); use `ROBOFLOW_API_KEY` if fetch is needed.

## 3. Comfy staging (this repo `venv`)

Only for appearance diversity, not bbox scale. GPU free, Comfy up. **Always** `--out-root data/synth_runs`. `--source-coco` is an in-repo ontology whose **category names overlap this dump**, not the client JSON. Do not assume PPE.

```bash
cd "$WS"
./venv/bin/python tools/synth_dataset/match_recipe.py --name "$NAME"
```

If `ontology` is null, skip Comfy. If `bridge` is set, pass `--bridges <id> --complete-absence` (required; `coco` exits otherwise).

```bash
./venv/bin/python -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image-list data/exports/${NAME}_seeds_<class>_<bin>.txt \
  --source-coco <ontology.path from match_recipe> \
  --bridges <id> --complete-absence \
  --out-root data/synth_runs
```

Qwen yaw/zoom do not change bbox scale. Copy-paste fills presence (`clase:all`); sources prefer small boxes. Default `coco` samples CCTV poses: stratified-random yaw (`--n-views`, default 5), pitch in [-22, 8], zoom in [2, 8] far-biased (never wide; retries lerp zoom→5, pitch→0). Photometric jitter runs **after** SAM3/judge on kept views (boxes unchanged). Do **not** pass `--looks` unless Juan asks — look phrases are opt-in illumination-only and drop on retry. Do not pass `--zooms 0,5,8` or `--angles 0,72,…` for generation. Optional `--vertical-angles` is cartesian pitch. `measure-zoom` is optional diagnostics, not a GO/NO-GO. If `match_recipe` returns a `bridge`, `coco` requires `--bridges <id> --complete-absence`. `coco` judges each view by default (`--no-judge` to disable; `--max-retries 2`). PPE attachments run on host crops (`host_crop_attachments`).

```bash
# After a small coco run with --angles 0 --zooms 0,5,8 (positive class seeds M/L):
./venv/bin/python tools/synth_dataset/measure_zoom.py \
  --name "$NAME" \
  --clase person \
  --staging data/synth_runs/<run_id>/coco \
  --out data/exports/${NAME}_zoom_measure.json
```

`comfy_load` may copy a seed to `shared/comfy/input/seeds/` — do not list or Read those PNGs. Do not explore `shared/comfy` or `shared/datasets`.

If Comfy is down (port 8188): stop generation; still run compare only if staging already exists.

## 4. compare_audit (dry)

```bash
./venv/bin/python tools/synth_dataset/compare_audit.py \
  data/datasets/$NAME/train \
  data/synth_runs/<run_id>/coco \
  --out data/exports/${NAME}_compare.json
```

Omit `--target` unless Juan names cells; default is `class_images` gaps in train. Gates: target cell improves (`n_images` for `:all`); `:all` stays ≤ presence floor + `--target-overshoot` (default 32); S/M/L have no box-count cap; no new FAIL cells; variable classes outside the request do not gain more than `--collateral-max` boxes. Train `scene_default` and `implies_on_fill` (spatial host + siblings) are not collateral. Categories match **by name**. Exit 0/1. `merge_train` is always false.

## 5. Stop

Print the compare JSON summary (counts, deltas, verdict). **Do not** copy to `raw/`. If it looks good, Juan decides.

Copy-paste staging images carry `synth_source` (crop donor) and `synth_dest` (background). `copy_paste_manifest.json` repeats that as `pastes`. If a human later re-splits train+staging, the split unit is `paste_groups()` (union-find of source, dest, and derived). Do not put pastes in `valid/` or `test/`. Groups can be large: two pastes that share a dest merge their sources. That is the leak-safe behavior.

Never `git commit` / `git push` / `docker compose down` unless Juan asks.
