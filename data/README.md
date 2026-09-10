# Workspace generation sandbox

Working set for the Grok bot dataset loop. **Not** the training source of truth.

| Path | Role |
|---|---|
| `data/datasets/<name>/` | Operator drops a Roboflow-style COCO dump here. Loop input. |
| `data/exports/` | Lightly coverage JSON + seed lists (`--image-list`). |
| `data/synth_runs/<run_id>/` | Comfy staging (`coco --out-root data/synth_runs`). `merge_train: false`. |

Gitignores everything under `data/` except this README and `.gitkeep` files. Images are also listed in `.cursorignore` so the agent does not index JPEGs.

## Write / delete map

| Path | Who writes | Bot may delete? |
|---|---|---|
| `data/datasets/<name>/` | Operator drop, or `fetch --dest` here | Only that sandbox name, and only if Juan asks `--force` |
| `data/exports/` | tag / pick / compare | Overwrite JSON/txt for this run |
| `data/synth_runs/<run_id>/` | `coco --out-root` | Rewrite that run; `_masks_tmp_*` cleanup OK |
| `/srv/vythios/shared/datasets/**` (incl. `raw/`) | Human, after review | **Never** (no list, no Read, no fetch dest, no `--force`) |
| `.env`, tokens | Operator | Never open / log |
| `valid/` / `test/` in the dump | Dump as landed | Do not augment |
| `/srv/vythios/shared/comfy/{models,input,output}` | Comfy engine | Do not explore. `comfy_load` may copy a seed to `input/seeds/` (plumbing) |

If `data/datasets/<name>/train/_annotations.coco.json` is missing, **stop**. Do not search `/srv/vythios/shared/datasets`.

After `compare_audit` looks good, a **person** may copy the dump into `datasets/raw/`. The bot does not promote.

Copy-paste writes `synth_source` / `synth_dest` on each staging image and a `pastes` list in `copy_paste_manifest.json`. If you later re-split train+staging, use `paste_groups()` as the unit (same idea as Isaac `run_id`): a derived photo stays with its crop source and dest background. Do not send pastes to `valid/` or `test/`. Shared dests merge groups; that is expected.

## How to invoke (SSH node, two venvs)

Cursor on Windows → Remote SSH to spark-node1. Open **this** checkout. One chat = one dataset name.

1. Confirm the dump: `data/datasets/<name>/train/_annotations.coco.json`
2. `audit.py --name` — print `n_boxes` vs `n_images` per class (stderr TSV; JSON under `data/exports/`)
3. Lightly (cwd = lightly-studio, its `.venv`): ingest / tag / pick with `--coco` and `--out` / `--out-dir` under this repo’s `data/`
4. Presence / appearance: `copy_paste.py` (real crops; sources ranked S→M→L) **or** Comfy `coco --out-root data/synth_runs` (random CCTV yaw/pitch, far-biased zoom). `--zooms 0,5,8` is a LoRA-token probe for `measure-zoom`, not a distance grid.
5. `compare_audit` (dry union; target overshoot cap default 32). Stop with the JSON. No copy to `raw/`.

Never `fetch --force` onto `raw/`. Never `git commit` / `git push` unless Juan asks. Never `docker compose down`.
