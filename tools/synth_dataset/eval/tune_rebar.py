#!/usr/bin/env python3
"""A/B sweep to squeeze SAM3 recall on dense/defocused rebar piles.

Runs the `count` CLI over the cartesian product of
  {max_side} x {grid} x {prompt} x {preprocess}
using the shared `sam3_count_tiled.json` workflow (runtime SoT — no tiling is
reimplemented here). Each combo writes an overlay + count.json under
  output/synth_runs/tune_<image>/<combo>/
and a per-image `summary.json` with count, grid_reason, latency and the spread
across combos (stability signal).

Inventory QA note: there is no hand-count ground truth. Pick the combo with the
best visual coverage (inspect overlays) AND a stable count; do NOT chase a
single number. See eval/README.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYNTH = HERE.parent
REPO = SYNTH.parents[1]
INPUT = Path("/srv/vythios/shared/comfy/input")
OUT_ROOT = Path("/srv/vythios/shared/comfy/output/synth_runs")
PY = REPO / "venv" / "bin" / "python"
CLI = SYNTH / "run_multiangle_coco.py"

# Sweep axes. Keep lean by default (runtime ~ n_combos * ~30s * n_images).
MAX_SIDES = [1280, 2048]
# (name, extra CLI args) — grid strategy.
GRIDS: list[tuple[str, list[str]]] = [
    ("auto", ["--auto-grid"]),
    ("4x4", ["--no-auto-grid", "--tile-grid", "4x4", "--tile-overlap", "0.3"]),
    ("5x5", ["--no-auto-grid", "--tile-grid", "5x5", "--tile-overlap", "0.3"]),
]
# (name, prompt string). Empirical: "circular metal end" is the only phrasing
# SAM3 responds to here; "rebar end" returns 0 (kept as an opt-in control).
PROMPTS: list[tuple[str, str]] = [
    ("circular", "circular metal end"),
]
PROMPTS_OPTIONAL: list[tuple[str, str]] = [
    ("rebar_end", "rebar end"),
]
# (name, extra CLI args) — host/workflow preprocess.
PREPROCS: list[tuple[str, list[str]]] = [
    ("none", []),
    ("unsharp035", ["--unsharp", "0.35"]),
    ("clahe15", ["--clahe", "1.5"]),
]

DEFAULT_IMAGES = ["rebar_pile_new.png", "rebar_stack_clean.png"]


def _run_once(py: str, img: Path, run_id: str, extra: list[str]) -> dict:
    cmd = [
        py,
        "-u",
        str(CLI),
        "count",
        "--image",
        str(img),
        "--run-id",
        run_id,
        "--sam3-confidence",
        "0.15",
        "--max-aspect",
        "5.0",
        "--centroid-dedup",
        "8.0",
        *extra,
    ]
    print("RUN", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO))
    run_dir = OUT_ROOT / run_id
    count_path = run_dir / "count.json"
    meta_path = run_dir / "run_meta.json"
    row: dict = {"exit": proc.returncode, "run_id": run_id}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("results"):
            r0 = meta["results"][0]
            row.update(
                {
                    "pred": r0.get("n_masks"),
                    "seconds": r0.get("total_s"),
                    "grid_reason": r0.get("grid_reason"),
                    "tile_grid": r0.get("tile_grid"),
                    "centroid_dedup_px": r0.get("centroid_dedup_px"),
                    "overlay": r0.get("overlay"),
                }
            )
    if count_path.is_file():
        cj = json.loads(count_path.read_text(encoding="utf-8"))
        row["pred"] = cj.get("count", row.get("pred"))
        row["summary"] = cj.get("summary")
    return row


def _selected(names: list[str] | None, axis: list[tuple]) -> list[tuple]:
    if not names:
        return axis
    keep = set(names)
    pool = {a[0]: a for a in axis}
    # allow opting into the known-dead 'rebar_end' control explicitly
    for a in PROMPTS_OPTIONAL:
        pool.setdefault(a[0], a)
    return [pool[n] for n in names if n in pool]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--images",
        nargs="+",
        default=DEFAULT_IMAGES,
        help=f"Image filenames under {INPUT} (default {DEFAULT_IMAGES})",
    )
    ap.add_argument("--max-sides", nargs="+", type=int, default=MAX_SIDES)
    ap.add_argument(
        "--grids", nargs="+", default=None, help="Subset of grid names (auto 4x4 5x5)"
    )
    ap.add_argument(
        "--prompts", nargs="+", default=None, help="Subset of prompt names (circular rebar_end)"
    )
    ap.add_argument(
        "--preprocs", nargs="+", default=None, help="Subset of preproc names (none unsharp035 clahe15)"
    )
    ap.add_argument("--dry-run", action="store_true", help="List combos without running")
    args = ap.parse_args()

    grids = _selected(args.grids, GRIDS)
    prompts = _selected(args.prompts, PROMPTS)
    preprocs = _selected(args.preprocs, PREPROCS)
    py = str(PY if PY.is_file() else sys.executable)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    n_combos = len(args.max_sides) * len(grids) * len(prompts) * len(preprocs)
    print(
        f"sweep: {len(args.images)} images x {n_combos} combos = "
        f"{len(args.images) * n_combos} runs",
        flush=True,
    )

    overall: list[dict] = []
    for img_name in args.images:
        img = INPUT / img_name
        stem = Path(img_name).stem
        combos: list[dict] = []
        for ms, (gname, gargs), (pname, ptext), (ppname, ppargs) in itertools.product(
            args.max_sides, grids, prompts, preprocs
        ):
            combo_name = f"ms{ms}_{gname}_{pname}_{ppname}"
            run_id = f"tune_{stem}/{combo_name}"
            extra = [
                "--max-side",
                str(ms),
                "--prompt",
                ptext,
                *gargs,
                *ppargs,
            ]
            if args.dry_run:
                combos.append({"combo": combo_name, "run_id": run_id, "args": extra})
                continue
            if not img.is_file():
                combos.append({"combo": combo_name, "error": f"missing {img}"})
                continue
            row = _run_once(py, img, run_id, extra)
            row["combo"] = combo_name
            row["max_side"] = ms
            row["grid_strategy"] = gname
            row["prompt_name"] = pname
            row["preproc"] = ppname
            combos.append(row)
            print(
                f"  {combo_name}: pred={row.get('pred')} "
                f"grid={row.get('tile_grid')} t={row.get('seconds')}s",
                flush=True,
            )

        preds = [c["pred"] for c in combos if isinstance(c.get("pred"), int)]
        summary = {
            "image": img_name,
            "stamp": stamp,
            "n_combos": len(combos),
            "pred_min": min(preds) if preds else None,
            "pred_max": max(preds) if preds else None,
            "pred_span": (max(preds) - min(preds)) if preds else None,
            "best_by_count": (
                max(
                    (c for c in combos if isinstance(c.get("pred"), int)),
                    key=lambda c: c["pred"],
                    default={},
                ).get("combo")
                if preds
                else None
            ),
            "qa_hint": (
                "Highest count != best. Open the overlay PNGs of the top combos and "
                "pick the one whose masks cover the pile without duplicating seams."
            ),
            "combos": combos,
        }
        if not args.dry_run:
            out_dir = OUT_ROOT / f"tune_{stem}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"WROTE {out_dir / 'summary.json'} "
                f"(span {summary['pred_min']}..{summary['pred_max']})",
                flush=True,
            )
        overall.append(summary)

    if args.dry_run:
        print(json.dumps(overall, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
