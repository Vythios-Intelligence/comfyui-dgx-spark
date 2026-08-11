#!/usr/bin/env python3
"""Run count variants and collect a comparison table (outputs under shared comfy).

Does not invent ground truth. If eval/manual_counts.csv has filled manual_count
values, computes MAE; otherwise only reports predicted counts + latency.
"""

from __future__ import annotations

import argparse
import csv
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


def load_manual() -> dict[str, float]:
    path = HERE / "manual_counts.csv"
    out: dict[str, float] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw = (row.get("manual_count") or "").strip()
            if not raw or raw.startswith("FILL"):
                continue
            out[row["image"]] = float(raw)
    return out


VARIANTS = [
    {
        "name": "B_rebar_roi_auto",
        "images": ["rebar_smoke_plan.png", "rebar_two_bundles.png", "rebar_stack_clean.png"],
        "args": ["--preset", "rebar_ends", "--auto-grid"],
    },
    {
        "name": "A0_rebar_no_preproc_manual2x2",
        "images": ["rebar_smoke_plan.png"],
        "args": [
            "--preset",
            "rebar_ends",
            "--no-auto-grid",
            "--tile-grid",
            "2x2",
            "--clahe",
            "0",
            "--unsharp",
            "0",
        ],
    },
    {
        "name": "B_brick_roi_auto",
        "images": ["pavers_bricks.png"],
        "args": ["--preset", "brick_faces", "--auto-grid"],
    },
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    py = str(PY if PY.is_file() else sys.executable)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    manual = load_manual()
    rows = []

    for var in VARIANTS:
        for img_name in var["images"]:
            img = INPUT / img_name
            run_id = f"bench_{stamp}_{var['name']}_{Path(img_name).stem}"
            cmd = [
                py,
                "-u",
                str(CLI),
                "count",
                "--image",
                str(img),
                "--run-id",
                run_id,
                *var["args"],
            ]
            print("RUN", " ".join(cmd), flush=True)
            if args.dry_run:
                continue
            if not img.is_file():
                rows.append({"variant": var["name"], "image": img_name, "error": "missing"})
                continue
            proc = subprocess.run(cmd, cwd=str(REPO))
            meta_path = OUT_ROOT / run_id / "run_meta.json"
            count_path = OUT_ROOT / run_id / "count.json"
            pred = None
            secs = None
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("results"):
                    pred = meta["results"][0].get("n_masks")
                    secs = meta["results"][0].get("total_s")
            if count_path.is_file():
                pred = json.loads(count_path.read_text(encoding="utf-8")).get("count", pred)
            gt = manual.get(img_name)
            rows.append(
                {
                    "variant": var["name"],
                    "image": img_name,
                    "pred": pred,
                    "manual": gt,
                    "abs_err": (abs(pred - gt) if pred is not None and gt is not None else None),
                    "seconds": secs,
                    "exit": proc.returncode,
                    "run_id": run_id,
                }
            )

    out = HERE / f"bench_results_{stamp}.json"
    if not args.dry_run:
        out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE {out}", flush=True)
    else:
        print(json.dumps(rows or VARIANTS, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
