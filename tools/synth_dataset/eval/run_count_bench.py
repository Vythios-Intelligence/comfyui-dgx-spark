#!/usr/bin/env python3
"""Compare count variants for inventory use — no hand-counting required.

Primary signals: predicted count, latency, stability across repeats, and
pipeline diagnostics (raw/nms/shape). Optional reference_counts.csv only if a
known inventory number already exists from another source (packing list, etc.).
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


def load_optional_references() -> dict[str, float]:
    path = HERE / "reference_counts.csv"
    out: dict[str, float] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row or (row.get("image") or "").startswith("#"):
                continue
            raw = (row.get("reference_count") or "").strip()
            if not raw:
                continue
            try:
                out[row["image"]] = float(raw)
            except ValueError:
                continue
    return out


# Variant names: A_* = production tiled paths. Do not use B_* here — Path B is
# the experimental two-stage preset rebar_pile_roi (sam3_count_twostage).
VARIANTS = [
    {
        "name": "A_rebar_roi_auto",
        "images": ["rebar_smoke_plan.png", "rebar_two_bundles.png", "rebar_stack_clean.png"],
        "args": ["--preset", "rebar_ends", "--auto-grid"],
    },
    {
        "name": "A0_rebar_fixed_2x2",
        "images": ["rebar_smoke_plan.png"],
        "args": [
            "--preset",
            "rebar_ends",
            "--no-auto-grid",
            "--tile-grid",
            "2x2",
        ],
    },
    {
        "name": "A_brick_roi_auto",
        "images": ["pavers_bricks.png"],
        "args": ["--preset", "brick_faces", "--auto-grid"],
    },
]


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
        *extra,
    ]
    print("RUN", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO))
    meta_path = OUT_ROOT / run_id / "run_meta.json"
    count_path = OUT_ROOT / run_id / "count.json"
    row: dict = {"exit": proc.returncode, "run_id": run_id}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("results"):
            r0 = meta["results"][0]
            row.update(
                {
                    "pred": r0.get("n_masks"),
                    "seconds": r0.get("total_s"),
                    "n_raw_dets": r0.get("n_raw_dets"),
                    "n_nms_merged": r0.get("n_nms_merged"),
                    "n_shape_rejected": r0.get("n_shape_rejected"),
                    "grid_reason": r0.get("grid_reason"),
                    "overlay": r0.get("overlay"),
                }
            )
    if count_path.is_file():
        cj = json.loads(count_path.read_text(encoding="utf-8"))
        row["pred"] = cj.get("count", row.get("pred"))
        row["summary"] = cj.get("summary")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="Runs per variant×image for stability (default 2)",
    )
    args = ap.parse_args()

    py = str(PY if PY.is_file() else sys.executable)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    refs = load_optional_references()
    rows = []

    for var in VARIANTS:
        for img_name in var["images"]:
            img = INPUT / img_name
            if args.dry_run:
                rows.append({"variant": var["name"], "image": img_name, "dry_run": True})
                continue
            if not img.is_file():
                rows.append({"variant": var["name"], "image": img_name, "error": "missing"})
                continue

            preds: list[int] = []
            pass_rows: list[dict] = []
            for i in range(max(1, int(args.repeats))):
                run_id = f"bench_{stamp}_{var['name']}_{Path(img_name).stem}_r{i+1}"
                one = _run_once(py, img, run_id, list(var["args"]))
                pass_rows.append(one)
                if one.get("pred") is not None:
                    preds.append(int(one["pred"]))

            pred_mean = sum(preds) / len(preds) if preds else None
            pred_span = (max(preds) - min(preds)) if len(preds) >= 2 else 0
            ref = refs.get(img_name)
            rows.append(
                {
                    "variant": var["name"],
                    "image": img_name,
                    "pred_mean": pred_mean,
                    "pred_span": pred_span,
                    "stable": pred_span <= 2 if preds else None,
                    "reference": ref,
                    "abs_err_vs_reference": (
                        abs(pred_mean - ref) if pred_mean is not None and ref is not None else None
                    ),
                    "seconds_mean": (
                        sum(p.get("seconds") or 0 for p in pass_rows) / max(1, len(pass_rows))
                    ),
                    "passes": pass_rows,
                    "qa_hint": "Inspect overlay PNGs; do not hand-count the image.",
                }
            )

    out = HERE / f"bench_results_{stamp}.json"
    if not args.dry_run:
        out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE {out}", flush=True)
        for r in rows:
            print(
                f"  {r.get('variant')} {r.get('image')}: "
                f"pred≈{r.get('pred_mean')} span={r.get('pred_span')} "
                f"stable={r.get('stable')} t≈{r.get('seconds_mean')}s",
                flush=True,
            )
    else:
        print(json.dumps(rows or VARIANTS, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
