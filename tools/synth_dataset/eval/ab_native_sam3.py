#!/usr/bin/env python3
"""A/B smoke: native SAM3_Detect (sam3.1_multiplex_fp16) vs production tiled count.

No tiling on the native path — only Scale + Detect. Compares overlays and
bbox counts on rebar scenes. Production baselines are re-run with presets.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYNTH = HERE.parent
REPO = SYNTH.parents[1]
SMOKE = REPO / "scripts" / "smoke"
INPUT = Path("/srv/vythios/shared/comfy/input")
OUT_ROOT = Path("/srv/vythios/shared/comfy/output/synth_runs")
COMFY_INPUT = Path("/srv/vythios/shared/comfy/input")
COMFY_OUTPUT = Path("/srv/vythios/shared/comfy/output")
PY = REPO / "venv" / "bin" / "python"
CLI = SYNTH / "run_multiangle_coco.py"

DEFAULT_IMAGES = ["rebar_pile_new.png", "rebar_two_bundles.png"]


def _import_wf_smoke():
    sys.path.insert(0, str(SMOKE))
    argv = sys.argv[:]
    sys.argv = [str(SMOKE / "wf_smoke.py"), "image_z_image_turbo", "600"]
    import wf_smoke  # noqa: E402

    sys.argv = argv
    return wf_smoke


def ensure_input(src: Path) -> str:
    dest = COMFY_INPUT / src.name
    if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dest)
    return src.name


def run_native(
    wf_smoke,
    *,
    image_name: str,
    max_side: int,
    threshold: float,
    prompt: str,
    run_dir: Path,
    timeout: int = 600,
) -> dict:
    """Queue Scale → SAM3_Detect → DrawBBoxes/SaveImage; count bboxes from history."""
    tmp_rel = f"synth_runs/_native_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = COMFY_OUTPUT / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prompt_graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "6": {
            "class_type": "ImageScaleToMaxDimension",
            "inputs": {
                "image": ["1", 0],
                "upscale_method": "lanczos",
                "largest_size": int(max_side),
            },
        },
        "2": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "sam3.1_multiplex_fp16.safetensors"},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 1], "text": prompt},
        },
        "4": {
            "class_type": "SAM3_Detect",
            "inputs": {
                "model": ["2", 0],
                "image": ["6", 0],
                "conditioning": ["3", 0],
                "threshold": float(threshold),
                "refine_iterations": 2,
                # Union mask for viz only — bboxes still list every detection.
                # individual_masks=True can explode SaveImage on dense piles.
                "individual_masks": False,
            },
        },
        "7": {"class_type": "MaskToImage", "inputs": {"mask": ["4", 0]}},
        "8": {
            "class_type": "DrawBBoxes",
            "inputs": {"bboxes": ["4", 1], "image": ["6", 0]},
        },
        "10": {
            "class_type": "CountBoundingBoxes",
            "inputs": {
                "bboxes": ["4", 1],
                "label": "circular metal end",
            },
        },
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["8", 0],
                "filename_prefix": f"{tmp_rel}/bboxes",
            },
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["7", 0],
                "filename_prefix": f"{tmp_rel}/masks",
            },
        },
    }

    t0 = time.time()
    # wf_smoke queues with its own timeout helper if present; else raw API.
    if hasattr(wf_smoke, "run_prompt"):
        res = wf_smoke.run_prompt(prompt_graph, timeout=timeout)
        hist = (res.get("history") or {}).get("outputs") or {}
        total_s = float(res.get("total_s") or (time.time() - t0))
    else:
        cid = str(uuid.uuid4())
        resp = wf_smoke.api("/prompt", {"prompt": prompt_graph, "client_id": cid})
        if "prompt_id" not in resp:
            raise RuntimeError(f"queue rejected: {resp}")
        pid = resp["prompt_id"]
        hist = {}
        while time.time() - t0 < timeout:
            time.sleep(2)
            h = wf_smoke.api(f"/history/{pid}")
            if pid in h and h[pid].get("status", {}).get("completed"):
                hist = h[pid].get("outputs") or {}
                # surface errors
                st = h[pid].get("status") or {}
                if st.get("status_str") == "error":
                    raise RuntimeError(f"native prompt error: {st}")
                break
        else:
            raise TimeoutError(f"native SAM3_Detect timed out after {timeout}s")
        total_s = time.time() - t0

    def _count_bboxes(obj) -> int:
        if obj is None:
            return 0
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except Exception:  # noqa: BLE001
                return 0
        if isinstance(obj, dict) and {"x", "y", "width", "height"} <= set(obj):
            return 1
        if isinstance(obj, list):
            if not obj:
                return 0
            # list[dict] of boxes
            if isinstance(obj[0], dict) and "x" in obj[0]:
                return len(obj)
            # list[list[dict]] per-frame, or UI-wrapped values
            return sum(_count_bboxes(x) for x in obj)
        return 0

    # Prefer CountBoundingBoxes OUTPUT_NODE (SAM3_Detect does not serialize bboxes)
    count = 0
    summary = None
    node10 = hist.get("10") or {}
    texts = node10.get("text") or []
    if texts:
        summary = str(texts[0])
        try:
            count = int(summary.rsplit(":", 1)[-1].strip())
        except ValueError:
            pass
    for key in ("count", "INT", "int"):
        vals = node10.get(key) or []
        if vals and count == 0:
            try:
                count = int(vals[0])
            except (TypeError, ValueError):
                pass

    # Fallback: raw bboxes if ever exposed
    if count == 0:
        node4 = hist.get("4") or {}
        bboxes = (
            node4.get("bboxes")
            or node4.get("BOUNDING_BOX")
            or node4.get("bounding_box")
            or []
        )
        count = _count_bboxes(bboxes)

    run_dir.mkdir(parents=True, exist_ok=True)
    overlay = None
    bbox_hits = sorted(tmp_dir.glob("bboxes_*.png"))
    if bbox_hits:
        overlay = run_dir / "count.png"
        shutil.copy2(bbox_hits[0], overlay)

    meta = {
        "stack": "native_sam3_detect",
        "checkpoint": "sam3.1_multiplex_fp16.safetensors",
        "prompt": prompt,
        "threshold": threshold,
        "max_side": max_side,
        "count": count,
        "summary": summary or f"circular metal end: {count}",
        "total_s": round(total_s, 2),
        "overlay": str(overlay) if overlay else None,
        "history_keys": {k: list(v.keys()) for k, v in hist.items()},
    }
    (run_dir / "count.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return meta


def run_prod(py: str, img: Path, run_id: str, preset: str) -> dict:
    cmd = [
        py,
        "-u",
        str(CLI),
        "count",
        "--image",
        str(img),
        "--preset",
        preset,
        "--run-id",
        run_id,
    ]
    print("RUN", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO))
    row: dict = {"exit": proc.returncode, "run_id": run_id, "stack": "prod_tiled", "preset": preset}
    cj = OUT_ROOT / run_id / "count.json"
    if cj.is_file():
        data = json.loads(cj.read_text(encoding="utf-8"))
        row["count"] = data.get("count")
        row["grid_reason"] = data.get("grid_reason")
        row["summary"] = data.get("summary")
    meta = OUT_ROOT / run_id / "run_meta.json"
    if meta.is_file():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m.get("results"):
            row["total_s"] = m["results"][0].get("total_s")
            row["overlay"] = m["results"][0].get("overlay")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", nargs="+", default=DEFAULT_IMAGES)
    ap.add_argument("--max-sides", nargs="+", type=int, default=[2048])
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument(
        "--prompt",
        default="circular metal end:500",
        help="Native SAM3 prompt; :N caps instances (default 500 for dense piles)",
    )
    ap.add_argument(
        "--skip-prod",
        action="store_true",
        help="Only run native (use existing prod baselines)",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    py = str(PY if PY.is_file() else sys.executable)
    results: list[dict] = []

    if args.dry_run:
        print(json.dumps({"images": args.images, "max_sides": args.max_sides}, indent=2))
        return 0

    wf_smoke = _import_wf_smoke()
    # Ensure required nodes exist
    info = wf_smoke.api("/object_info")
    for req in ("SAM3_Detect", "CheckpointLoaderSimple", "DrawBBoxes", "ImageScaleToMaxDimension"):
        if req not in info:
            raise SystemExit(f"ComfyUI missing node {req!r}")

    for img_name in args.images:
        img = INPUT / img_name
        if not img.is_file():
            results.append({"image": img_name, "error": "missing"})
            continue
        stem = Path(img_name).stem
        ensure_input(img)

        # Production baselines
        if not args.skip_prod:
            for preset in ("rebar_ends", "rebar_pile"):
                rid = f"ab_native_{stamp}/{stem}_prod_{preset}"
                row = run_prod(py, img, rid, preset)
                row["image"] = img_name
                results.append(row)
                print(
                    f"  PROD {preset}: count={row.get('count')} t={row.get('total_s')}s",
                    flush=True,
                )

        for ms in args.max_sides:
            rid = f"ab_native_{stamp}/{stem}_native_ms{ms}"
            run_dir = OUT_ROOT / rid
            print(f"RUN native {img_name} max_side={ms}", flush=True)
            try:
                meta = run_native(
                    wf_smoke,
                    image_name=img.name,
                    max_side=ms,
                    threshold=args.threshold,
                    prompt=args.prompt,
                    run_dir=run_dir,
                )
                meta["image"] = img_name
                meta["run_id"] = rid
                results.append(meta)
                print(
                    f"  NATIVE ms{ms}: count={meta.get('count')} t={meta.get('total_s')}s "
                    f"overlay={meta.get('overlay')}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                err = {"image": img_name, "stack": "native_sam3_detect", "max_side": ms, "error": str(exc)}
                results.append(err)
                print(f"  NATIVE ms{ms}: ERROR {exc}", flush=True)

    out = OUT_ROOT / f"ab_native_{stamp}" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "stamp": stamp,
        "prompt_native": args.prompt,
        "threshold": args.threshold,
        "qa_hint": (
            "Compare overlays: native has NO tiling/NMS/shape filter. "
            "Higher count alone is not a win if shaft FPs explode."
        ),
        "results": results,
    }
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
