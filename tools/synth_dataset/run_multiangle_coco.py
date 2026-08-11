#!/usr/bin/env python3
"""Smoke pipeline for ComfyUI SAM3 staging (YOLO → COCO + viz).

Modes:
  coco   — 1 image → N Qwen multiangle views → SAM3 → YOLO → COCO
  label  — image(s) → SAM3 only → YOLO → COCO (+ visualizations)
  masks  — image(s) → SAM3 masks overlay only (no YOLO/COCO)
  count  — image(s) → SAM3 count (masks + number; same as UI sam3_count)
  record — stub

Uses ComfyUI-SAM3-DGX-Spark (SAM3Grounding + SaveYOLOLabels / CountSAM3Detections).
Staging only under:
  /srv/vythios/shared/comfy/output/synth_runs/<run_id>/

Runtime workflows (always):
  /srv/vythios/shared/comfy/user/default/workflows/
Edit / load / test only from shared. Optional snapshot to git:
  ./tools/synth_dataset/sync_workflows.sh pull

Does NOT merge into the source train split.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SMOKE = REPO / "scripts" / "smoke"
sys.path.insert(0, str(SMOKE))
sys.path.insert(0, str(HERE))

# wf_smoke parses sys.argv at import time — shield our CLI args.
_argv = sys.argv[:]
sys.argv = [str(SMOKE / "wf_smoke.py"), "image_z_image_turbo", "600"]
import wf_smoke  # noqa: E402

sys.argv = _argv

from lib.yolo_to_coco_staging import export_staging_coco  # noqa: E402
from sam3_annotate_comfy import (  # noqa: E402
    annotate_images_comfy,
    run_count_tiled_multiprompt,
    run_count_via_comfy,
    run_masks_overlay,
)

# Preprocess helpers live in the Comfy custom node package (single source).
_SYNTH = REPO / "custom_nodes" / "ComfyUI-SynthYOLO"
if _SYNTH.is_dir() and str(_SYNTH) not in sys.path:
    sys.path.insert(0, str(_SYNTH))
try:
    from image_preprocess import apply_clahe_np, apply_unsharp_np  # noqa: E402
except ImportError:  # pragma: no cover
    apply_clahe_np = apply_unsharp_np = None  # type: ignore


def _preprocess_for_count(src: Path, run_dir: Path, clahe: float, unsharp: float) -> Path:
    """Optional CLAHE/unsharp → write under run_dir and return path to use."""
    if (clahe <= 0 and unsharp <= 0) or apply_clahe_np is None:
        return src
    from PIL import Image
    import numpy as np

    rgb = np.asarray(Image.open(src).convert("RGB"))
    if clahe > 0:
        rgb = apply_clahe_np(rgb, clip_limit=float(clahe))
    if unsharp > 0:
        rgb = apply_unsharp_np(rgb, amount=float(unsharp))
    out = run_dir / f"preproc_{src.name}"
    Image.fromarray(rgb).save(out)
    return out

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
wf_smoke.BASE = BASE

# Runtime workflows: always shared Comfy userdata (not git / working tree).
COMFY_WORKFLOWS = Path("/srv/vythios/shared/comfy/user/default/workflows")
DEFAULT_WORKFLOW = COMFY_WORKFLOWS / "multiangle_qwen_edit_2511.json"
DEFAULT_SAM3_WORKFLOW = COMFY_WORKFLOWS / "sam3_label.json"
DEFAULT_COUNT_TILED_WORKFLOW = COMFY_WORKFLOWS / "sam3_count_tiled.json"
DEFAULT_COCO = HERE / "ontologies" / "construction_ppe.json"
DEFAULT_OUT_ROOT = Path("/srv/vythios/shared/comfy/output/synth_runs")
DEFAULT_INPUT_DIR = Path("/srv/vythios/shared/comfy/input")
DEFAULT_ANGLES = "0,72,144,216,288"
COUNT_PRESETS_PATH = HERE / "presets" / "count_presets.json"

# Preset key → CLI flags that mean "user overrode this field".
_PRESET_CLI_FLAGS: dict[str, tuple[str, ...]] = {
    "prompt": ("--prompt",),
    "label": ("--label",),
    "confidence": ("--sam3-confidence",),
    "max_aspect": ("--max-aspect",),
    "min_extent": ("--min-extent",),
    "clahe": ("--clahe",),
    "unsharp": ("--unsharp",),
    "max_side": ("--max-side",),
    "nms_mode": ("--nms-mode",),
    "auto_grid": ("--auto-grid", "--no-auto-grid"),
    "shape_filter": ("--no-shape-filter",),
    "tile_grid": ("--tile-grid",),
    "tile_overlap": ("--tile-overlap",),
    "centroid_dedup_px": ("--centroid-dedup",),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_count_presets() -> dict:
    if not COUNT_PRESETS_PATH.is_file():
        return {}
    return json.loads(COUNT_PRESETS_PATH.read_text(encoding="utf-8"))


def _cli_has(argv: Sequence[str], *options: str) -> bool:
    """True if any of the option strings appear on the CLI (including --opt=value)."""
    for tok in argv:
        for opt in options:
            if tok == opt or tok.startswith(opt + "="):
                return True
    return False


def apply_count_preset(
    args: argparse.Namespace, argv: Sequence[str] | None = None
) -> None:
    """Fill unset count fields from --preset. Explicit CLI flags always win."""
    name = getattr(args, "preset", None)
    if not name:
        return
    presets = load_count_presets()
    if name not in presets:
        raise SystemExit(
            f"unknown --preset {name!r}; choose from: {', '.join(sorted(presets))}"
        )
    p = presets[name]
    argv = list(sys.argv[1:] if argv is None else argv)

    def _take(key: str) -> bool:
        return not _cli_has(argv, *_PRESET_CLI_FLAGS[key])

    if _take("prompt") and p.get("prompt"):
        args.prompt = str(p["prompt"])
    if _take("label"):
        if getattr(args, "label", None) in (None, ""):
            args.label = p.get("label", args.prompt)
    if _take("confidence") and "confidence" in p:
        args.sam3_confidence = float(p["confidence"])
    if _take("max_aspect") and "max_aspect" in p:
        args.max_aspect = float(p["max_aspect"])
    if _take("min_extent") and "min_extent" in p:
        args.min_extent = float(p["min_extent"])
    if _take("clahe") and "clahe" in p:
        args.clahe = float(p["clahe"])
    if _take("unsharp") and "unsharp" in p:
        args.unsharp = float(p["unsharp"])
    if _take("max_side") and "max_side" in p:
        args.max_side = int(p["max_side"])
    if _take("nms_mode") and "nms_mode" in p:
        args.nms_mode = str(p["nms_mode"])
    if _take("auto_grid") and "auto_grid" in p:
        args.auto_grid = bool(p["auto_grid"])
    if _take("shape_filter") and "shape_filter" in p:
        args.no_shape_filter = not bool(p["shape_filter"])
    if _take("tile_grid") and "tile_grid" in p:
        args.tile_grid = str(p["tile_grid"])
    if _take("tile_overlap") and "tile_overlap" in p:
        args.tile_overlap = float(p["tile_overlap"])
    if _take("centroid_dedup_px") and "centroid_dedup_px" in p:
        args.centroid_dedup = float(p["centroid_dedup_px"])

    log(
        f"preset={name}: prompt={args.prompt!r} thr={args.sam3_confidence} "
        f"max_aspect={args.max_aspect} clahe={args.clahe} unsharp={args.unsharp} "
        f"auto_grid={args.auto_grid} grid={args.tile_grid} "
        f"overlap={args.tile_overlap} centroid_dedup={args.centroid_dedup} "
        f"(CLI overrides preserved when flags were passed)"
    )


def require_sam3_nodes(*, need_yolo: bool = True, need_count: bool = False) -> dict:
    info = wf_smoke.api("/object_info")
    required = ["LoadSAM3Model", "SAM3Grounding"]
    if need_yolo:
        required.append("SaveYOLOLabels")
    if need_count:
        required.append("CountSAM3Detections")
        required.append("ImageScaleToMaxDimension")
    for req in required:
        if req not in info:
            raise SystemExit(
                f"ComfyUI missing node {req!r}. "
                "Ensure ComfyUI-SAM3-DGX-Spark is not blacklisted and "
                "ComfyUI-SynthYOLO is loaded. Ask a docker-capable admin to "
                "restart Comfy if nodes were just added "
                "(Manager /manager/reboot or compose recreate)."
            )
    return info


def ontology_from_classes(classes: list[str]) -> dict:
    cats = []
    for i, name in enumerate(classes, start=1):
        cats.append({"id": i, "name": name, "supercategory": "object"})
    return {
        "info": {"description": "ad-hoc SAM3 label ontology"},
        "licenses": [],
        "categories": cats,
    }


def parse_classes(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [c.strip() for c in raw.split(",") if c.strip()]


def finish_coco_export(
    *,
    run_dir: Path,
    source_coco: dict,
    yolo_dir: Path,
    coco_dir: Path,
    n_images: int,
    meta_extra: dict | None = None,
) -> dict:
    log("export staging COCO + visualizations (no merge)")
    summary = export_staging_coco(
        source_coco,
        yolo_dir,
        coco_dir,
        synth_prefix="synth_",
        cctv_look=False,
    )
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    meta["n_images"] = n_images
    meta["coco"] = summary
    if meta_extra:
        meta.update(meta_extra)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log(f"DONE → {run_dir}")
    log(f"COCO JSON: {summary['json']}")
    log(f"viz:       {summary['visualizations']}")
    return summary


def build_multiangle_prompt(workflow_path: Path, input_image: str):
    wf = json.loads(workflow_path.read_text(encoding="utf-8"))
    object_info = wf_smoke.api("/object_info")
    prompt = wf_smoke.ui_to_api(wf, object_info)
    ks_id = mc_id = save_id = None
    load_ids: list[str] = []
    for nid, node in prompt.items():
        ct = node.get("class_type")
        if ct == "KSampler":
            ks_id = nid
        elif ct == "QwenMultiangleCameraNode":
            mc_id = nid
        elif ct == "LoadImage":
            load_ids.append(nid)
        elif ct == "SaveImage":
            save_id = nid
    if ks_id is None or mc_id is None or save_id is None or not load_ids:
        raise RuntimeError(
            f"missing nodes: KSampler={ks_id} multiangle={mc_id} "
            f"LoadImage={load_ids} SaveImage={save_id}"
        )
    for lid in load_ids:
        prompt[lid]["inputs"]["image"] = input_image
    for node in prompt.values():
        for k, v in list(node["inputs"].items()):
            if isinstance(v, str) and v.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                if v in ("example.png",) or v.startswith("(pid-") or "rf." in v:
                    node["inputs"][k] = input_image
    return prompt, ks_id, mc_id, save_id


def run_prompt(prompt: dict, timeout: int = 600) -> dict:
    """Queue a prompt and poll /history until completed (stdlib only)."""
    cid = f"synth-{uuid.uuid4().hex[:8]}"
    resp = wf_smoke.api("/prompt", {"prompt": prompt, "client_id": cid})
    if "prompt_id" not in resp:
        raise RuntimeError(f"queue rejected: {json.dumps(resp)[:500]}")
    pid = resp["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2)
        hist = wf_smoke.api(f"/history/{pid}")
        if pid not in hist:
            continue
        entry = hist[pid]
        st = entry.get("status") or {}
        if st.get("status_str") == "error":
            msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
            raise RuntimeError(json.dumps(msgs)[:800])
        if st.get("completed") or entry.get("outputs"):
            return {
                "prompt_id": pid,
                "total_s": round(time.time() - t0, 2),
                "history": entry,
            }
    raise RuntimeError(f"timeout after {timeout}s waiting for {pid}")


def collect_output_images(history: dict, comfy_output: Path) -> list[Path]:
    outs: list[Path] = []
    for node_out in (history.get("outputs") or {}).values():
        for img in node_out.get("images") or []:
            sub = img.get("subfolder") or ""
            name = img["filename"]
            p = comfy_output / sub / name if sub else comfy_output / name
            if p.is_file():
                outs.append(p)
    return outs


def ensure_input_image(src: Path, input_dir: Path) -> str:
    input_dir.mkdir(parents=True, exist_ok=True)
    dest = input_dir / src.name
    if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dest)
        log(f"copied input → {dest}")
    return src.name


def generate_angles(
    *,
    workflow: Path,
    input_name: str,
    angles: list[float],
    seed0: int,
    run_images_dir: Path,
    comfy_output: Path,
    filename_prefix: str,
) -> list[Path]:
    prompt, ks_id, mc_id, save_id = build_multiangle_prompt(workflow, input_name)
    prompt[save_id]["inputs"]["filename_prefix"] = filename_prefix
    generated: list[Path] = []
    for i, angle in enumerate(angles):
        seed = seed0 + i
        prompt[ks_id]["inputs"]["seed"] = seed
        prompt[mc_id]["inputs"]["horizontal_angle"] = float(angle)
        log(f"generate {i+1}/{len(angles)}: angle={angle} seed={seed}")
        res = run_prompt(prompt)
        log(f"  done in {res['total_s']}s prompt_id={res['prompt_id']}")
        outs = collect_output_images(res["history"], comfy_output)
        if not outs:
            raise RuntimeError(f"no SaveImage outputs for angle={angle}")
        outs = sorted(outs, key=lambda p: p.stat().st_mtime, reverse=True)
        src = outs[0]
        dest = run_images_dir / f"angle_{int(angle):03d}_seed_{seed}{src.suffix}"
        shutil.copy2(src, dest)
        generated.append(dest)
        # quick black-image check (mean luminance)
        try:
            from PIL import Image
            import statistics

            im = Image.open(dest).convert("L")
            sample = list(im.resize((64, 64)).getdata())
            mean = statistics.fmean(sample)
            if mean < 2.0:
                log(f"  WARNING: near-black image mean_luma={mean:.2f} (SAM3 node interference?)")
        except Exception as exc:  # noqa: BLE001
            log(f"  (luma check skipped: {exc})")
        log(f"  saved {dest.name}")
    return generated


def cmd_coco(args: argparse.Namespace) -> int:
    source_coco = json.loads(Path(args.source_coco).read_text(encoding="utf-8"))
    src_image = Path(args.image)
    if not src_image.is_file():
        raise SystemExit(f"image not found: {src_image}")

    info = require_sam3_nodes()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_root) / run_id
    images_dir = run_dir / "images"
    yolo_dir = run_dir / "yolo"
    coco_dir = run_dir / "coco"
    images_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "mode": "coco",
                "source_image": str(src_image),
                "source_coco": str(args.source_coco),
                "angles": args.angles,
                "labeler": "comfyui_sam3_dgx_spark",
                "merge_train": False,
                "started": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    input_name = ensure_input_image(src_image, Path(args.comfy_input))
    prefix = f"synth_runs/{run_id}/gen/Qwen_MA"
    angles = [float(x) for x in args.angles.split(",") if x.strip() != ""]
    if not angles:
        raise SystemExit("empty --angles")

    log(f"run_dir={run_dir}")
    log(f"generating {len(angles)} angles via ComfyUI {BASE}")
    generated = generate_angles(
        workflow=Path(args.workflow),
        input_name=input_name,
        angles=angles,
        seed0=args.seed,
        run_images_dir=images_dir,
        comfy_output=Path(args.comfy_output),
        filename_prefix=prefix,
    )

    log(f"SAM3 annotate {len(generated)} images (ComfyUI-SAM3-DGX-Spark)")
    annotate_images_comfy(
        generated,
        source_coco=source_coco,
        yolo_root=yolo_dir,
        run_prompt=run_prompt,
        ui_to_api=wf_smoke.ui_to_api,
        object_info=info,
        comfy_input=Path(args.comfy_input),
        comfy_output=Path(args.comfy_output),
        workflow=Path(args.sam3_workflow),
        confidence=args.sam3_confidence,
        label_rel_prefix=f"synth_runs/{run_id}/yolo/labels/train",
    )

    finish_coco_export(
        run_dir=run_dir,
        source_coco=source_coco,
        yolo_dir=yolo_dir,
        coco_dir=coco_dir,
        n_images=len(generated),
        meta_extra={"n_generated": len(generated)},
    )
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    """SAM3-only path: image(s) → YOLO → COCO + box visualizations."""
    images = [Path(p) for p in args.image]
    for p in images:
        if not p.is_file():
            raise SystemExit(f"image not found: {p}")

    classes = parse_classes(args.classes)
    if classes:
        source_coco = ontology_from_classes(classes)
        allow_identity = True
        complete_absence = False
        source_desc = f"classes={classes}"
    else:
        source_coco = json.loads(Path(args.source_coco).read_text(encoding="utf-8"))
        allow_identity = False
        complete_absence = not args.no_complete_absence
        source_desc = str(args.source_coco)

    info = require_sam3_nodes()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_root) / run_id
    images_dir = run_dir / "images"
    yolo_dir = run_dir / "yolo"
    coco_dir = run_dir / "coco"
    images_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for src in images:
        dest = images_dir / src.name
        if dest.resolve() != src.resolve():
            shutil.copy2(src, dest)
        staged.append(dest)
        ensure_input_image(src, Path(args.comfy_input))

    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "mode": "label",
                "source_images": [str(p) for p in images],
                "source_coco": source_desc,
                "classes": classes or None,
                "labeler": "comfyui_sam3_dgx_spark",
                "merge_train": False,
                "started": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    log(f"run_dir={run_dir}")
    log(f"SAM3-only annotate {len(staged)} image(s) via ComfyUI {BASE}")
    annotate_images_comfy(
        staged,
        source_coco=source_coco,
        yolo_root=yolo_dir,
        run_prompt=run_prompt,
        ui_to_api=wf_smoke.ui_to_api,
        object_info=info,
        comfy_input=Path(args.comfy_input),
        comfy_output=Path(args.comfy_output),
        workflow=Path(args.sam3_workflow),
        confidence=args.sam3_confidence,
        label_rel_prefix=f"synth_runs/{run_id}/yolo/labels/train",
        allow_identity=allow_identity,
        complete_absence=complete_absence,
    )

    finish_coco_export(
        run_dir=run_dir,
        source_coco=source_coco,
        yolo_dir=yolo_dir,
        coco_dir=coco_dir,
        n_images=len(staged),
    )
    return 0


def cmd_masks(args: argparse.Namespace) -> int:
    """SAM3 text grounding → overlay_masks_no_boxes.png only (no YOLO/COCO)."""
    images = [Path(p) for p in args.image]
    for p in images:
        if not p.is_file():
            raise SystemExit(f"image not found: {p}")

    prompt = (args.prompt or "").strip()
    if not prompt:
        raise SystemExit("--prompt is required (e.g. 'circular metal end')")

    require_sam3_nodes(need_yolo=False)

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for src in images:
        ensure_input_image(src, Path(args.comfy_input))
        if len(images) == 1:
            out_path = run_dir / "overlay_masks_no_boxes.png"
        else:
            out_path = run_dir / f"overlay_masks_no_boxes_{src.stem}.png"
        log(f"SAM3 masks overlay: {src.name} prompt={prompt!r} thr={args.sam3_confidence}")
        meta = run_masks_overlay(
            src,
            text_prompt=prompt,
            confidence=args.sam3_confidence,
            out_path=out_path,
            comfy_input=Path(args.comfy_input),
            comfy_output=Path(args.comfy_output),
            run_prompt=run_prompt,
        )
        results.append({"image": str(src), **meta})
        log(f"  {meta['n_masks']} masks → {out_path} ({meta.get('total_s')}s)")

    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "mode": "masks",
                "prompt": prompt,
                "sam3_confidence": args.sam3_confidence,
                "boxes": False,
                "yolo": False,
                "coco": False,
                "results": results,
                "finished": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"DONE → {run_dir}")
    return 0


def cmd_count(args: argparse.Namespace) -> int:
    """SAM3 open-vocab count — one masks+number PNG (optional tiling / multi-prompt)."""
    apply_count_preset(args)
    images = [Path(p) for p in args.image]
    for p in images:
        if not p.is_file():
            raise SystemExit(f"image not found: {p}")

    prompt = (args.prompt or "").strip()
    if not prompt:
        raise SystemExit("--prompt or --preset is required (e.g. --preset rebar_ends)")

    extra = [
        p.strip()
        for p in (args.extra_prompts or "").split(",")
        if p.strip()
    ]
    prompts = [prompt] + [p for p in extra if p != prompt]

    try:
        gx_s, gy_s = str(args.tile_grid).lower().split("x", 1)
        grid_x, grid_y = int(gx_s), int(gy_s)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"invalid --tile-grid {args.tile_grid!r} (use e.g. 2x2)") from exc

    auto_grid = bool(args.auto_grid)
    use_tiled = auto_grid or grid_x > 1 or grid_y > 1 or len(prompts) > 1
    require_sam3_nodes(need_yolo=False, need_count=not use_tiled)
    if use_tiled:
        info = wf_smoke.api("/object_info")
        for req in (
            "LoadSAM3Model",
            "SAM3TiledCount",
            "ImageScaleToMaxDimension",
            "ImageCLAHE",
            "ImageUnsharp",
        ):
            if req not in info:
                raise SystemExit(f"ComfyUI missing node {req!r}")
        wf_count = Path(
            getattr(args, "count_workflow", None) or DEFAULT_COUNT_TILED_WORKFLOW
        )
        if not wf_count.is_file():
            raise SystemExit(
                f"shared count workflow missing: {wf_count}\n"
                "Create/edit it under /srv/vythios/shared/comfy/user/default/workflows/"
            )

    nms_iou = None if float(args.nms_iou) < 0 else float(args.nms_iou)

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    label = (args.label or prompt).strip()
    results = []
    object_info = wf_smoke.api("/object_info") if use_tiled else {}
    for src in images:
        # Tiled path: CLAHE/unsharp run inside the shared workflow nodes.
        # 1x1 shortcut: optional host preprocess (no CLAHE nodes in that graph).
        if use_tiled:
            src_use = src
        else:
            src_use = _preprocess_for_count(
                src, run_dir, float(args.clahe), float(args.unsharp)
            )
            if src_use != src:
                log(
                    f"preprocess: clahe={args.clahe} unsharp={args.unsharp} → {src_use.name}"
                )
        ensure_input_image(src_use, Path(args.comfy_input))
        if len(images) == 1:
            out_path = run_dir / "count.png"
        else:
            out_path = run_dir / f"count_{src.stem}.png"
        if use_tiled:
            log(
                f"SAM3 count (shared sam3_count_tiled): {src_use.name} prompts={prompts} "
                f"grid={args.tile_grid} auto_grid={auto_grid} thr={args.sam3_confidence}"
            )
            meta = run_count_tiled_multiprompt(
                src_use,
                prompts=prompts,
                confidence=args.sam3_confidence,
                out_path=out_path,
                comfy_input=Path(args.comfy_input),
                comfy_output=Path(args.comfy_output),
                run_prompt=run_prompt,
                ui_to_api=wf_smoke.ui_to_api,
                object_info=object_info,
                label=label,
                min_score=args.min_score,
                max_side=args.max_side,
                checkpoint=args.checkpoint,
                tile_grid=str(args.tile_grid),
                tile_overlap=args.tile_overlap,
                nms_iou=nms_iou,
                nms_mode=args.nms_mode,
                shape_filter=not args.no_shape_filter,
                max_aspect=args.max_aspect,
                min_extent=args.min_extent,
                min_area=args.min_area,
                max_area=args.max_area,
                auto_grid=auto_grid,
                centroid_dedup_px=float(getattr(args, "centroid_dedup", 0.0)),
                clahe=float(args.clahe),
                unsharp=float(args.unsharp),
                workflow=Path(
                    getattr(args, "count_workflow", None) or DEFAULT_COUNT_TILED_WORKFLOW
                ),
            )
        else:
            log(
                f"SAM3 count: {src_use.name} prompt={prompt!r} thr={args.sam3_confidence} "
                f"max_side={args.max_side}"
            )
            meta = run_count_via_comfy(
                src_use,
                text_prompt=prompt,
                confidence=args.sam3_confidence,
                out_path=out_path,
                comfy_input=Path(args.comfy_input),
                comfy_output=Path(args.comfy_output),
                run_prompt=run_prompt,
                label=label,
                min_score=args.min_score,
                max_side=args.max_side,
                checkpoint=args.checkpoint,
                shape_filter=not args.no_shape_filter,
                max_aspect=args.max_aspect,
                min_extent=args.min_extent,
                min_area=args.min_area,
                max_area=args.max_area,
            )
        row = {
            "image": str(src),
            "image_preproc": str(src_use) if src_use != src else None,
            "clahe": float(args.clahe),
            "unsharp": float(args.unsharp),
            **meta,
        }
        results.append(row)
        count_json = {
            "count": int(meta.get("n_masks") or meta.get("count") or 0),
            "summary": meta.get("summary"),
            "boxes": meta.get("boxes"),
            "scores": meta.get("scores"),
            "image": str(src),
            "prompt": prompt,
            "confidence": args.sam3_confidence,
            "preset": getattr(args, "preset", None),
            "grid_reason": meta.get("grid_reason"),
            "n_raw_dets": meta.get("n_raw_dets"),
            "n_nms_merged": meta.get("n_nms_merged"),
            "n_shape_rejected": meta.get("n_shape_rejected"),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        cj_path = out_path.with_suffix(".json")
        cj_path.write_text(json.dumps(count_json, indent=2) + "\n", encoding="utf-8")
        log(f"  {meta.get('summary')} → {out_path} + {cj_path.name} ({meta.get('total_s')}s)")

    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "mode": "count",
                "preset": getattr(args, "preset", None),
                "prompt": prompt,
                "prompts": prompts,
                "label": label,
                "clahe": float(args.clahe),
                "unsharp": float(args.unsharp),
                "sam3_confidence": args.sam3_confidence,
                "min_score": args.min_score,
                "max_side": args.max_side,
                "checkpoint": args.checkpoint,
                "tile_grid": args.tile_grid,
                "tile_overlap": args.tile_overlap,
                "nms_iou": args.nms_iou,
                "results": results,
                "finished": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"DONE → {run_dir}")
    return 0


def cmd_record(_args: argparse.Namespace) -> int:
    print(
        "mode 'record' is not implemented yet.\n"
        "Planned: extract frames → optional multiangle → SAM3 with --classes → COCO staging.\n"
        "Use mode 'label', 'masks', 'count', or 'coco'.",
        file=sys.stderr,
    )
    return 2


def _add_common_sam3_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sam3-workflow", type=Path, default=DEFAULT_SAM3_WORKFLOW)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--run-id", default=None)
    p.add_argument("--comfy-input", type=Path, default=DEFAULT_INPUT_DIR)
    p.add_argument(
        "--comfy-output",
        type=Path,
        default=Path("/srv/vythios/shared/comfy/output"),
    )
    p.add_argument("--sam3-confidence", type=float, default=0.2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_coco = sub.add_parser("coco", help="Multiangle + SAM3 staging from a COCO seed image")
    p_coco.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_INPUT_DIR / "ppe_0000_jpg.rf.dCaRuILBQc5ayAR7EILL.jpg",
        help="Source image (copied into ComfyUI input if needed)",
    )
    p_coco.add_argument("--source-coco", type=Path, default=DEFAULT_COCO)
    p_coco.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    p_coco.add_argument("--angles", default=DEFAULT_ANGLES)
    p_coco.add_argument("--seed", type=int, default=1000)
    _add_common_sam3_args(p_coco)
    p_coco.set_defaults(func=cmd_coco)

    p_label = sub.add_parser(
        "label",
        help="SAM3-only: image(s) → YOLO → COCO + visualizations (no multiangle)",
    )
    p_label.add_argument(
        "--image",
        type=Path,
        nargs="+",
        required=True,
        help="One or more images to label",
    )
    p_label.add_argument(
        "--classes",
        default=None,
        help="Comma-separated open-vocab classes (e.g. 'steel bar,rebar'). "
        "If omitted, uses --source-coco ontology + PPE bridges.",
    )
    p_label.add_argument("--source-coco", type=Path, default=DEFAULT_COCO)
    p_label.add_argument(
        "--no-complete-absence",
        action="store_true",
        help="Skip PPE absence heuristics (no-vest / person completion). "
        "Implied when --classes is set.",
    )
    _add_common_sam3_args(p_label)
    p_label.set_defaults(func=cmd_label)

    p_masks = sub.add_parser(
        "masks",
        help="SAM3 masks overlay only: image → overlay_masks_no_boxes.png (no YOLO/COCO)",
    )
    p_masks.add_argument(
        "--image",
        type=Path,
        nargs="+",
        required=True,
        help="One or more images",
    )
    p_masks.add_argument(
        "--prompt",
        required=True,
        help="SAM3 text prompt (e.g. 'circular metal end')",
    )
    _add_common_sam3_args(p_masks)
    p_masks.set_defaults(func=cmd_masks)

    p_count = sub.add_parser(
        "count",
        help="SAM3 open-vocab count (masks + number PNG; same as UI sam3_count)",
    )
    p_count.add_argument(
        "--image",
        type=Path,
        nargs="+",
        required=True,
        help="One or more images",
    )
    p_count.add_argument(
        "--count-workflow",
        type=Path,
        default=DEFAULT_COUNT_TILED_WORKFLOW,
        help=(
            "Shared Comfy UI workflow for tiled count "
            f"(default {DEFAULT_COUNT_TILED_WORKFLOW})"
        ),
    )
    p_count.add_argument(
        "--preset",
        default=None,
        help="Named preset from presets/count_presets.json (e.g. rebar_ends, brick_faces)",
    )
    p_count.add_argument(
        "--prompt",
        default="",
        help="SAM3 text prompt (required unless --preset supplies it)",
    )
    p_count.add_argument(
        "--label",
        default=None,
        help="Text drawn on the overlay (default: same as --prompt)",
    )
    p_count.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Extra score filter after SAM3 threshold (default 0)",
    )
    p_count.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="Upscale longest side to this size before SAM3 (default 1280)",
    )
    p_count.add_argument(
        "--checkpoint",
        default="sam3.safetensors",
        help="Checkpoint under models/sam3/ (default sam3.safetensors)",
    )
    p_count.add_argument(
        "--extra-prompts",
        default="",
        help="Comma-separated extra SAM3 prompts (merged with --prompt via NMS)",
    )
    p_count.add_argument(
        "--tile-grid",
        default="1x1",
        help="Tiling grid WxH (e.g. 2x2). 1x1 disables tiling",
    )
    p_count.add_argument(
        "--tile-overlap",
        type=float,
        default=0.25,
        help="Tile overlap fraction when tiling (default 0.25)",
    )
    p_count.add_argument(
        "--nms-iou",
        type=float,
        default=-1.0,
        help="IoU for NMS (-1 = auto: 0.45 if grid<3 else 0.50)",
    )
    p_count.add_argument(
        "--nms-mode",
        choices=("hybrid", "box", "mask"),
        default="hybrid",
        help="NMS: hybrid suppresses if box OR mask IoU >= thr",
    )
    p_count.add_argument(
        "--auto-grid",
        action="store_true",
        default=True,
        help="Probe 1x1 then ROI-density tile grid (default ON; use --no-auto-grid)",
    )
    p_count.add_argument(
        "--no-auto-grid",
        action="store_false",
        dest="auto_grid",
        help="Disable auto-grid / ROI tiling",
    )
    p_count.add_argument(
        "--clahe",
        type=float,
        default=0.0,
        help="CLAHE clip_limit before count (0 = off; try 2.0 for sun-blown brick faces)",
    )
    p_count.add_argument(
        "--unsharp",
        type=float,
        default=0.0,
        help="Unsharp amount before count (0 = off; try 0.35 for soft DoF rebar)",
    )
    p_count.add_argument(
        "--no-shape-filter",
        action="store_true",
        help="Disable mask shape filter (keeps elongated shaft false positives)",
    )
    p_count.add_argument(
        "--max-aspect",
        type=float,
        default=5.0,
        help="Reject masks whose bbox long/short side ratio exceeds this (default 5.0)",
    )
    p_count.add_argument(
        "--min-extent",
        type=float,
        default=0.25,
        help="Reject masks with area/bbox_area below this (default 0.25)",
    )
    p_count.add_argument(
        "--min-area",
        type=int,
        default=0,
        help="Reject masks smaller than this many pixels (0 = off)",
    )
    p_count.add_argument(
        "--max-area",
        type=int,
        default=0,
        help="Reject masks larger than this many pixels (0 = off)",
    )
    p_count.add_argument(
        "--centroid-dedup",
        type=float,
        default=0.0,
        help=(
            "After NMS, drop lower-score dets whose centroids are within this "
            "distance in px (0 = off; helps fine grids not double-count seams)"
        ),
    )
    _add_common_sam3_args(p_count)
    p_count.set_defaults(func=cmd_count)

    p_rec = sub.add_parser("record", help="(Deferred) label frames from a recording")
    p_rec.add_argument("--frames", type=Path, help="Directory of frames")
    p_rec.add_argument("--classes", help="Comma-separated class names to label")
    p_rec.set_defaults(func=cmd_record)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
