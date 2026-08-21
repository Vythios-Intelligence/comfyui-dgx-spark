#!/usr/bin/env python3
"""Label images via ComfyUI-SAM3-DGX-Spark (SAM3Grounding + SaveYOLOLabels)."""

from __future__ import annotations

import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
_SYNTH_NODE = REPO / "custom_nodes" / "ComfyUI-SynthYOLO"
if _SYNTH_NODE.is_dir() and str(_SYNTH_NODE) not in sys.path:
    sys.path.insert(0, str(_SYNTH_NODE))

from lib.complete_labels import complete_absence_labels  # noqa: E402
from lib.synonyms import ROOT_IGNORE, sam3_classes_for  # noqa: E402

# Runtime source of truth: Comfy shared userdata (not the git working tree).
COMFY_WORKFLOWS = Path("/srv/vythios/shared/comfy/user/default/workflows")
DEFAULT_SAM3_WORKFLOW = COMFY_WORKFLOWS / "sam3_label.json"
DEFAULT_COUNT_TILED_WORKFLOW = COMFY_WORKFLOWS / "sam3_count_tiled.json"
DEFAULT_COUNT_TWOSTAGE_WORKFLOW = COMFY_WORKFLOWS / "sam3_count_twostage.json"
DEFAULT_COUNT_WORKFLOW = COMFY_WORKFLOWS / "sam3_count.json"

_OVERLAY_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 128, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 0, 255),
    (0, 255, 128),
    (255, 0, 128),
]


def ontology_class_list(source_coco: dict) -> list[str]:
    names = []
    for c in sorted(source_coco["categories"], key=lambda x: x["id"]):
        n = c["name"]
        if n in ROOT_IGNORE:
            continue
        names.append(n)
    return names


def _find_nodes(prompt: dict) -> dict[str, str]:
    found: dict[str, str] = {}
    for nid, node in prompt.items():
        ct = node.get("class_type")
        if ct in (
            "LoadImage",
            "LoadSAM3Model",
            "SAM3Grounding",
            "SaveYOLOLabels",
            "SaveImage",
        ):
            # first match wins for each type
            found.setdefault(ct, nid)
    need = ("LoadImage", "SAM3Grounding", "SaveYOLOLabels")
    missing = [k for k in need if k not in found]
    if missing:
        raise RuntimeError(f"SAM3 workflow missing nodes: {missing}; have={list(found)}")
    return found


def build_sam3_prompt(workflow_path: Path, ui_to_api, object_info: dict) -> tuple[dict, dict[str, str]]:
    wf = json.loads(workflow_path.read_text(encoding="utf-8"))
    prompt = ui_to_api(wf, object_info)
    return prompt, _find_nodes(prompt)


def annotate_images_comfy(
    image_paths: list[Path],
    *,
    source_coco: dict,
    yolo_root: Path,
    run_prompt,
    ui_to_api,
    object_info: dict,
    comfy_input: Path,
    comfy_output: Path,
    workflow: Path = DEFAULT_SAM3_WORKFLOW,
    confidence: float = 0.2,
    label_rel_prefix: str | None = None,
    allow_identity: bool = False,
    complete_absence: bool = True,
) -> Path:
    """Queue SAM3Grounding per image × class phrase; write YOLO under yolo_root."""
    from lib.synonyms import to_sam3

    ontology = ontology_class_list(source_coco)
    phrases, bridged = sam3_classes_for(ontology, allow_identity=allow_identity)
    if not phrases:
        raise SystemExit("no SAM3-bridged classes in source ontology")

    name_to_id = {n: i for i, n in enumerate(ontology)}
    # phrase → ontology name (first bridge)
    phrase_to_ont = {}
    for name in ontology:
        ph = to_sam3(name, allow_identity=allow_identity)
        if ph is not None and ph not in phrase_to_ont:
            phrase_to_ont[ph] = name

    yolo_root = Path(yolo_root)
    images_dir = yolo_root / "images" / "train"
    labels_dir = yolo_root / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    (yolo_root / "classes.txt").write_text("\n".join(ontology) + "\n", encoding="utf-8")

    prompt, nodes = build_sam3_prompt(workflow, ui_to_api, object_info)
    load_id = nodes["LoadImage"]
    gnd_id = nodes["SAM3Grounding"]
    save_id = nodes["SaveYOLOLabels"]
    vis_id = nodes.get("SaveImage")

    # Relative path under Comfy output/ that SaveYOLOLabels writes into.
    # CLI later copies into yolo_root if needed; prefer writing directly under
    # the run's yolo labels via filename_prefix when label_rel_prefix is set.
    if label_rel_prefix is None:
        # default: write beside run under output, then copy — caller should pass prefix
        label_rel_prefix = "synth_runs/_tmp_yolo/labels/train"

    comfy_input = Path(comfy_input)
    comfy_input.mkdir(parents=True, exist_ok=True)

    for img_path in image_paths:
        img_path = Path(img_path)
        stem = img_path.stem
        dest_img = images_dir / img_path.name
        if dest_img.resolve() != img_path.resolve():
            shutil.copy2(img_path, dest_img)

        # Ensure LoadImage can see the file (Comfy input/)
        in_name = img_path.name
        in_dest = comfy_input / in_name
        if not in_dest.is_file() or in_dest.stat().st_size != img_path.stat().st_size:
            shutil.copy2(img_path, in_dest)

        label_prefix = f"{label_rel_prefix.rstrip('/')}/{stem}"
        label_host = Path(comfy_output) / f"{label_prefix}.txt"
        if label_host.is_file():
            label_host.unlink()

        print(f"SAM3Grounding annotate: {img_path.name}", flush=True)
        for i, phrase in enumerate(phrases):
            ont = phrase_to_ont.get(phrase)
            if ont is None or ont not in name_to_id:
                continue
            cid = name_to_id[ont]
            prompt[load_id]["inputs"]["image"] = in_name
            prompt[gnd_id]["inputs"]["text_prompt"] = phrase
            prompt[gnd_id]["inputs"]["confidence_threshold"] = float(confidence)
            prompt[save_id]["inputs"]["class_id"] = int(cid)
            prompt[save_id]["inputs"]["filename_prefix"] = label_prefix
            prompt[save_id]["inputs"]["append"] = True
            prompt[save_id]["inputs"]["min_score"] = 0.0
            if vis_id is not None:
                prompt[vis_id]["inputs"]["filename_prefix"] = (
                    f"{label_rel_prefix.rsplit('/labels', 1)[0]}/sam3_vis/{stem}_{ont}"
                )
            t0 = time.time()
            res = run_prompt(prompt, timeout=600)
            print(
                f"  [{i+1}/{len(phrases)}] {ont!r} via {phrase!r} "
                f"in {res['total_s']}s",
                flush=True,
            )

        # Post-process: complete absence labels into yolo_root labels
        yolo_label = labels_dir / f"{stem}.txt"
        lines: list[str] = []
        if label_host.is_file():
            lines = [ln.strip() for ln in label_host.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if complete_absence:
            lines = complete_absence_labels(lines, ontology)
        yolo_label.write_text(
            ("\n".join(lines) + ("\n" if lines else "")),
            encoding="utf-8",
        )
        print(f"  wrote {len(lines)} boxes → {yolo_label}", flush=True)

    meta = {
        "ontology": ontology,
        "sam3_phrases": phrases,
        "bridged": bridged,
        "confidence": confidence,
        "n_images": len(image_paths),
        "labeler": "comfyui_sam3_dgx_spark",
        "workflow": str(workflow),
        "allow_identity": allow_identity,
        "complete_absence": complete_absence,
    }
    (yolo_root / "annotate_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return yolo_root


def _build_masks_prompt(
    *,
    image_name: str,
    text_prompt: str,
    confidence: float,
    filename_prefix: str,
) -> dict:
    """Minimal API graph: LoadImage → SAM3Grounding → MaskToImage → SaveImage."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {
            "class_type": "LoadSAM3Model",
            "inputs": {"precision": "auto", "compile": False},
        },
        "3": {
            "class_type": "SAM3Grounding",
            "inputs": {
                "sam3_model_config": ["2", 0],
                "image": ["1", 0],
                "confidence_threshold": float(confidence),
                "text_prompt": text_prompt,
                "max_detections": -1,
            },
        },
        "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["4", 0],
                "filename_prefix": filename_prefix,
            },
        },
    }


def _compose_masks_overlay(src: Image.Image, mask_paths: list[Path]) -> Image.Image:
    base = np.asarray(src.convert("RGB")).astype(np.float32)
    out = base.copy()
    for i, p in enumerate(mask_paths):
        m = np.asarray(Image.open(p).convert("L").resize(src.size, Image.NEAREST))
        sel = m > 127
        if not sel.any():
            continue
        c = _OVERLAY_COLORS[i % len(_OVERLAY_COLORS)]
        for ch in range(3):
            out[..., ch][sel] = out[..., ch][sel] * 0.45 + c[ch] * 0.55
    return Image.fromarray(out.astype(np.uint8))


def run_masks_overlay(
    image_path: Path,
    *,
    text_prompt: str,
    confidence: float,
    out_path: Path,
    comfy_input: Path,
    comfy_output: Path,
    run_prompt,
    timeout: int = 180,
) -> dict:
    """SAM3 text grounding → colored mask overlay. Only ``out_path`` is kept.

    Temporary per-instance mask PNGs are written under Comfy output and deleted.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    comfy_input.mkdir(parents=True, exist_ok=True)

    in_name = image_path.name
    in_dest = comfy_input / in_name
    if not in_dest.is_file() or in_dest.stat().st_size != image_path.stat().st_size:
        shutil.copy2(image_path, in_dest)

    tmp_rel = f"synth_runs/_masks_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = comfy_output / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prompt = _build_masks_prompt(
        image_name=in_name,
        text_prompt=text_prompt,
        confidence=confidence,
        filename_prefix=f"{tmp_rel}/masks",
    )
    try:
        res = run_prompt(prompt, timeout=timeout)
        mask_paths = sorted(tmp_dir.glob("masks_*.png"))
        # Prefer history filenames if glob empty (Comfy naming variants)
        if not mask_paths:
            for node_out in (res.get("history") or {}).get("outputs", {}).values():
                for img in node_out.get("images") or []:
                    sub = img.get("subfolder") or ""
                    p = comfy_output / sub / img["filename"] if sub else comfy_output / img["filename"]
                    if p.is_file():
                        mask_paths.append(p)
            mask_paths = sorted(mask_paths)

        src = Image.open(image_path)
        overlay = _compose_masks_overlay(src, mask_paths)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(out_path)
        return {
            "n_masks": len(mask_paths),
            "overlay": str(out_path),
            "prompt": text_prompt,
            "confidence": confidence,
            "total_s": res.get("total_s"),
        }
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def run_count_via_comfy(
    image_path: Path,
    *,
    text_prompt: str,
    confidence: float,
    out_path: Path,
    comfy_input: Path,
    comfy_output: Path,
    run_prompt,
    label: str | None = None,
    min_score: float = 0.0,
    max_side: int = 1280,
    checkpoint: str = "sam3.safetensors",
    timeout: int = 240,
    shape_filter: bool = True,
    max_aspect: float = 5.0,
    min_extent: float = 0.25,
    min_area: int = 0,
    max_area: int = 0,
) -> dict:
    """Same contract as UI ``sam3_count``: upscale → SAM3 → masks+count PNG only.

    Writes a single image at ``out_path``. Uses a temp Comfy SaveImage prefix
    under ``synth_runs/_count_tmp_*`` and deletes that temp dir afterward.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    comfy_input.mkdir(parents=True, exist_ok=True)

    in_name = image_path.name
    in_dest = comfy_input / in_name
    if not in_dest.is_file() or in_dest.stat().st_size != image_path.stat().st_size:
        shutil.copy2(image_path, in_dest)

    label = (label or text_prompt or "objects").strip()
    tmp_rel = f"synth_runs/_count_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = comfy_output / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Mirrors sam3_count.json (no viz SaveImage).
    prompt = {
        "1": {"class_type": "LoadImage", "inputs": {"image": in_name}},
        "7": {
            "class_type": "ImageScaleToMaxDimension",
            "inputs": {
                "image": ["1", 0],
                "upscale_method": "lanczos",
                "largest_size": int(max_side),
            },
        },
        "2": {
            "class_type": "LoadSAM3Model",
            "inputs": {
                "checkpoint": checkpoint,
                "precision": "auto",
                "compile": False,
            },
        },
        "3": {
            "class_type": "SAM3Grounding",
            "inputs": {
                "sam3_model_config": ["2", 0],
                "image": ["7", 0],
                "confidence_threshold": float(confidence),
                "text_prompt": text_prompt,
                "max_detections": -1,
            },
        },
        "4": {
            "class_type": "CountSAM3Detections",
            "inputs": {
                "scores": ["3", 3],
                "boxes": ["3", 2],
                "image": ["7", 0],
                "masks": ["3", 0],
                "label": label,
                "min_score": float(min_score),
                "shape_filter": bool(shape_filter),
                "max_aspect": float(max_aspect),
                "min_extent": float(min_extent),
                "min_area": int(min_area),
                "max_area": int(max_area),
            },
        },
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["4", 2],
                "filename_prefix": f"{tmp_rel}/count",
            },
        },
    }

    try:
        res = run_prompt(prompt, timeout=timeout)
        outs = (res.get("history") or {}).get("outputs") or {}
        summary = None
        count_n = None
        node4 = outs.get("4") or {}
        texts = node4.get("text") or []
        if texts:
            summary = texts[0]
            # "label: N"
            try:
                count_n = int(str(summary).rsplit(":", 1)[-1].strip())
            except ValueError:
                count_n = None

        saved: list[Path] = []
        for node_out in outs.values():
            for img in node_out.get("images") or []:
                sub = img.get("subfolder") or ""
                p = comfy_output / sub / img["filename"] if sub else comfy_output / img["filename"]
                if p.is_file():
                    saved.append(p)
        if not saved:
            saved = sorted(tmp_dir.glob("count_*.png"))
        if not saved:
            raise RuntimeError("CountSAM3Detections produced no SaveImage output")

        src_png = max(saved, key=lambda p: p.stat().st_mtime)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_png, out_path)

        return {
            "n_masks": count_n,
            "summary": summary,
            "overlay": str(out_path),
            "prompt": text_prompt,
            "label": label,
            "confidence": confidence,
            "max_side": max_side,
            "checkpoint": checkpoint,
            "shape_filter": shape_filter,
            "tile_grid": "1x1",
            "total_s": res.get("total_s"),
        }
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _strip_ui_nodes(wf: dict, drop_types: set[str]) -> dict:
    """Remove UI-only / unavailable nodes and their links (deep copy)."""
    wf = json.loads(json.dumps(wf))
    drop_ids = {n["id"] for n in wf.get("nodes", []) if n.get("type") in drop_types}
    if not drop_ids:
        return wf
    wf["nodes"] = [n for n in wf.get("nodes", []) if n["id"] not in drop_ids]
    kept_links = []
    for link in wf.get("links") or []:
        # UI link: [id, src, sslot, dst, dslot, type]
        if len(link) >= 5 and (link[1] in drop_ids or link[3] in drop_ids):
            continue
        kept_links.append(link)
    wf["links"] = kept_links
    return wf


def _find_first(prompt: dict, class_type: str) -> str | None:
    for nid, node in prompt.items():
        if node.get("class_type") == class_type:
            return nid
    return None


def run_count_tiled_multiprompt(
    image_path: Path,
    *,
    prompts: list[str],
    confidence: float,
    out_path: Path,
    comfy_input: Path,
    comfy_output: Path,
    run_prompt,
    ui_to_api,
    object_info: dict,
    label: str | None = None,
    min_score: float = 0.0,
    max_side: int = 1280,
    checkpoint: str = "sam3.safetensors",
    tile_grid: str = "2x2",
    tile_overlap: float = 0.25,
    nms_iou: float | None = None,
    nms_mode: str = "hybrid",
    timeout: int = 600,
    shape_filter: bool = True,
    max_aspect: float = 5.0,
    min_extent: float = 0.25,
    min_area: int = 0,
    max_area: int = 0,
    auto_grid: bool = True,
    centroid_dedup_px: float = 0.0,
    clahe: float = 0.0,
    unsharp: float = 0.0,
    workflow: Path | None = None,
) -> dict:
    """Count via shared Comfy workflow ``sam3_count_tiled`` (ByObject or legacy).

    Runtime source of truth is ``/srv/vythios/shared/comfy/user/default/workflows/``.
    Prefers ``SAM3TiledCountByObject`` (one object per line; ``|`` synonyms).
    Falls back to ``SAM3TiledCount`` if the node is not loaded yet.
    Preprocess (CLAHE/unsharp) is applied inside the workflow nodes — not on the host.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    prompts = [p.strip() for p in prompts if p and p.strip()]
    if not prompts:
        raise ValueError("prompts must be non-empty")

    wf_path = Path(workflow) if workflow else DEFAULT_COUNT_TILED_WORKFLOW
    if not wf_path.is_file():
        raise FileNotFoundError(
            f"shared count workflow missing: {wf_path} "
            "(edit/create under /srv/vythios/shared/comfy/user/default/workflows/)"
        )

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    comfy_input.mkdir(parents=True, exist_ok=True)

    in_name = image_path.name
    in_dest = comfy_input / in_name
    if not in_dest.is_file() or in_dest.stat().st_size != image_path.stat().st_size:
        shutil.copy2(image_path, in_dest)

    label = (label or prompts[0] or "objects").strip()
    try:
        gx_s, gy_s = str(tile_grid).lower().split("x", 1)
        grid_x, grid_y = max(1, int(gx_s)), max(1, int(gy_s))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid --tile-grid {tile_grid!r}, expected e.g. 2x2") from exc

    drop = {"Note", "MarkdownNote"}
    # SaveCountJSON may be absent until Comfy reloads SynthYOLO — strip if missing.
    if "SaveCountJSON" not in object_info:
        drop.add("SaveCountJSON")

    wf = _strip_ui_nodes(json.loads(wf_path.read_text(encoding="utf-8")), drop)
    prompt = ui_to_api(wf, object_info)

    load_id = _find_first(prompt, "LoadImage")
    tiled_id = _find_first(prompt, "SAM3TiledCountByObject") or _find_first(
        prompt, "SAM3TiledCount"
    )
    save_id = _find_first(prompt, "SaveImage")
    json_id = _find_first(prompt, "SaveCountJSON")
    clahe_id = _find_first(prompt, "ImageCLAHE")
    unsharp_id = _find_first(prompt, "ImageUnsharp")
    scale_id = _find_first(prompt, "ImageScaleToMaxDimension")
    load_sam_id = _find_first(prompt, "LoadSAM3Model")
    if not load_id or not tiled_id or not save_id:
        raise RuntimeError(
            f"shared workflow {wf_path.name} missing "
            "LoadImage/SAM3TiledCountByObject|SAM3TiledCount/SaveImage "
            f"(have={[n.get('class_type') for n in prompt.values()]})"
        )

    tiled_class = prompt[tiled_id].get("class_type")
    by_object = tiled_class == "SAM3TiledCountByObject"

    tmp_rel = f"synth_runs/_count_tiled_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = comfy_output / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prompt[load_id]["inputs"]["image"] = in_name
    if clahe_id:
        prompt[clahe_id]["inputs"]["clip_limit"] = float(clahe)
    if unsharp_id:
        prompt[unsharp_id]["inputs"]["amount"] = float(unsharp)
    if scale_id:
        prompt[scale_id]["inputs"]["largest_size"] = int(max_side)
        prompt[scale_id]["inputs"]["upscale_method"] = "lanczos"
    if load_sam_id:
        prompt[load_sam_id]["inputs"]["checkpoint"] = checkpoint
        prompt[load_sam_id]["inputs"]["precision"] = "auto"
        prompt[load_sam_id]["inputs"]["compile"] = False

    # Only patch keys accepted by the live node schema (ui_to_api already filtered).
    # ByObject: one object per line (prompts list); synonyms already use '|' inside a line.
    # Legacy SAM3TiledCount: newlines/commas = merged phrases (combined count).
    tin = prompt[tiled_id]["inputs"]
    patch = {
        "text_prompts": "\n".join(prompts),
        "confidence_threshold": float(confidence),
        "auto_grid": bool(auto_grid),
        "grid_x": int(grid_x),
        "grid_y": int(grid_y),
        "tile_overlap": float(tile_overlap),
        "nms_iou": 0.0 if nms_iou is None else float(nms_iou),
        "nms_mode": str(nms_mode),
        "shape_filter": bool(shape_filter),
        "max_aspect": float(max_aspect),
        "min_extent": float(min_extent),
        "min_area": int(min_area),
        "max_area": int(max_area),
        "min_score": float(min_score),
        "max_side": 0,  # scaling already done upstream in the workflow
        "max_detections": -1,
        "centroid_dedup_px": float(centroid_dedup_px),
    }
    if not by_object:
        patch["label"] = label
    for key, val in patch.items():
        if key in tin:
            tin[key] = val

    prompt[save_id]["inputs"]["filename_prefix"] = f"{tmp_rel}/count"
    if json_id:
        jin = prompt[json_id]["inputs"]
        if "filename_prefix" in jin:
            jin["filename_prefix"] = f"{tmp_rel}/count"
    print(
        f"  shared workflow {wf_path.name} → {tiled_class} "
        f"auto_grid={auto_grid} thr={confidence} clahe={clahe} unsharp={unsharp} "
        f"objects={len(prompts)} centroid_dedup_px={centroid_dedup_px} "
        f"(centroid_dedup wired={'centroid_dedup_px' in tin})",
        flush=True,
    )

    try:
        res = run_prompt(prompt, timeout=timeout)
        hist_out = (res.get("history") or {}).get("outputs") or {}

        # Overlay PNG from SaveImage
        overlay_src: Path | None = None
        for node_out in hist_out.values():
            for img in node_out.get("images") or []:
                sub = img.get("subfolder") or ""
                p = (
                    comfy_output / sub / img["filename"]
                    if sub
                    else comfy_output / img["filename"]
                )
                if p.is_file():
                    overlay_src = p
                    break
            if overlay_src is not None:
                break
        if overlay_src is None:
            hits = sorted(tmp_dir.glob("count*.png"))
            overlay_src = hits[0] if hits else None
        if overlay_src is None or not overlay_src.is_file():
            raise RuntimeError(
                f"{tiled_class} workflow produced no SaveImage output"
            )

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(overlay_src, out_path)

        count_n = None
        summary = None
        boxes_json = "[]"
        scores_json = "[]"
        counts_payload = None
        ui_text = ""
        tiled_out = hist_out.get(str(tiled_id)) or hist_out.get(tiled_id) or {}
        if tiled_out.get("text"):
            ui_text = str(tiled_out["text"][0])
        for key in ("count", "total", "INT", "int"):
            vals = tiled_out.get(key) or []
            if vals and count_n is None:
                try:
                    count_n = int(vals[0])
                except (TypeError, ValueError):
                    pass
        if tiled_out.get("boxes"):
            boxes_json = str(tiled_out["boxes"][0])
        if tiled_out.get("scores"):
            scores_json = str(tiled_out["scores"][0])
        # ByObject may expose counts STRING on the node ui
        for key in ("counts", "STRING"):
            vals = tiled_out.get(key) or []
            if vals and counts_payload is None:
                try:
                    parsed = json.loads(str(vals[0]))
                    if isinstance(parsed, dict) and "objects" in parsed:
                        counts_payload = parsed
                        break
                except (TypeError, ValueError):
                    pass

        if not ui_text:
            for node_out in hist_out.values():
                vals = node_out.get("text") or []
                if vals and ":" in str(vals[0]):
                    ui_text = str(vals[0])
                    break

        if ui_text:
            # e.g. "circular metal end: 118  (raw=...)" or "a: 12 | b: 5  (objects=...)"
            head = ui_text.split("  (", 1)[0].strip()
            summary = head
            if count_n is None and "|" not in head:
                try:
                    count_n = int(head.rsplit(":", 1)[-1].strip())
                except ValueError:
                    pass

        count_json_path = None
        if json_id:
            hits = sorted(tmp_dir.glob("count*.json"))
            src_json = hits[0] if hits else None
            if src_json and src_json.is_file():
                dest_json = out_path.parent / "count.json"
                shutil.copy2(src_json, dest_json)
                try:
                    payload = json.loads(dest_json.read_text(encoding="utf-8"))
                    if count_n is None and "count" in payload:
                        count_n = int(payload["count"])
                    if count_n is None and "total" in payload:
                        count_n = int(payload["total"])
                    if not summary and payload.get("summary"):
                        summary = str(payload["summary"])
                    if counts_payload is None and isinstance(payload.get("objects"), list):
                        counts_payload = {
                            "total": payload.get("total", payload.get("count")),
                            "objects": payload["objects"],
                        }
                except (OSError, ValueError, TypeError, KeyError):
                    pass
                count_json_path = dest_json

        if count_n is None:
            count_n = 0
            summary = summary or f"{label}: 0"

        per_object = None
        if counts_payload and isinstance(counts_payload.get("objects"), list):
            per_object = counts_payload["objects"]

        return {
            "n_masks": int(count_n),
            "count": int(count_n),
            "total": int(count_n),
            "summary": summary or f"{label}: {count_n}",
            "per_object": per_object,
            "objects": per_object,
            "overlay": str(out_path),
            "count_json": str(count_json_path) if count_json_path else None,
            "prompt": prompts[0],
            "prompts": prompts,
            "label": label,
            "confidence": confidence,
            "max_side": max_side,
            "checkpoint": checkpoint,
            "tile_grid": f"{grid_x}x{grid_y}",
            "tile_overlap": tile_overlap,
            "n_tiles": None,
            "n_calls": None,
            "n_raw_dets": None,
            "n_shape_rejected": None,
            "n_nms_merged": None,
            "shape_filter": shape_filter,
            "max_aspect": max_aspect,
            "min_extent": min_extent,
            "min_area": min_area,
            "max_area": max_area,
            "nms_iou": nms_iou,
            "nms_mode": nms_mode,
            "auto_grid": auto_grid,
            "centroid_dedup_px": float(centroid_dedup_px),
            "grid_reason": ui_text or f"via_shared_{tiled_class}",
            "median_end_px": None,
            "clahe": float(clahe),
            "unsharp": float(unsharp),
            "workflow": str(wf_path),
            "boxes": boxes_json,
            "scores": scores_json,
            "total_s": res.get("total_s"),
        }
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def run_count_two_stage(
    image_path: Path,
    *,
    prompts: list[str],
    confidence: float,
    out_path: Path,
    comfy_input: Path,
    comfy_output: Path,
    run_prompt,
    ui_to_api,
    object_info: dict,
    label: str | None = None,
    roi_prompt: str | None = None,
    roi_confidence: float = 0.15,
    roi_pad_frac: float = 0.12,
    min_score: float = 0.0,
    max_side: int = 2048,
    checkpoint: str = "sam3.safetensors",
    tile_grid: str = "4x4",
    tile_overlap: float = 0.3,
    nms_iou: float | None = None,
    nms_mode: str = "hybrid",
    timeout: int = 900,
    shape_filter: bool = True,
    max_aspect: float = 5.0,
    min_extent: float = 0.25,
    min_area: int = 0,
    max_area: int = 0,
    auto_grid: bool = False,
    centroid_dedup_px: float = 8.0,
    workflow: Path | None = None,
) -> dict:
    """Count via shared ``sam3_count_twostage`` (ROI crop → SAM3TiledCount)."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    prompts = [p.strip() for p in prompts if p and p.strip()]
    if not prompts:
        raise ValueError("prompts must be non-empty")
    roi_prompt = (roi_prompt or "").strip() or prompts[0]

    wf_path = Path(workflow) if workflow else DEFAULT_COUNT_TWOSTAGE_WORKFLOW
    if not wf_path.is_file():
        raise FileNotFoundError(
            f"shared two-stage workflow missing: {wf_path}\n"
            "Runtime SoT: /srv/vythios/shared/comfy/user/default/workflows/\n"
            "Check with: ./tools/synth_dataset/sync_workflows.sh status"
        )

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    comfy_input.mkdir(parents=True, exist_ok=True)

    in_name = image_path.name
    in_dest = comfy_input / in_name
    if not in_dest.is_file() or in_dest.stat().st_size != image_path.stat().st_size:
        shutil.copy2(image_path, in_dest)

    label = (label or prompts[0] or "objects").strip()
    try:
        gx_s, gy_s = str(tile_grid).lower().split("x", 1)
        grid_x, grid_y = max(1, int(gx_s)), max(1, int(gy_s))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid --tile-grid {tile_grid!r}") from exc

    drop = {"Note", "MarkdownNote"}
    if "SaveCountJSON" not in object_info:
        drop.add("SaveCountJSON")
    if "SAM3TwoStageCount" not in object_info:
        raise RuntimeError(
            "ComfyUI missing SAM3TwoStageCount — reload ComfyUI-SynthYOLO "
            "(manager reboot / compose recreate)"
        )

    wf = _strip_ui_nodes(json.loads(wf_path.read_text(encoding="utf-8")), drop)
    prompt = ui_to_api(wf, object_info)

    load_id = _find_first(prompt, "LoadImage")
    two_id = _find_first(prompt, "SAM3TwoStageCount")
    load_sam_id = _find_first(prompt, "LoadSAM3Model")
    json_id = _find_first(prompt, "SaveCountJSON")
    save_ids = [
        nid for nid, n in prompt.items() if n.get("class_type") == "SaveImage"
    ]
    if not load_id or not two_id or not save_ids:
        raise RuntimeError(
            f"shared workflow {wf_path.name} missing LoadImage/SAM3TwoStageCount/SaveImage "
            f"(have={[n.get('class_type') for n in prompt.values()]})"
        )

    tmp_rel = f"synth_runs/_count_twostage_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = comfy_output / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prompt[load_id]["inputs"]["image"] = in_name
    if load_sam_id:
        prompt[load_sam_id]["inputs"]["checkpoint"] = checkpoint
        prompt[load_sam_id]["inputs"]["precision"] = "auto"
        prompt[load_sam_id]["inputs"]["compile"] = False

    tin = prompt[two_id]["inputs"]
    patch = {
        "roi_prompt": str(roi_prompt),
        "text_prompts": "\n".join(prompts),
        "confidence_threshold": float(confidence),
        "label": label,
        "roi_confidence": float(roi_confidence),
        "roi_pad_frac": float(roi_pad_frac),
        "roi_fallback_full": True,
        "auto_grid": bool(auto_grid),
        "grid_x": int(grid_x),
        "grid_y": int(grid_y),
        "tile_overlap": float(tile_overlap),
        "nms_iou": 0.0 if nms_iou is None else float(nms_iou),
        "nms_mode": str(nms_mode),
        "shape_filter": bool(shape_filter),
        "max_aspect": float(max_aspect),
        "min_extent": float(min_extent),
        "min_area": int(min_area),
        "max_area": int(max_area),
        "min_score": float(min_score),
        "max_side": int(max_side),
        "max_detections": -1,
        "centroid_dedup_px": float(centroid_dedup_px),
    }
    for key, val in patch.items():
        if key in tin:
            tin[key] = val

    # First SaveImage = crop count overlay; second = ROI preview (workflow order).
    prompt[save_ids[0]]["inputs"]["filename_prefix"] = f"{tmp_rel}/count"
    if len(save_ids) > 1:
        prompt[save_ids[1]]["inputs"]["filename_prefix"] = f"{tmp_rel}/roi"
    if json_id and "filename_prefix" in prompt[json_id]["inputs"]:
        prompt[json_id]["inputs"]["filename_prefix"] = f"{tmp_rel}/count"

    print(
        f"  shared workflow {wf_path.name} → SAM3TwoStageCount "
        f"roi_prompt={roi_prompt!r} grid={grid_x}x{grid_y} max_side={max_side}",
        flush=True,
    )

    try:
        res = run_prompt(prompt, timeout=timeout)
        hist_out = (res.get("history") or {}).get("outputs") or {}

        overlay_src = None
        roi_src = None
        for node_out in hist_out.values():
            for img in node_out.get("images") or []:
                sub = img.get("subfolder") or ""
                p = (
                    comfy_output / sub / img["filename"]
                    if sub
                    else comfy_output / img["filename"]
                )
                if not p.is_file():
                    continue
                name = img["filename"]
                if "roi" in name.lower() and roi_src is None:
                    roi_src = p
                elif overlay_src is None:
                    overlay_src = p
        if overlay_src is None:
            hits = sorted(tmp_dir.glob("count*.png"))
            overlay_src = hits[0] if hits else None
        if overlay_src is None or not overlay_src.is_file():
            raise RuntimeError("two-stage workflow produced no count SaveImage")

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(overlay_src, out_path)
        roi_path = None
        if roi_src and roi_src.is_file():
            roi_path = out_path.parent / "roi_preview.png"
            shutil.copy2(roi_src, roi_path)
        elif sorted(tmp_dir.glob("roi*.png")):
            roi_path = out_path.parent / "roi_preview.png"
            shutil.copy2(sorted(tmp_dir.glob("roi*.png"))[0], roi_path)

        count_n = None
        summary = None
        ui_text = ""
        two_out = hist_out.get(str(two_id)) or hist_out.get(two_id) or {}
        if two_out.get("text"):
            ui_text = str(two_out["text"][0])
        if ui_text:
            # "label: N  [roi=...]"
            head = ui_text.split("  [", 1)[0].split("  (", 1)[0].strip()
            summary = ui_text
            try:
                count_n = int(head.rsplit(":", 1)[-1].strip())
            except ValueError:
                pass

        if json_id:
            hits = sorted(tmp_dir.glob("count*.json"))
            if hits:
                dest_json = out_path.parent / "count.json"
                shutil.copy2(hits[0], dest_json)
                try:
                    payload = json.loads(dest_json.read_text(encoding="utf-8"))
                    if count_n is None and "count" in payload:
                        count_n = int(payload["count"])
                    if not summary and payload.get("summary"):
                        summary = str(payload["summary"])
                except (OSError, ValueError, TypeError, KeyError):
                    pass

        if count_n is None:
            count_n = 0
            summary = summary or f"{label}: 0"

        return {
            "n_masks": int(count_n),
            "summary": summary or f"{label}: {count_n}",
            "overlay": str(out_path),
            "roi_preview": str(roi_path) if roi_path else None,
            "prompt": prompts[0],
            "prompts": prompts,
            "roi_prompt": roi_prompt,
            "label": label,
            "confidence": confidence,
            "max_side": max_side,
            "checkpoint": checkpoint,
            "tile_grid": f"{grid_x}x{grid_y}",
            "tile_overlap": tile_overlap,
            "auto_grid": auto_grid,
            "centroid_dedup_px": float(centroid_dedup_px),
            "grid_reason": ui_text or "via_shared_sam3_count_twostage",
            "two_stage": True,
            "workflow": str(wf_path),
            "total_s": res.get("total_s"),
        }
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)
