#!/usr/bin/env python3
"""Smoke pipeline for ComfyUI SAM3 staging (YOLO → COCO + viz) + Isaac render hook.

Modes:
  coco          — 1 image → N Qwen multiangle views → SAM3 → YOLO → COCO
  label         — image(s) → SAM3 only → YOLO → COCO (+ visualizations)
  masks         — image(s) → SAM3 masks overlay only (no YOLO/COCO)
  render        — Isaac NGC smoke (docker) → COCO under ISAAC_DATA_ROOT
  validate      — integrity-check a COCO instances.json
  audit         — class × bbox-size coverage gaps via synth_annotations (staging only)
  compare-audit — dry-union train + staging; gate deltas (never writes train/raw)
  balance       — audit → plan → dry-run (default) or execute staging loop (never promote)

Uses ComfyUI-SAM3-DGX-Spark (SAM3Grounding + SaveYOLOLabels).
Staging only under:
  /srv/vythios/shared/comfy/output/synth_runs/<run_id>/
Isaac runs under:
  $ISAAC_DATA_ROOT/output/runs/<run_id>/  (default /srv/vythios/shared/isaac)

Runtime workflows (always):
  /srv/vythios/shared/comfy/user/default/workflows/
Edit / load / test only from shared (not stored in this git repo).
  ./tools/synth_dataset/sync_workflows.sh status

Does NOT merge into the source train split.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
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

from lib.comfy_load import resolve_load_image_name  # noqa: E402
from lib.synonyms import load_bridge_packs, parse_bridges_arg  # noqa: E402
from lib.yolo_to_coco_staging import export_staging_coco  # noqa: E402
from sam3_annotate_comfy import (  # noqa: E402
    annotate_images_comfy,
    run_masks_overlay,
)

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
wf_smoke.BASE = BASE

# Runtime workflows: always shared Comfy userdata (not git / working tree).
COMFY_WORKFLOWS = Path("/srv/vythios/shared/comfy/user/default/workflows")
DEFAULT_WORKFLOW = COMFY_WORKFLOWS / "multiangle_qwen_edit_2511.json"
DEFAULT_SAM3_WORKFLOW = COMFY_WORKFLOWS / "sam3_label.json"
# Named ontology recipes (pass explicitly via --source-coco; no silent default).
ONTOLOGY_PPE = HERE / "ontologies" / "construction_ppe.json"
ONTOLOGY_REBAR = HERE / "ontologies" / "construction_rebar.json"
DEFAULT_OUT_ROOT = Path("/srv/vythios/shared/comfy/output/synth_runs")
DEFAULT_INPUT_DIR = Path("/srv/vythios/shared/comfy/input")
DEFAULT_ANGLES = "0,72,144,216,288"
DEFAULT_ISAAC_DATA_ROOT = Path(
    os.environ.get("ISAAC_DATA_ROOT", "/srv/vythios/shared/isaac")
)
ISAAC_SMOKE_SH = Path(
    "/srv/vythios/shared/projects/gomez/isaac/scripts/run_smoke.sh"
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def require_sam3_nodes(*, need_yolo: bool = True) -> dict:
    info = wf_smoke.api("/object_info")
    required = ["LoadSAM3Model", "SAM3Grounding"]
    if need_yolo:
        required.append("SaveYOLOLabels")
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


def ensure_input_image(
    src: Path,
    input_dir: Path,
    *,
    comfy_output: Path | None = None,
    stage_subdir: str = "seeds",
) -> str:
    """Resolve a LoadImage name; stage external files under ``input/seeds/``.

    Prefer ``<rel> [output]`` when ``src`` already lives under Comfy output
    (e.g. ``synth_runs/<id>/images/``). Does not dump angle views into flat
    ``input/``.
    """
    out = Path(comfy_output) if comfy_output is not None else Path(input_dir).parent / "output"
    name = resolve_load_image_name(
        src,
        comfy_input=Path(input_dir),
        comfy_output=out,
        stage_subdir=stage_subdir,
    )
    log(f"LoadImage ← {name}")
    return name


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


def _read_image_list(path: Path) -> list[Path]:
    """Read a seed-image list (Lightly whitelist format): one path per line.

    Blank lines and ``#`` comments are ignored; duplicates are dropped while
    preserving order. Unlike ``generate_curated.py`` there is no split
    filtering -- every path is treated as a Qwen seed regardless of
    train/valid/test.
    """
    seeds: list[Path] = []
    seen: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key = str(Path(line))
        if key in seen:
            continue
        seen.add(key)
        seeds.append(Path(line))
    return seeds


def _seed_run_id(base_run_id: str, idx: int, seed: Path) -> str:
    """Unique run id per seed so batch runs never share a synth_runs dir."""
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", seed.stem)[:40]
    return f"{base_run_id}_{idx:03d}_{stem}"


def _label_policy_from_args(args: argparse.Namespace, *, using_classes: bool):
    """Resolve bridges / identity / absence for annotate (object-agnostic defaults)."""
    bridge_paths = parse_bridges_arg(getattr(args, "bridges", None))
    pack = load_bridge_packs(bridge_paths)
    allow_identity = True
    complete_absence = bool(getattr(args, "complete_absence", False))
    if using_classes:
        complete_absence = False
    if getattr(args, "no_complete_absence", False):
        complete_absence = False
    if complete_absence and not pack.absence.ensure_person_for and not pack.absence.infer_absence:
        raise SystemExit(
            "--complete-absence requires a bridge pack with absence_rules "
            "(e.g. --bridges ppe --complete-absence)"
        )
    return pack, allow_identity, complete_absence


def cmd_coco(args: argparse.Namespace) -> int:
    if not getattr(args, "source_coco", None):
        raise SystemExit(
            "coco requires --source-coco PATH "
            f"(recipes: {ONTOLOGY_PPE.name}, {ONTOLOGY_REBAR.name})"
        )
    source_coco = json.loads(Path(args.source_coco).read_text(encoding="utf-8"))
    pack, allow_identity, complete_absence = _label_policy_from_args(
        args, using_classes=False
    )
    args._bridge_pack = pack
    args._allow_identity = allow_identity
    args._complete_absence = complete_absence

    image_list = getattr(args, "image_list", None)
    if image_list:
        seeds = _read_image_list(Path(image_list))
        if not seeds:
            raise SystemExit(f"--image-list has no usable paths: {image_list}")
        missing = [s for s in seeds if not s.is_file()]
        if missing:
            raise SystemExit(
                f"--image-list references {len(missing)} missing image(s); "
                f"first missing: {missing[0]}"
            )
        info = require_sam3_nodes()
        base_run_id = args.run_id or datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )
        rc = 0
        for idx, seed in enumerate(seeds):
            run_id = _seed_run_id(base_run_id, idx, seed)
            log(f"=== seed {idx + 1}/{len(seeds)}: {seed} (run_id={run_id}) ===")
            try:
                _run_coco_one(args, seed, run_id, source_coco, info)
            except SystemExit as exc:
                log(f"  seed skipped: {exc}")
                rc = 1
        return rc

    src_image = Path(args.image) if args.image else None
    if src_image is None or not src_image.is_file():
        raise SystemExit(
            "coco requires --image PATH or --image-list FILE "
            "(no silent default seed image)"
        )
    info = require_sam3_nodes()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return _run_coco_one(args, src_image, run_id, source_coco, info)


def _run_coco_one(
    args: argparse.Namespace,
    src_image: Path,
    run_id: str,
    source_coco: dict,
    info,
) -> int:
    run_dir = Path(args.out_root) / run_id
    images_dir = run_dir / "images"
    yolo_dir = run_dir / "yolo"
    coco_dir = run_dir / "coco"
    images_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "mode": "coco",
                "source": "qwen_augmented",
                "source_image": str(src_image),
                "source_coco": str(args.source_coco),
                "bridges": [
                    str(p)
                    for p in getattr(getattr(args, "_bridge_pack", None), "sources", [])
                    or []
                ],
                "complete_absence": bool(getattr(args, "_complete_absence", False)),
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

    input_name = ensure_input_image(
        src_image, Path(args.comfy_input), comfy_output=Path(args.comfy_output)
    )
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
        allow_identity=getattr(args, "_allow_identity", True),
        complete_absence=getattr(args, "_complete_absence", False),
        bridge_pack=getattr(args, "_bridge_pack", None),
    )

    finish_coco_export(
        run_dir=run_dir,
        source_coco=source_coco,
        yolo_dir=yolo_dir,
        coco_dir=coco_dir,
        n_images=len(generated),
        meta_extra={
            "n_generated": len(generated),
            "source": "qwen_augmented",
        },
    )
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    """SAM3-only path: image(s) → YOLO → COCO + box visualizations."""
    images = [Path(p) for p in args.image]
    for p in images:
        if not p.is_file():
            raise SystemExit(f"image not found: {p}")

    classes = parse_classes(args.classes)
    source_coco_path = getattr(args, "source_coco", None)
    if classes:
        source_coco = ontology_from_classes(classes)
        using_classes = True
        source_desc = f"classes={classes}"
    elif source_coco_path:
        source_coco = json.loads(Path(source_coco_path).read_text(encoding="utf-8"))
        using_classes = False
        source_desc = str(source_coco_path)
    else:
        raise SystemExit(
            "label requires --classes (e.g. --classes 'widget,bolt') "
            "or --source-coco PATH (ontology JSON)"
        )
    pack, allow_identity, complete_absence = _label_policy_from_args(
        args, using_classes=using_classes
    )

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
        # Label loads via [output] from run images/; no flat input/ copy.

    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "mode": "label",
                "source": getattr(args, "source", None) or "real",
                "source_images": [str(p) for p in images],
                "source_coco": source_desc,
                "classes": classes or None,
                "bridges": [str(p) for p in pack.sources],
                "complete_absence": complete_absence,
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
        bridge_pack=pack,
    )

    finish_coco_export(
        run_dir=run_dir,
        source_coco=source_coco,
        yolo_dir=yolo_dir,
        coco_dir=coco_dir,
        n_images=len(staged),
        meta_extra={
            "source": getattr(args, "source", None) or "real",
            "bridges": [str(p) for p in pack.sources],
            "complete_absence": complete_absence,
        },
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
        raise SystemExit("--prompt is required (open-vocab; no silent default)")

    require_sam3_nodes(need_yolo=False)

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for src in images:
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



def cmd_render(args: argparse.Namespace) -> int:
    """Run Isaac NGC smoke script → COCO under ISAAC_DATA_ROOT."""
    smoke = Path(args.smoke_script)
    if not smoke.is_file():
        raise SystemExit(f"Isaac smoke script not found: {smoke}")
    env = os.environ.copy()
    env["ISAAC_DATA_ROOT"] = str(args.isaac_data_root)
    n = int(args.num_objects)
    env["NUM_OBJECTS"] = str(n)
    # Legacy env still read by some Isaac smoke scripts.
    env["NUM_REBARS"] = str(n)
    category = (getattr(args, "category", None) or "").strip()
    if not category:
        raise SystemExit(
            "render requires --category NAME (object-agnostic; no silent default)"
        )
    env["CATEGORY"] = category
    env["SEED"] = str(args.seed)
    if args.run_id:
        env["RUN_ID"] = args.run_id
    log(
        f"isaac render via {smoke} "
        f"(NUM_OBJECTS={n} CATEGORY={env['CATEGORY']})"
    )
    proc = subprocess.run(["bash", str(smoke)], env=env, check=False)
    if proc.returncode == 77:
        log(
            "Docker permission blocked. Ask admin: sudo usermod -aG docker $USER "
            "(then re-login)."
        )
    return proc.returncode




def cmd_balance(args: argparse.Namespace) -> int:
    """Audit → plan_balance → dry-run manifest (default) or execute staging loop.

    Never promotes/merges into train. Default is --dry-run (no GPU).
    """
    sa_src = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
    if str(sa_src) not in sys.path:
        sys.path.insert(0, str(sa_src))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))

    try:
        from synth_annotations.audit import audit_path
    except ImportError as exc:
        log(f"FAIL: cannot import synth_annotations.audit: {exc}")
        return 1
    try:
        from plan_balance import plan_balance
    except ImportError as exc:
        log(f"FAIL: cannot import plan_balance: {exc}")
        return 1

    execute = bool(getattr(args, "execute", False))
    dry_run = not execute
    max_iter = int(getattr(args, "max_iteraciones", 3) or 3)
    out_root = Path(getattr(args, "out_root", None) or DEFAULT_OUT_ROOT)
    run_id = args.run_id or f"balance_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    usd_available = {"brick": "brick_standard"}
    if getattr(args, "usd", None):
        # format: class=asset_id,class2=asset2
        for part in str(args.usd).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
                usd_available[k.strip()] = v.strip()
            else:
                usd_available[part] = f"{part}_standard"

    seed_images_available: set[str] = set()
    if getattr(args, "seed_classes", None):
        seed_images_available = {s.strip() for s in str(args.seed_classes).split(",") if s.strip()}

    iterations = []
    verdict = "FAIL"
    plan = None
    report = None

    for i in range(1, max_iter + 1):
        try:
            report = audit_path(
                Path(args.path),
                coco_size_threshold=args.coco_size_threshold,
                rel_size_threshold=args.rel_size_threshold,
                class_balance_ratio=getattr(args, "class_balance_ratio", 0.5),
                **_balance_kw(args),
            )
        except Exception as exc:  # noqa: BLE001
            log(f"FAIL: audit error on iter {i}: {exc}")
            return 1

        plan = plan_balance(
            report,
            usd_available=usd_available,
            seed_images_available=seed_images_available,
            dry_run=dry_run,
        )
        iter_rec = {
            "iteracion": i,
            "audit": report,
            "plan": plan,
            "executed": False,
        }
        iterations.append(iter_rec)

        audit_path_out = run_dir / f"audit_iter{i}.json"
        plan_path_out = run_dir / f"plan_iter{i}.json"
        audit_path_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        plan_path_out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        log(f"iter {i}: wrote {audit_path_out} and {plan_path_out}")

        verdict = report.get("verdict") or "FAIL"
        if verdict == "PASS":
            log(f"iter {i}: PASS — stopping")
            break

        if dry_run:
            log(f"iter {i}: dry-run — not calling GPU/Comfy/Isaac; circuit stop after plan")
            break

        # --execute: staging hooks only; do not promote. GPU engines left as structured stubs
        # to avoid Comfy+Isaac mutex collisions from this CLI without explicit ops.
        log(
            f"iter {i}: --execute requested but generation engines are not auto-launched "
            f"from balance yet; wrote plan for manual/engine follow-up. Stopping to avoid "
            f"unsupervised GPU."
        )
        iter_rec["executed"] = False
        iter_rec["execute_note"] = (
            "Plan written; auto GPU generation not invoked from balance "
            "(use Isaac/Comfy CLIs per action). Never promote."
        )
        break

    manifest = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "mode": "balance",
        "dry_run": dry_run,
        "execute": execute,
        "max_iteraciones": max_iter,
        "source_coco": str(args.source_coco),
        "path": str(args.path),
        "merge_train": False,
        "promote": False,
        "verdict": verdict,
        "iterations": iterations,
        "final_plan": plan,
        "final_audit": report,
    }
    man_path = run_dir / "balance_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"wrote manifest {man_path}")
    print(json.dumps(manifest, indent=2))
    return 0


def _add_balance_flags(parser: argparse.ArgumentParser) -> None:
    sa_src = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
    if str(sa_src) not in sys.path:
        sys.path.insert(0, str(sa_src))
    from synth_annotations.balance import add_balance_argparse

    add_balance_argparse(parser)


def _balance_kw(args: argparse.Namespace) -> dict:
    sa_src = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
    if str(sa_src) not in sys.path:
        sys.path.insert(0, str(sa_src))
    from synth_annotations.balance import balance_kwargs_from_ns

    return balance_kwargs_from_ns(args)


def cmd_audit(args: argparse.Namespace) -> int:
    """Class × bbox-size audit via synth_annotations (no GPU)."""
    from workspace_paths import assert_not_shared_datasets

    sa_src = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
    if str(sa_src) not in sys.path:
        sys.path.insert(0, str(sa_src))
    try:
        from synth_annotations.audit import audit_path, format_distribution_table
    except ImportError as exc:
        log(f"FAIL: cannot import synth_annotations.audit: {exc}")
        return 1
    try:
        assert_not_shared_datasets(args.path, what="path")
        report = audit_path(
            Path(args.path),
            coco_size_threshold=args.coco_size_threshold,
            rel_size_threshold=args.rel_size_threshold,
            class_balance_ratio=getattr(args, "class_balance_ratio", 0.5),
            **_balance_kw(args),
        )
    except Exception as exc:  # noqa: BLE001
        log(f"FAIL: audit error: {exc}")
        return 1
    print(format_distribution_table(report), file=sys.stderr)
    print(json.dumps(report, indent=2))
    return 0


def cmd_compare_audit(args: argparse.Namespace) -> int:
    """Dry-union train vs staging coco/; never writes train or raw/."""
    from workspace_paths import assert_not_shared_datasets

    sa_src = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
    if str(sa_src) not in sys.path:
        sys.path.insert(0, str(sa_src))
    try:
        from synth_annotations.compare_audit import compare_audit_paths
    except ImportError as exc:
        log(f"FAIL: cannot import synth_annotations.compare_audit: {exc}")
        return 1
    try:
        assert_not_shared_datasets(args.train, what="train")
        for i, p in enumerate(args.staging):
            assert_not_shared_datasets(p, what=f"staging[{i}]")
        if args.out is not None:
            assert_not_shared_datasets(args.out, what="--out")
        report = compare_audit_paths(
            Path(args.train),
            [Path(p) for p in args.staging],
            coco_size_threshold=args.coco_size_threshold,
            rel_size_threshold=args.rel_size_threshold,
            ignore_classes=args.ignore_class or None,
            targets=args.target or None,
            collateral_max=args.collateral_max,
            target_overshoot=args.target_overshoot,
            class_balance_ratio=getattr(args, "class_balance_ratio", 0.5),
            **_balance_kw(args),
        )
    except Exception as exc:  # noqa: BLE001
        log(f"FAIL: compare-audit error: {exc}")
        return 1
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report.get("ok") else 1


def cmd_validate(args: argparse.Namespace) -> int:
    from lib.coco_validate import validate_coco_file

    errs = validate_coco_file(Path(args.coco_json), images_dir=args.images_dir)
    if errs:
        for e in errs:
            log(f"FAIL: {e}")
        return 1
    log("validation OK")
    return 0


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
    p.add_argument(
        "--sam3-confidence",
        type=float,
        default=0.15,
        help="SAM3 confidence threshold (default 0.15; matches UI/presets)",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_coco = sub.add_parser("coco", help="Multiangle + SAM3 staging from a COCO seed image")
    p_coco.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Source image (copied into ComfyUI input if needed). Ignored when "
        "--image-list is given. Required unless --image-list is set.",
    )
    p_coco.add_argument(
        "--image-list",
        type=Path,
        default=None,
        help="Text file with one seed-image path per line (e.g. a Lightly "
        "whitelist export). Each path becomes a separate multiangle run with a "
        "unique run_id. Blank lines and '#' comments are ignored.",
    )
    p_coco.add_argument(
        "--source-coco",
        type=Path,
        required=True,
        help=(
            "Ontology/COCO JSON (required). Recipes under tools/synth_dataset/ontologies/ "
            f"(e.g. {ONTOLOGY_PPE.name}, {ONTOLOGY_REBAR.name})."
        ),
    )
    p_coco.add_argument(
        "--bridges",
        action="append",
        default=None,
        help=(
            "Optional bridge pack name/path (repeatable or comma-separated). "
            "Short names resolve under tools/synth_dataset/bridges/ "
            "(e.g. --bridges ppe). Without this, class names are used as SAM3 phrases "
            "(plus ontology aliases[] when present)."
        ),
    )
    p_coco.add_argument(
        "--complete-absence",
        action="store_true",
        help=(
            "Opt-in absence completion from the bridge pack's absence_rules "
            "(needed for negative labels SAM3 cannot detect, e.g. no-vest). "
            "Requires --bridges with absence_rules."
        ),
    )
    p_coco.add_argument(
        "--no-complete-absence",
        action="store_true",
        help=argparse.SUPPRESS,  # legacy no-op (absence is off by default)
    )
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
        help="Comma-separated open-vocab classes (e.g. 'widget,bolt'). "
        "Required unless --source-coco is set.",
    )
    p_label.add_argument(
        "--source-coco",
        type=Path,
        default=None,
        help="Ontology/COCO JSON (required unless --classes is set)",
    )
    p_label.add_argument(
        "--bridges",
        action="append",
        default=None,
        help=(
            "Optional bridge pack(s), same as coco --bridges "
            "(e.g. --bridges ppe for hard-hat phrasing + absence_rules)."
        ),
    )
    p_label.add_argument(
        "--complete-absence",
        action="store_true",
        help=(
            "Opt-in absence completion from bridge pack absence_rules "
            "(negative labels SAM3 cannot detect). Requires --bridges."
        ),
    )
    p_label.add_argument(
        "--source",
        default="real",
        choices=["real", "qwen_augmented", "isaac_synthetic"],
        help="Provenance tag written to run_meta.json",
    )
    p_label.add_argument(
        "--no-complete-absence",
        action="store_true",
        help=argparse.SUPPRESS,  # legacy; absence is off by default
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


    p_render = sub.add_parser(
        "render",
        help="Isaac NGC container smoke → COCO under ISAAC_DATA_ROOT",
    )
    p_render.add_argument(
        "--isaac-data-root",
        type=Path,
        default=DEFAULT_ISAAC_DATA_ROOT,
    )
    p_render.add_argument(
        "--smoke-script",
        type=Path,
        default=ISAAC_SMOKE_SH,
    )
    p_render.add_argument(
        "--num-objects",
        "--num-rebars",
        dest="num_objects",
        type=int,
        default=3,
        help="Instance count for Isaac smoke (1–50; --num-rebars is a legacy alias)",
    )
    p_render.add_argument(
        "--category",
        required=True,
        help="Ontology category written into scene/COCO (required; object-agnostic)",
    )
    p_render.add_argument("--seed", type=int, default=42)
    p_render.add_argument("--run-id", default=None)
    p_render.set_defaults(func=cmd_render)

    p_val = sub.add_parser("validate", help="Integrity-check a COCO instances.json")
    p_val.add_argument("coco_json", type=Path)
    p_val.add_argument("--images-dir", type=Path, default=None)
    p_val.set_defaults(func=cmd_validate)

    p_audit = sub.add_parser(
        "audit",
        help="Count class × bbox-size coverage; report gaps (staging only, no GPU)",
    )
    p_audit.add_argument(
        "path",
        type=Path,
        help="Roboflow dir, Isaac train dir, or COCO/_annotations.json",
    )
    p_audit.add_argument(
        "--coco-size-threshold",
        type=int,
        default=8,
        help="Min count per class×COCO-S/M/L bin (default: 8)",
    )
    p_audit.add_argument(
        "--rel-size-threshold",
        type=int,
        default=0,
        help="Min count per class×rel bin; 0 disables rel gaps (default: 0)",
    )
    p_audit.add_argument(
        "--class-balance-ratio",
        type=float,
        default=0.5,
        help="Presence floor vs median of variable classes (0 disables).",
    )
    _add_balance_flags(p_audit)
    p_audit.set_defaults(func=cmd_audit)

    p_cmp = sub.add_parser(
        "compare-audit",
        help="Dry-union train + staging COCO; gate coverage (never writes train/raw)",
    )
    p_cmp.add_argument("train", type=Path, help="Sandbox train split or annotations JSON")
    p_cmp.add_argument(
        "staging",
        nargs="+",
        type=Path,
        help="Staging coco/ under data/synth_runs (repeatable)",
    )
    p_cmp.add_argument(
        "--target",
        action="append",
        default=[],
        help="Target cell clase:S|M|L|all (repeatable). Default: coco_size + class_images gaps.",
    )
    p_cmp.add_argument("--coco-size-threshold", type=int, default=8)
    p_cmp.add_argument("--rel-size-threshold", type=int, default=0)
    p_cmp.add_argument("--ignore-class", action="append", default=[])
    p_cmp.add_argument("--collateral-max", type=int, default=8)
    p_cmp.add_argument(
        "--target-overshoot",
        type=int,
        default=32,
        help="Max boxes (or images for :all) in a target cell above the threshold (default 32). Negative disables.",
    )
    p_cmp.add_argument(
        "--class-balance-ratio",
        type=float,
        default=0.5,
        help="Presence floor vs median of variable classes (0 disables).",
    )
    _add_balance_flags(p_cmp)
    p_cmp.add_argument("--out", type=Path, default=None)
    p_cmp.set_defaults(func=cmd_compare_audit)

    p_bal = sub.add_parser(
        "balance",
        help="Audit → plan size gaps; dry-run by default (never promote)",
    )
    p_bal.add_argument(
        "path",
        type=Path,
        help="Dataset to audit (Roboflow/Isaac/COCO path)",
    )
    p_bal.add_argument(
        "--source-coco",
        type=Path,
        required=True,
        help="Ontology/COCO JSON (required)",
    )
    p_bal.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Write manifest+plan only; no GPU (default)",
    )
    p_bal.add_argument(
        "--execute",
        action="store_true",
        help="Attempt staging generation loop (still never promote)",
    )
    p_bal.add_argument("--max-iteraciones", type=int, default=3)
    p_bal.add_argument("--coco-size-threshold", type=int, default=8)
    p_bal.add_argument("--rel-size-threshold", type=int, default=0)
    p_bal.add_argument(
        "--class-balance-ratio",
        type=float,
        default=0.5,
        help="Presence floor vs median of variable classes (0 disables).",
    )
    _add_balance_flags(p_bal)
    p_bal.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p_bal.add_argument("--run-id", default=None)
    p_bal.add_argument(
        "--usd",
        default=None,
        help="Optional class=usd_id pairs (comma-separated). Default includes brick=brick_standard",
    )
    p_bal.add_argument(
        "--seed-classes",
        default=None,
        help="Comma-separated classes with real seed images for Qwen appearance fills",
    )
    p_bal.set_defaults(func=cmd_balance)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
