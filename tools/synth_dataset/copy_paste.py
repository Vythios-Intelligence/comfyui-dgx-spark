#!/usr/bin/env python3
"""Fill rare-class image gaps by pasting real instance crops onto other train photos.

The paste rectangle is the new box (no SAM3). Staging only: writes under
data/synth_runs. Never writes train or datasets/raw/. Never reads shared/datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from workspace_paths import (  # noqa: E402
    SYNTH_RUNS_DIR,
    assert_not_shared_datasets,
    require_train_coco,
)

SA_SRC = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
if str(SA_SRC) not in sys.path:
    sys.path.insert(0, str(SA_SRC))

from synth_annotations.balance import is_ignored_class  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Copy-paste real COCO crops onto other train images to fill "
            "rare-class image gaps. Does not write train or datasets/raw."
        )
    )
    p.add_argument(
        "train",
        nargs="?",
        type=Path,
        default=None,
        help="Train split dir or annotations JSON under data/",
    )
    p.add_argument("--name", default=None, help="Sandbox dataset name")
    p.add_argument(
        "--target",
        action="append",
        default=[],
        help="clase:S|M|L|all (repeatable). Default: class_images gaps. Sources ranked S then M then L.",
    )
    p.add_argument(
        "--label-mode",
        choices=("scene", "pasted-only"),
        default="scene",
        help="scene=background boxes+paste (training-correct); pasted-only=new boxes only.",
    )
    p.add_argument(
        "--per-gap",
        type=int,
        default=None,
        help="Pastes per target cell (default: audit faltan, capped by --max-per-gap).",
    )
    p.add_argument("--max-per-gap", type=int, default=5)
    p.add_argument(
        "--grow-target",
        type=int,
        default=None,
        help=(
            "Paste until each target class has this many images (n_images). "
            "Ignores --max-per-gap. If no --target, uses variable classes below "
            "that count. For small-dump expansion; omit to fill audit faltan only."
        ),
    )
    p.add_argument(
        "--photometric",
        dest="photometric",
        action="store_true",
        default=True,
        help="CCTV photometric jitter after paste (default on; boxes unchanged).",
    )
    p.add_argument(
        "--no-photometric",
        dest="photometric",
        action="store_false",
        help="Disable photometric jitter.",
    )
    p.add_argument(
        "--class-balance-ratio",
        type=float,
        default=0.5,
        help="Presence floor vs median of variable classes (0 disables).",
    )
    from synth_annotations.balance import add_balance_argparse

    add_balance_argparse(p)
    p.add_argument("--ignore-class", action="append", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", type=Path, default=None, help="Default: data/synth_runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--visualize", action="store_true")
    return p.parse_args(argv)


def _image_path(images_dir: Path, file_name: str) -> Path | None:
    raw = Path(file_name)
    for cand in (images_dir / file_name, images_dir / raw.name):
        if cand.is_file():
            return cand
    return None


def _ann_area(ann: dict[str, Any]) -> float:
    if ann.get("area") is not None:
        try:
            return float(ann["area"])
        except (TypeError, ValueError):
            pass
    bbox = ann.get("bbox") or []
    if len(bbox) >= 4:
        return float(bbox[2]) * float(bbox[3])
    return 0.0


def _crop_box(im: Image.Image, bbox: list[float]) -> tuple[Image.Image, tuple[int, int]] | None:
    x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    x0 = max(0, int(round(x)))
    y0 = max(0, int(round(y)))
    x1 = min(im.width, int(round(x + w)))
    y1 = min(im.height, int(round(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop = im.crop((x0, y0, x1, y1))
    return crop, (crop.width, crop.height)


def _paste_xy_min_overlap(
    rng,
    dest_w: int,
    dest_h: int,
    cw: int,
    ch: int,
    dest_bboxes: list[tuple[float, float, float, float]],
    *,
    n_tries: int = 24,
) -> tuple[int, int] | None:
    from synth_annotations.balance import intersection_area

    if cw >= dest_w or ch >= dest_h:
        return None
    max_x = dest_w - cw
    max_y = dest_h - ch
    if max_x < 0 or max_y < 0:
        return None
    best: tuple[int, int] | None = None
    best_ov: float | None = None
    for _ in range(max(int(n_tries), 1)):
        x = int(rng.randint(0, max_x)) if max_x > 0 else 0
        y = int(rng.randint(0, max_y)) if max_y > 0 else 0
        pb = (float(x), float(y), float(cw), float(ch))
        ov = 0.0
        for db in dest_bboxes:
            ov += intersection_area(pb, db)
        if best is None or ov < best_ov:
            best = (x, y)
            best_ov = ov
            if ov <= 0:
                break
    return best


def _name_token(run_id: str) -> str:
    raw = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(run_id).strip())
    return (raw or "run")[:48]


def resolve_paste_targets(
    *,
    explicit: list[str],
    fill: list[dict[str, Any]],
    report: dict[str, Any],
    grow_target: int | None,
) -> list[tuple[str, str]]:
    """``--target`` or audit gaps; ``--grow-target`` also lists variable classes below N."""
    from synth_annotations.compare_audit import parse_target_cell

    if explicit:
        return [parse_target_cell(t) for t in explicit]
    parsed = [
        (str(g["clase"]), str(g["bin"]).upper())
        for g in fill
    ]
    if grow_target is None:
        return parsed
    seen = {(c.casefold(), b) for c, b in parsed}
    cov = report.get("coverage") or {}
    cb = report.get("class_balance") or {}
    variable = list(cb.get("variable") or [])
    n = max(int(grow_target), 1)
    for name in variable:
        have = int((cov.get(name) or {}).get("n_images") or 0)
        if have >= n:
            continue
        key = (name.casefold(), "ALL")
        if key in seen:
            continue
        parsed.append((name, "ALL"))
        seen.add(key)
    return parsed


def counts_per_target(
    parsed: list[tuple[str, str]],
    *,
    fill: list[dict[str, Any]],
    report: dict[str, Any],
    per_gap: int | None,
    max_per_gap: int,
    grow_target: int | None,
) -> list[int]:
    gap_by = {
        (str(g["clase"]).casefold(), str(g["bin"]).upper()): int(g.get("faltan") or 0)
        for g in fill
    }
    cov = report.get("coverage") or {}
    cap = max(int(max_per_gap), 1)
    n_per: list[int] = []
    for clase, bin_name in parsed:
        if grow_target is not None:
            have = int((cov.get(clase) or {}).get("n_images") or 0)
            n_per.append(max(0, int(grow_target) - have))
            continue
        if per_gap is not None:
            n_per.append(min(max(int(per_gap), 0), cap))
        else:
            faltan = gap_by.get((clase.casefold(), bin_name), 1)
            n_per.append(min(max(faltan, 1), cap))
    return n_per


def copy_paste_dataset(
    coco: dict[str, Any],
    images_dir: Path,
    *,
    targets: list[tuple[str, str]],
    n_per_target: list[int],
    label_mode: str,
    ignore_classes: list[str],
    rng,
    class_balance: dict[str, Any] | None = None,
    containment_frac: float | None = None,
    host_rate: float | None = None,
    mutex_rate: float | None = None,
    host_overlap_max: float | None = None,
    name_token: str | None = None,
    photometric: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (staging_coco, stats). Does not write files."""
    from synth_annotations.audit import classify_coco_size
    from synth_annotations.balance import (
        DEFAULT_CONTAINMENT_FRAC,
        DEFAULT_HOST_OVERLAP_MAX,
        DEFAULT_HOST_RATE,
        DEFAULT_MUTEX_RATE,
        apply_isolation_cut,
        bbox_tuple,
        clip_bbox,
        cluster_contained_in_host,
        dest_fit_scale,
        dest_is_strictly_larger,
        exempt_collateral_names,
        find_containing_host,
        host_isolation,
        scale_keeps_target_bin,
        spatial_graph,
        translate_bbox,
    )
    from synth_annotations.compare_audit import parse_target_cell

    containment_frac = (
        DEFAULT_CONTAINMENT_FRAC if containment_frac is None else float(containment_frac)
    )
    host_rate = DEFAULT_HOST_RATE if host_rate is None else float(host_rate)
    mutex_rate = DEFAULT_MUTEX_RATE if mutex_rate is None else float(mutex_rate)
    host_overlap_max = (
        DEFAULT_HOST_OVERLAP_MAX if host_overlap_max is None else float(host_overlap_max)
    )

    cats = {
        int(c["id"]): str(c.get("name", c["id"]))
        for c in (coco.get("categories") or [])
        if isinstance(c, dict) and "id" in c
    }
    name_to_cid = {n: i for i, n in cats.items()}
    images = {
        int(im["id"]): im
        for im in (coco.get("images") or [])
        if isinstance(im, dict) and "id" in im
    }
    anns_by_image: dict[int, list[dict[str, Any]]] = {i: [] for i in images}
    for ann in coco.get("annotations") or []:
        if not isinstance(ann, dict):
            continue
        iid = ann.get("image_id")
        if iid in anns_by_image:
            anns_by_image[int(iid)].append(ann)

    def class_of(ann: dict[str, Any]) -> str | None:
        return cats.get(int(ann.get("category_id")))

    parsed: list[tuple[str, str]] = []
    for t in targets:
        if isinstance(t, str):
            clase, bin_name = parse_target_cell(t)
        else:
            clase, bin_name = str(t[0]), str(t[1]).upper()
        for n in cats.values():
            if n.casefold() == clase.casefold():
                clase = n
                break
        parsed.append((clase, bin_name))

    target_classes = {c.casefold() for c, _ in parsed}
    graph = spatial_graph(
        coco,
        ignore_classes=ignore_classes,
        containment_frac=containment_frac,
        host_rate=host_rate,
        mutex_rate=mutex_rate,
    )
    hosted_by = graph.get("hosted_by") or {}
    cb = class_balance or {}
    exempt = exempt_collateral_names(cb, target_classes)

    def collateral_score(image_id: int) -> int:
        n = 0
        for ann in anns_by_image.get(image_id, []):
            name = class_of(ann)
            if name is None or is_ignored_class(name, ignore_classes):
                continue
            folded = name.casefold()
            if folded in target_classes or folded in exempt:
                continue
            n += 1
        return n

    def graph_box_for_ann(ann: dict[str, Any], clase: str, cid: int) -> dict[str, Any] | None:
        try:
            aid = int(ann.get("id") or 0)
            iid = int(ann["image_id"])
        except (TypeError, ValueError, KeyError):
            return None
        bb = bbox_tuple(ann.get("bbox"))
        for b in graph.get("_boxes") or []:
            if b["id"] == aid and b["image_id"] == iid:
                return b
        if bb is None:
            return None
        for b in graph.get("_boxes") or []:
            if b["image_id"] == iid and b["name"] == clase and b["bbox"] == bb:
                return b
        return {
            "id": aid,
            "image_id": iid,
            "name": clase,
            "category_id": cid,
            "bbox": bb,
            "area": bb[2] * bb[3],
        }

    def prepare_sources(clase: str, bin_name: str) -> list[dict[str, Any]]:
        cid = name_to_cid.get(clase)
        found: list[dict[str, Any]] = []
        skipped_no_host = 0
        if cid is None:
            return found
        host_name = hosted_by.get(clase)
        for ann in coco.get("annotations") or []:
            if not isinstance(ann, dict):
                continue
            if int(ann.get("category_id") or -1) != int(cid):
                continue
            size_bin = classify_coco_size(_ann_area(ann))
            if bin_name != "ALL" and size_bin != bin_name:
                continue
            im = images.get(int(ann["image_id"]))
            if im is None:
                continue
            path = _image_path(images_dir, str(im.get("file_name") or ""))
            if path is None:
                continue
            gbox = graph_box_for_ann(ann, clase, cid)
            if gbox is None:
                continue
            img_w = float(im.get("width") or 0)
            img_h = float(im.get("height") or 0)
            if host_name:
                host = find_containing_host(
                    gbox, graph, host_name, containment_frac=containment_frac
                )
                if host is None:
                    skipped_no_host += 1
                    continue
                iso = host_isolation(host, graph)
                cluster = cluster_contained_in_host(
                    host,
                    graph,
                    target_name=clase,
                    containment_frac=containment_frac,
                )
                crop_bb = clip_bbox(host["bbox"], img_w, img_h)
            else:
                iso = host_isolation(gbox, graph)
                cluster = [gbox]
                crop_bb = clip_bbox(gbox["bbox"], img_w, img_h)
            if crop_bb is None:
                continue
            found.append(
                {
                    "ann": ann,
                    "image": im,
                    "path": path,
                    "clase": clase,
                    "cid": cid,
                    "size_bin": size_bin,
                    "iso": iso,
                    "ann_id": int(ann.get("id") or 0),
                    "cluster": cluster,
                    "crop_bbox": crop_bb,
                    "target_bbox": gbox["bbox"],
                    "target_area": float(gbox["bbox"][2] * gbox["bbox"][3]),
                    "skipped_no_host": skipped_no_host,
                }
            )
        cut = apply_isolation_cut(found, host_overlap_max=host_overlap_max)
        if bin_name == "ALL" and cut:
            buckets: dict[str, list] = {"S": [], "M": [], "L": []}
            for item in cut:
                buckets.setdefault(item["size_bin"], []).append(item)
            ordered: list = []
            for b in ("S", "M", "L"):
                ordered.extend(buckets.get(b) or [])
            return ordered
        return cut

    instances: dict[tuple[str, str], list[dict[str, Any]]] = {}
    n_skipped_no_host = 0
    for clase, bin_name in parsed:
        srcs = prepare_sources(clase, bin_name)
        instances[(clase, bin_name)] = srcs
        if srcs:
            n_skipped_no_host += int(srcs[0].get("skipped_no_host") or 0)

    out_images: list[dict[str, Any]] = []
    out_anns: list[dict[str, Any]] = []
    pastes: list[dict[str, str]] = []
    next_im = 1
    next_ann = 1
    cells: list[dict[str, Any]] = []
    skipped = 0
    token = _name_token(name_token or "run")

    for (clase, bin_name), want in zip(parsed, n_per_target):
        srcs = instances.get((clase, bin_name)) or []
        cell = {
            "clase": clase,
            "bin": bin_name,
            "n_sources": len(srcs),
            "n_requested": int(want),
            "n_pasted": 0,
        }
        if not srcs or want <= 0:
            cells.append(cell)
            continue
        used_dests: set[int] = set()
        for k in range(int(want)):
            src = srcs[k % len(srcs)]
            placed = False
            crop_bb = src["crop_bbox"]
            cw, ch = float(crop_bb[2]), float(crop_bb[3])
            src_id = int(src["image"]["id"])
            dest_ids = [i for i in images if i != src_id or len(images) == 1]
            dest_ids.sort(
                key=lambda i: (
                    0
                    if dest_is_strictly_larger(
                        cw,
                        ch,
                        float(images[i].get("width") or 0),
                        float(images[i].get("height") or 0),
                    )
                    else 1,
                    collateral_score(i),
                    0 if i not in used_dests else 1,
                    rng.random(),
                    i,
                )
            )
            for dest_id in dest_ids:
                if int(dest_id) == src_id and len(images) > 1:
                    continue
                bg_im = images[dest_id]
                bg_path = _image_path(images_dir, str(bg_im.get("file_name") or ""))
                if bg_path is None:
                    skipped += 1
                    continue
                try:
                    dest = Image.open(bg_path).convert("RGB")
                    src_im = Image.open(src["path"]).convert("RGB")
                except OSError:
                    skipped += 1
                    continue
                cropped = _crop_box(src_im, list(crop_bb))
                if cropped is None:
                    skipped += 1
                    continue
                crop, (raw_cw, raw_ch) = cropped
                scale = dest_fit_scale(raw_cw, raw_ch, dest.width, dest.height)
                if scale is None:
                    skipped += 1
                    continue
                if not scale_keeps_target_bin(src["target_area"], bin_name, scale):
                    skipped += 1
                    continue
                new_w = max(2, int(round(raw_cw * scale)))
                new_h = max(2, int(round(raw_ch * scale)))
                if new_w >= dest.width or new_h >= dest.height:
                    skipped += 1
                    continue
                if (new_w, new_h) != (raw_cw, raw_ch):
                    crop = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
                dest_bboxes = []
                for old in anns_by_image.get(int(dest_id), []):
                    bb = bbox_tuple(old.get("bbox"))
                    if bb is not None:
                        dest_bboxes.append(bb)
                xy = _paste_xy_min_overlap(
                    rng, dest.width, dest.height, new_w, new_h, dest_bboxes
                )
                if xy is None:
                    skipped += 1
                    continue
                px, py = xy
                dest.paste(crop, (px, py))
                if photometric:
                    from lib.photometric import apply_photometric

                    dest = apply_photometric(dest, rng.randrange(1, 2**31 - 2))
                clase_slug = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in clase)
                file_name = f"paste_{token}_{next_im:04d}_{clase_slug}_{bin_name}.jpg"
                src_fn = Path(str(src["image"].get("file_name") or "")).name
                dest_fn = Path(str(bg_im.get("file_name") or "")).name
                out_images.append(
                    {
                        "id": next_im,
                        "file_name": file_name,
                        "width": dest.width,
                        "height": dest.height,
                        "synth_source": src_fn,
                        "synth_dest": dest_fn,
                        "photometric": bool(photometric),
                        "_pil": dest,
                    }
                )
                pastes.append(
                    {
                        "image": file_name,
                        "source": src_fn,
                        "dest": dest_fn,
                        "clase": clase,
                        "bin": bin_name,
                    }
                )
                if label_mode == "scene":
                    for old in anns_by_image.get(int(dest_id), []):
                        name = class_of(old)
                        if name is None or is_ignored_class(name, ignore_classes):
                            continue
                        na = deepcopy(old)
                        na.pop("segmentation", None)
                        na["id"] = next_ann
                        na["image_id"] = next_im
                        out_anns.append(na)
                        next_ann += 1
                for box in src["cluster"]:
                    nx, ny, nw, nh = translate_bbox(
                        box["bbox"],
                        origin_x=float(crop_bb[0]),
                        origin_y=float(crop_bb[1]),
                        scale=scale,
                        paste_x=float(px),
                        paste_y=float(py),
                    )
                    clipped = clip_bbox((nx, ny, nw, nh), dest.width, dest.height)
                    if clipped is None:
                        continue
                    cid = int(box.get("category_id") or name_to_cid.get(box["name"]) or 0)
                    if cid <= 0 and box["name"] not in name_to_cid:
                        continue
                    if box["name"] in name_to_cid:
                        cid = int(name_to_cid[box["name"]])
                    out_anns.append(
                        {
                            "id": next_ann,
                            "image_id": next_im,
                            "category_id": cid,
                            "bbox": [
                                float(clipped[0]),
                                float(clipped[1]),
                                float(clipped[2]),
                                float(clipped[3]),
                            ],
                            "area": float(clipped[2] * clipped[3]),
                            "iscrowd": 0,
                        }
                    )
                    next_ann += 1
                next_im += 1
                cell["n_pasted"] += 1
                used_dests.add(int(dest_id))
                placed = True
                break
            if not placed:
                skipped += 1
        cells.append(cell)

    staging = {
        "info": deepcopy(coco.get("info") or {}),
        "licenses": deepcopy(coco.get("licenses") or []),
        "categories": deepcopy(coco.get("categories") or []),
        "images": [{k: v for k, v in im.items() if k != "_pil"} for im in out_images],
        "annotations": out_anns,
    }
    stats = {
        "label_mode": label_mode,
        "n_images": len(out_images),
        "n_annotations": len(out_anns),
        "n_skipped": skipped,
        "n_skipped_no_host": n_skipped_no_host,
        "cells": cells,
        "pastes": pastes,
        "_pils": out_images,
    }
    return staging, stats


def write_staging(
    staging: dict[str, Any],
    stats: dict[str, Any],
    out_run: Path,
    *,
    visualize: bool,
) -> dict[str, Any]:
    images_dir = out_run / "images"
    coco_dir = out_run / "coco"
    images_dir.mkdir(parents=True, exist_ok=True)
    coco_dir.mkdir(parents=True, exist_ok=True)
    for im in stats.pop("_pils", []):
        pil = im.pop("_pil", None)
        if pil is None:
            continue
        name = str(im["file_name"])
        dest_coco = coco_dir / name
        dest_img = images_dir / name
        pil.save(dest_coco, quality=95)
        if dest_img.resolve() != dest_coco.resolve():
            pil.save(dest_img, quality=95)
    for im in staging.get("images") or []:
        im.pop("_pil", None)
    coco_path = coco_dir / "_annotations.coco.json"
    coco_path.write_text(json.dumps(staging, indent=2) + "\n", encoding="utf-8")
    from synth_annotations.validate import validate_coco

    errors = validate_coco(staging, images_dir=coco_dir, require_annotations=True)
    if errors:
        raise ValueError(
            "staging validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )
    if visualize and staging.get("images"):
        from lib.coco_visualize import visualize_coco_boxes

        visualize_coco_boxes(coco_dir)
    return {"coco": str(coco_path), "images_dir": str(images_dir), **stats}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.name:
            train_json = require_train_coco(args.name)
        elif args.train is not None:
            train_json = args.train
        else:
            print("ERROR: pass a train path or --name", file=sys.stderr)
            return 1
        train_json = assert_not_shared_datasets(train_json, what="train")
        if train_json.is_dir():
            images_dir = train_json
            json_path = train_json / "_annotations.coco.json"
            if not json_path.is_file():
                raise FileNotFoundError(f"missing {json_path}")
        else:
            json_path = train_json
            images_dir = train_json.parent
        assert_not_shared_datasets(images_dir, what="images")
        out_root = args.out_root or SYNTH_RUNS_DIR
        out_root = assert_not_shared_datasets(out_root, what="--out-root")

        from synth_annotations.audit import audit_path
        from synth_annotations.balance import balance_kwargs_from_ns
        from synth_annotations.compare_audit import fill_gaps

        bal = balance_kwargs_from_ns(args)
        report = audit_path(
            json_path,
            rel_size_threshold=0,
            class_balance_ratio=args.class_balance_ratio,
            ignore_classes=args.ignore_class or None,
            **bal,
        )
        fill = fill_gaps(report, ignore_classes=args.ignore_class)
        parsed = resolve_paste_targets(
            explicit=list(args.target or []),
            fill=fill,
            report=report,
            grow_target=args.grow_target,
        )
        if not parsed:
            print("ERROR: no targets (no --target, no fill gaps, no --grow-target)", file=sys.stderr)
            return 1
        n_per = counts_per_target(
            parsed,
            fill=fill,
            report=report,
            per_gap=args.per_gap,
            max_per_gap=int(args.max_per_gap),
            grow_target=args.grow_target,
        )
        if all(n <= 0 for n in n_per):
            print("ERROR: nothing to paste (already at --grow-target / zero per-gap)", file=sys.stderr)
            return 1

        coco = json.loads(json_path.read_text(encoding="utf-8"))
        import random

        run_id = args.run_id or datetime.now(timezone.utc).strftime("cpaste_%Y%m%d_%H%M%S")
        rng = random.Random(int(args.seed))
        staging, stats = copy_paste_dataset(
            coco,
            images_dir,
            targets=parsed,
            n_per_target=n_per,
            label_mode=args.label_mode,
            ignore_classes=args.ignore_class,
            rng=rng,
            class_balance=report.get("class_balance") or {},
            containment_frac=bal["containment_frac"],
            host_rate=bal["host_rate"],
            mutex_rate=bal["mutex_rate"],
            host_overlap_max=bal["host_overlap_max"],
            name_token=_name_token(run_id),
            photometric=bool(args.photometric),
        )
        out_run = out_root / run_id
        assert_not_shared_datasets(out_run, what="run")
        written = write_staging(staging, stats, out_run, visualize=args.visualize)
        summary = {
            "run_id": run_id,
            "out": str(out_run),
            "label_mode": args.label_mode,
            "targets": [f"{c}:{b}" for c, b in parsed],
            "n_per_target": n_per,
            "n_images": written["n_images"],
            "n_annotations": written["n_annotations"],
            "n_skipped": written["n_skipped"],
            "cells": written["cells"],
            "pastes": written.get("pastes") or [],
            "coco": written["coco"],
            "photometric": bool(args.photometric),
            "grow_target": args.grow_target,
            "merge_train": False,
        }
        man = out_run / "copy_paste_manifest.json"
        man.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if written["n_images"] > 0 else 1
    except (ValueError, FileNotFoundError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
