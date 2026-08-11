"""Export YOLO (detect or seg) staging dirs to Roboflow-style COCO.

Writes a standalone folder (images + ``_annotations.coco.json``) using the source
dataset ontology (categories / info / licenses). Does not touch train/.
Vendored into comfyui-dgx-spark (no OpenFabrik / cctv_look dependency).
"""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .coco_visualize import visualize_coco_boxes
from .seg_to_detect_yolo import _IMAGE_SUFFIXES, polygon_to_cxcywh

_SPLIT_NAMES = ("train", "val", "valid", "test")


def _read_classes(yolo_root: Path) -> list[str]:
    for candidate in (
        yolo_root / "classes.txt",
        yolo_root / "train" / "classes.txt",
    ):
        if candidate.is_file():
            return [
                ln.strip()
                for ln in candidate.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
    raise FileNotFoundError(f"missing classes.txt under {yolo_root}")


def _match_image(images_dir: Path, stem: str) -> Path | None:
    if not images_dir.is_dir():
        return None
    for candidate in images_dir.iterdir():
        if candidate.stem == stem and candidate.suffix.lower() in _IMAGE_SUFFIXES:
            return candidate
    return None


def collect_yolo_pairs(yolo_root: Path) -> list[tuple[Path, Path]]:
    """Collect (image, label) pairs from common YOLO layouts."""
    pairs: list[tuple[Path, Path]] = []
    seen_stems: set[str] = set()

    def _add_from(labels_dir: Path, images_dir: Path) -> None:
        if not labels_dir.is_dir() or not images_dir.is_dir():
            return
        for label_path in sorted(labels_dir.glob("*.txt")):
            if label_path.stem in seen_stems:
                continue
            img = _match_image(images_dir, label_path.stem)
            if img is None:
                print(f"warning: no image for {label_path}")
                continue
            pairs.append((img, label_path))
            seen_stems.add(label_path.stem)

    for split in _SPLIT_NAMES:
        _add_from(yolo_root / "labels" / split, yolo_root / "images" / split)

    _add_from(yolo_root / "labels", yolo_root / "images")

    for split in _SPLIT_NAMES:
        _add_from(yolo_root / split / "labels", yolo_root / split / "images")

    if not pairs:
        raise FileNotFoundError(f"no YOLO image/label pairs under {yolo_root}")
    return pairs


def _line_to_cxcywh(parts: list[str]) -> tuple[int, float, float, float, float] | None:
    try:
        cls_id = int(float(parts[0]))
        coords = [float(x) for x in parts[1:]]
    except (ValueError, IndexError):
        return None
    if len(coords) == 4:
        cx, cy, w, h = coords
    else:
        box = polygon_to_cxcywh(coords)
        if box is None:
            return None
        cx, cy, w, h = box
    if w <= 0.0 or h <= 0.0:
        return None
    return cls_id, cx, cy, w, h


def pairs_to_coco(
    pairs: list[tuple[Path, Path]],
    class_names: list[str],
    name_to_cat_id: dict[str, int],
    *,
    file_prefix: str,
    cat_id_to_supercategory: dict[int, str | None] | None = None,
    image_id_start: int = 1,
    ann_id_start: int = 1,
) -> tuple[list[dict], list[dict], list[tuple[Path, str]]]:
    """Convert pairs → COCO images/anns. Returns copy plan (src, out_file_name)."""
    images: list[dict] = []
    anns: list[dict] = []
    copies: list[tuple[Path, str]] = []
    image_id = image_id_start
    ann_id = ann_id_start
    cat_id_to_supercategory = cat_id_to_supercategory or {}

    for img_path, label_path in pairs:
        with Image.open(img_path) as im:
            width, height = im.size

        out_name = f"{file_prefix}{img_path.name}"
        images.append(
            {
                "id": image_id,
                "file_name": out_name,
                "height": height,
                "width": width,
                "license": None,
                "coco_url": None,
            }
        )
        copies.append((img_path, out_name))

        for line in label_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parsed = _line_to_cxcywh(line.split())
            if parsed is None:
                continue
            local_cls, cx, cy, w, h = parsed
            if local_cls < 0 or local_cls >= len(class_names):
                continue
            name = class_names[local_cls]
            if name not in name_to_cat_id:
                print(f"warning: class {name!r} not in source ontology; skip")
                continue
            bw = w * width
            bh = h * height
            x = (cx * width) - bw / 2.0
            y = (cy * height) - bh / 2.0
            x = max(0.0, min(x, width - 1.0))
            y = max(0.0, min(y, height - 1.0))
            bw = max(1.0, min(bw, width - x))
            bh = max(1.0, min(bh, height - y))
            cat_id = name_to_cat_id[name]
            ann: dict[str, Any] = {
                "id": ann_id,
                "image_id": image_id,
                "category_id": cat_id,
                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1),
                "iscrowd": 0,
            }
            sc = cat_id_to_supercategory.get(cat_id)
            if sc is not None:
                ann["supercategory"] = sc
            anns.append(ann)
            ann_id += 1
        image_id += 1

    return images, anns, copies


def export_staging_coco(
    source_coco: dict[str, Any],
    yolo_roots: Path | list[Path],
    out_dir: Path,
    *,
    synth_prefix: str = "synth_",
    require_class: list[str] | None = None,
    cctv_look: bool = False,
) -> dict[str, Any]:
    """Write Roboflow-style COCO staging dir from one or more YOLO roots.

    Layout matches dataset train/: images next to ``_annotations.coco.json``,
    same ``categories`` / ``info`` / ``licenses`` as the source ontology.

    ``cctv_look`` is accepted for API compatibility but ignored (always off).
    """
    if cctv_look:
        print("warning: cctv_look requested but disabled in this vendored exporter")

    roots = [yolo_roots] if isinstance(yolo_roots, Path) else list(yolo_roots)
    pairs: list[tuple[Path, Path]] = []
    class_names: list[str] | None = None
    for root in roots:
        if class_names is None:
            class_names = _read_classes(root)
        pairs.extend(collect_yolo_pairs(root))
    assert class_names is not None

    name_to_cat_id = {c["name"]: c["id"] for c in source_coco["categories"]}
    cat_id_to_supercategory = {
        c["id"]: c.get("supercategory")
        for c in source_coco["categories"]
        if isinstance(c.get("supercategory"), str)
    }

    images, anns, copies = pairs_to_coco(
        pairs,
        class_names,
        name_to_cat_id,
        file_prefix=synth_prefix,
        cat_id_to_supercategory=cat_id_to_supercategory,
    )

    if require_class:
        required_ids = {name_to_cat_id[n] for n in require_class if n in name_to_cat_id}
        keep_ids = {a["image_id"] for a in anns if a["category_id"] in required_ids}
        before = len(images)
        images = [im for im in images if im["id"] in keep_ids]
        keep_set = {im["id"] for im in images}
        anns = [a for a in anns if a["image_id"] in keep_set]
        copies = [(src, name) for src, name in copies if any(im["file_name"] == name for im in images)]
        id_map = {im["id"]: i + 1 for i, im in enumerate(images)}
        for im in images:
            im["id"] = id_map[im["id"]]
        for a in anns:
            a["image_id"] = id_map[a["image_id"]]
        for i, a in enumerate(anns, start=1):
            a["id"] = i
        print(f"staging filter require_class={require_class}: kept {len(images)}/{before}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    for src, out_name in copies:
        shutil.copy2(src, out_dir / out_name)

    info = deepcopy(source_coco.get("info") or {})
    if isinstance(info, dict):
        desc = info.get("description", "") or ""
        info["description"] = (desc + " | synth_dataset staging (no merge)").strip(" |")
        info["date_created"] = datetime.now(timezone.utc).isoformat()

    coco_out = {
        "info": info,
        "licenses": deepcopy(source_coco.get("licenses") or []),
        "categories": deepcopy(source_coco["categories"]),
        "images": images,
        "annotations": anns,
    }
    json_path = out_dir / "_annotations.coco.json"
    json_path.write_text(json.dumps(coco_out, indent=2) + "\n", encoding="utf-8")

    viz_dir = visualize_coco_boxes(out_dir)

    summary = {
        "out_dir": str(out_dir),
        "n_images": len(images),
        "n_annotations": len(anns),
        "json": str(json_path),
        "visualizations": str(viz_dir),
        "cctv_look": False,
        "file_names": [im["file_name"] for im in images],
    }
    print(f"staging COCO: {out_dir} ({len(images)} images, {len(anns)} anns)")
    return summary
