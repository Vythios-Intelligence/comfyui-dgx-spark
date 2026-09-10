"""Offline label quality audit over staging COCO (no GPU, no JPG reads)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _xyxy(bbox: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    return x, y, x + w, y + h


def _containment(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    return inter / area_a if area_a > 0 else 0.0


def _area(bbox: list[float]) -> float:
    return max(0.0, float(bbox[2])) * max(0.0, float(bbox[3]))


def audit_staging_coco(
    coco: dict[str, Any],
    *,
    host_class: str | None = None,
    require_host_containment: list[str] | None = None,
    mutex_pairs: list[tuple[str, str]] | None = None,
    contain_thr: float = 0.6,
    seed_class_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Return counts of nested, mutex, orphan attachments, giant boxes, etc."""
    names = {int(c["id"]): str(c["name"]) for c in coco.get("categories") or []}
    by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations") or []:
        by_img[int(ann["image_id"])].append(ann)

    require = set(require_host_containment or [])
    mutex = list(mutex_pairs or [])
    n_nested = 0
    n_mutex = 0
    n_orphan = 0
    n_giant = 0
    n_boxes = 0
    per_image: list[dict[str, Any]] = []

    for img in coco.get("images") or []:
        iid = int(img["id"])
        W = float(img.get("width") or 1)
        H = float(img.get("height") or 1)
        frame = W * H if W * H > 0 else 1.0
        anns = by_img.get(iid, [])
        n_boxes += len(anns)
        by_cls: dict[str, list[list[float]]] = defaultdict(list)
        for a in anns:
            cname = names.get(int(a["category_id"]), "")
            bbox = list(a.get("bbox") or [0, 0, 0, 0])
            by_cls[cname].append(bbox)
            if _area(bbox) / frame > 0.70:
                n_giant += 1

        # nested same-class
        for cname, boxes in by_cls.items():
            for i, bi in enumerate(boxes):
                ai = _xyxy(bi)
                for j, bj in enumerate(boxes):
                    if j <= i:
                        continue
                    aj = _xyxy(bj)
                    if _containment(ai, aj) >= 0.85 or _containment(aj, ai) >= 0.85:
                        n_nested += 1

        # mutex
        for a_name, b_name in mutex:
            for bi in by_cls.get(a_name, []):
                ai = _xyxy(bi)
                for bj in by_cls.get(b_name, []):
                    aj = _xyxy(bj)
                    if _containment(ai, aj) >= 0.3 or _containment(aj, ai) >= 0.3:
                        n_mutex += 1

        # orphan attachments
        hosts = by_cls.get(host_class or "", [])
        host_xy = [_xyxy(b) for b in hosts]
        orphans: dict[str, int] = {}
        if host_class and require:
            for cname in require:
                for bi in by_cls.get(cname, []):
                    ai = _xyxy(bi)
                    if not any(_containment(ai, h) >= contain_thr for h in host_xy):
                        n_orphan += 1
                        orphans[cname] = orphans.get(cname, 0) + 1

        counts = {k: len(v) for k, v in by_cls.items()}
        row: dict[str, Any] = {
            "file_name": img.get("file_name"),
            "n_boxes": len(anns),
            "class_counts": counts,
            "orphans": orphans,
        }
        if seed_class_counts:
            row["vs_seed"] = {
                k: (counts.get(k, 0), seed_class_counts.get(k, 0))
                for k in sorted(set(counts) | set(seed_class_counts))
            }
        per_image.append(row)

    return {
        "n_images": len(coco.get("images") or []),
        "n_boxes": n_boxes,
        "n_nested": n_nested,
        "n_mutex": n_mutex,
        "n_orphan_attachments": n_orphan,
        "n_giant": n_giant,
        "host_class": host_class,
        "images": per_image,
    }
