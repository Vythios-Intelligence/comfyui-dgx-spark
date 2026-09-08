"""Copy-paste fills class×size gaps. Synthetic tiny images — no client photos."""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image

from copy_paste import copy_paste_dataset, main as copy_paste_main, write_staging
from synth_annotations.audit import audit_dataset, classify_coco_size
from synth_annotations.compare_audit import compare_audit


def _box(ann_id: int, image_id: int, cat_id: int, x: int, y: int, w: int, h: int) -> dict:
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": cat_id,
        "bbox": [float(x), float(y), float(w), float(h)],
        "area": float(w * h),
        "iscrowd": 0,
    }


def _tiny_dump(tmp: Path) -> tuple[dict, Path]:
    """3×80px images: widget S on a, gizmo M on b and c."""
    images_dir = tmp / "train"
    images_dir.mkdir()
    for name, color in (("a.jpg", (10, 10, 10)), ("b.jpg", (20, 20, 40)), ("c.jpg", (40, 20, 20))):
        Image.new("RGB", (80, 80), color).save(images_dir / name, quality=95)
    im = Image.open(images_dir / "a.jpg")
    for x in range(5, 15):
        for y in range(5, 15):
            im.putpixel((x, y), (255, 255, 255))
    im.save(images_dir / "a.jpg", quality=95)
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 80, "height": 80},
            {"id": 2, "file_name": "b.jpg", "width": 80, "height": 80},
            {"id": 3, "file_name": "c.jpg", "width": 80, "height": 80},
        ],
        "categories": [
            {"id": 1, "name": "widget"},
            {"id": 2, "name": "gizmo"},
        ],
        "annotations": [
            _box(1, 1, 1, 5, 5, 10, 10),
            _box(2, 2, 2, 10, 10, 40, 40),
            _box(3, 3, 2, 10, 10, 40, 40),
        ],
    }
    (images_dir / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return coco, images_dir


def test_pasted_only_adds_s_box(tmp_path: Path) -> None:
    coco, images_dir = _tiny_dump(tmp_path)
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("widget", "S")],
        n_per_target=[2],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
    )
    assert stats["n_images"] == 2
    assert stats["n_annotations"] == 2
    assert stats["cells"][0]["n_sources"] == 1
    assert stats["cells"][0]["n_pasted"] == 2
    for ann in staging["annotations"]:
        assert classify_coco_size(ann["area"]) == "S"
        assert ann["category_id"] == 1


def test_scene_copies_background_labels(tmp_path: Path) -> None:
    coco, images_dir = _tiny_dump(tmp_path)
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("widget", "S")],
        n_per_target=[1],
        label_mode="scene",
        ignore_classes=[],
        rng=random.Random(1),
    )
    assert stats["n_images"] == 1
    cats = {c["id"]: c["name"] for c in staging["categories"]}
    names = [cats[a["category_id"]] for a in staging["annotations"]]
    assert names.count("widget") >= 1
    assert "gizmo" in names


def test_write_and_compare_audit_pass(tmp_path: Path) -> None:
    coco, images_dir = _tiny_dump(tmp_path)
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("widget", "S")],
        n_per_target=[3],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
    )
    out = tmp_path / "run"
    write_staging(staging, stats, out, visualize=False)
    assert (out / "coco" / "_annotations.coco.json").is_file()
    assert len(list((out / "images").glob("*.jpg"))) == 3
    assert list((out / "coco").glob("paste_*.jpg"))
    report = compare_audit(
        coco,
        json.loads((out / "coco" / "_annotations.coco.json").read_text(encoding="utf-8")),
        targets=["widget:S"],
        coco_size_threshold=8,
        target_overshoot=32,
        collateral_max=8,
    )
    assert report["targets"][0]["clase"] == "widget"
    assert report["targets"][0]["tienen_before"] == 1
    assert report["targets"][0]["tienen_after"] == 4
    assert report["ok"] is True
    before = audit_dataset(coco, coco_size_threshold=8)
    assert before["coverage"]["widget"]["coco_size"]["S"] == 1


def test_cli_without_target_uses_audit_gaps(tmp_path: Path) -> None:
    _, images_dir = _tiny_dump(tmp_path)
    out_root = tmp_path / "synth"
    rc = copy_paste_main(
        [
            str(images_dir),
            "--label-mode",
            "pasted-only",
            "--out-root",
            str(out_root),
            "--run-id",
            "auto_gaps",
            "--max-per-gap",
            "2",
        ]
    )
    assert rc == 0
    man = json.loads((out_root / "auto_gaps" / "copy_paste_manifest.json").read_text())
    cells = {(c["clase"], c["bin"]): c for c in man["cells"]}
    assert ("widget", "S") in cells
    assert ("gizmo", "M") in cells
    assert cells[("widget", "S")]["n_pasted"] == 2
    assert cells[("gizmo", "M")]["n_pasted"] == 2
    assert "person" not in json.dumps(man)


def test_all_bin_pastes_any_size(tmp_path: Path) -> None:
    coco, images_dir = _tiny_dump(tmp_path)
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("widget", "ALL")],
        n_per_target=[2],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
    )
    assert stats["n_images"] == 2
    assert stats["cells"][0]["n_sources"] == 1
    assert stats["cells"][0]["n_pasted"] == 2
    assert all(a["category_id"] == 1 for a in staging["annotations"])


def test_cli_without_target_fills_class_images(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    images = []
    anns = []
    n = 1
    for i in range(1, 11):
        name = f"c{i}.jpg"
        Image.new("RGB", (80, 80), (i * 10, 20, 30)).save(images_dir / name, quality=95)
        images.append({"id": i, "file_name": name, "width": 80, "height": 80})
        anns.append(_box(n, i, 1, 10, 10, 40, 40))
        n += 1
    Image.new("RGB", (80, 80), (200, 10, 10)).save(images_dir / "rare.jpg", quality=95)
    images.append({"id": 11, "file_name": "rare.jpg", "width": 80, "height": 80})
    anns.append(_box(n, 11, 2, 5, 5, 10, 10))
    coco = {
        "images": images,
        "categories": [{"id": 1, "name": "common"}, {"id": 2, "name": "rare"}],
        "annotations": anns,
    }
    (images_dir / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    out_root = tmp_path / "synth"
    rc = copy_paste_main(
        [
            str(images_dir),
            "--label-mode",
            "pasted-only",
            "--out-root",
            str(out_root),
            "--run-id",
            "class_gap",
            "--coco-size-threshold",
            "0",
            "--max-per-gap",
            "2",
        ]
    )
    assert rc == 0
    man = json.loads((out_root / "class_gap" / "copy_paste_manifest.json").read_text())
    cells = {(c["clase"], c["bin"]): c for c in man["cells"]}
    assert ("rare", "ALL") in cells
    assert cells[("rare", "ALL")]["n_pasted"] >= 1
    assert "no-helmet" not in json.dumps(man)


def _save_rgb(path: Path, size: int | tuple[int, int], color: tuple[int, int, int]) -> None:
    if isinstance(size, int):
        size = (size, size)
    Image.new("RGB", size, color).save(path, quality=95)


def test_host_crop_keeps_part_and_body(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    _save_rgb(images_dir / "src.jpg", 80, (10, 10, 10))
    _save_rgb(images_dir / "d1.jpg", 80, (20, 20, 40))
    _save_rgb(images_dir / "d2.jpg", 80, (40, 20, 20))
    coco = {
        "images": [
            {"id": 1, "file_name": "src.jpg", "width": 80, "height": 80},
            {"id": 2, "file_name": "d1.jpg", "width": 80, "height": 80},
            {"id": 3, "file_name": "d2.jpg", "width": 80, "height": 80},
        ],
        "categories": [{"id": 1, "name": "body"}, {"id": 2, "name": "part"}],
        "annotations": [
            _box(1, 1, 1, 5, 5, 50, 50),
            _box(2, 1, 2, 10, 10, 10, 10),
        ],
    }
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("part", "S")],
        n_per_target=[1],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
    )
    assert stats["n_images"] == 1
    cats = {c["id"]: c["name"] for c in staging["categories"]}
    names = [cats[a["category_id"]] for a in staging["annotations"]]
    assert "part" in names
    assert "body" in names


def test_dest_same_size_downscales(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    _save_rgb(images_dir / "src.jpg", 80, (10, 10, 10))
    _save_rgb(images_dir / "dst.jpg", 80, (30, 30, 30))
    coco = {
        "images": [
            {"id": 1, "file_name": "src.jpg", "width": 80, "height": 80},
            {"id": 2, "file_name": "dst.jpg", "width": 80, "height": 80},
        ],
        "categories": [{"id": 1, "name": "body"}, {"id": 2, "name": "part"}],
        "annotations": [
            _box(1, 1, 1, 0, 0, 80, 80),
            _box(2, 1, 2, 10, 10, 10, 10),
        ],
    }
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("part", "S")],
        n_per_target=[1],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
    )
    assert stats["cells"][0]["n_pasted"] == 1
    part = next(a for a in staging["annotations"] if a["category_id"] == 2)
    assert part["bbox"][2] < 10 or part["bbox"][3] < 10 or part["area"] < 100


def test_downscale_skips_if_target_leaves_bin(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    _save_rgb(images_dir / "src.jpg", 200, (10, 10, 10))
    _save_rgb(images_dir / "dst.jpg", 80, (30, 30, 30))
    coco = {
        "images": [
            {"id": 1, "file_name": "src.jpg", "width": 200, "height": 200},
            {"id": 2, "file_name": "dst.jpg", "width": 80, "height": 80},
        ],
        "categories": [{"id": 1, "name": "body"}, {"id": 2, "name": "part"}],
        "annotations": [
            _box(1, 1, 1, 0, 0, 200, 200),
            _box(2, 1, 2, 20, 20, 40, 40),
        ],
    }
    _, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("part", "M")],
        n_per_target=[1],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
    )
    assert stats["cells"][0]["n_pasted"] == 0


def test_mixed_three_bodies_only_target_cluster(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    _save_rgb(images_dir / "mixed.jpg", (240, 80), (8, 8, 8))
    _save_rgb(images_dir / "d1.jpg", (240, 80), (20, 20, 20))
    _save_rgb(images_dir / "d2.jpg", (240, 80), (30, 30, 30))
    coco = {
        "images": [
            {"id": 1, "file_name": "mixed.jpg", "width": 240, "height": 80},
            {"id": 2, "file_name": "d1.jpg", "width": 240, "height": 80},
            {"id": 3, "file_name": "d2.jpg", "width": 240, "height": 80},
        ],
        "categories": [
            {"id": 1, "name": "body"},
            {"id": 2, "name": "hat"},
            {"id": 3, "name": "no-hat"},
            {"id": 4, "name": "vest"},
            {"id": 5, "name": "no-vest"},
        ],
        "annotations": [
            _box(1, 1, 1, 0, 0, 80, 80),
            _box(2, 1, 2, 10, 10, 20, 20),
            _box(3, 1, 5, 10, 40, 20, 20),
            _box(4, 1, 1, 80, 0, 80, 80),
            _box(5, 1, 3, 90, 10, 20, 20),
            _box(6, 1, 4, 90, 40, 20, 20),
            _box(7, 1, 1, 160, 0, 80, 80),
            _box(8, 1, 2, 170, 10, 20, 20),
            _box(9, 1, 4, 170, 40, 20, 20),
        ],
    }
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("no-hat", "S")],
        n_per_target=[1],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
    )
    assert stats["cells"][0]["n_pasted"] == 1
    cats = {c["id"]: c["name"] for c in staging["categories"]}
    names = {cats[a["category_id"]] for a in staging["annotations"]}
    assert names == {"body", "no-hat", "vest"}
    assert "hat" not in names
    assert "no-vest" not in names


def test_mutex_drops_noisy_sibling(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    _save_rgb(images_dir / "src.jpg", (720, 80), (8, 8, 8))
    _save_rgb(images_dir / "d1.jpg", (720, 80), (20, 20, 20))
    _save_rgb(images_dir / "d2.jpg", (720, 80), (25, 25, 25))
    anns = []
    n = 1
    # 4 hat-only + 4 no-hat-only + 1 noisy both.
    for i in range(9):
        x = i * 80
        anns.append(_box(n, 1, 1, x, 0, 80, 80))
        n += 1
        if i < 4:
            anns.append(_box(n, 1, 3, x + 10, 10, 20, 20))
            n += 1
        elif i < 8:
            anns.append(_box(n, 1, 2, x + 10, 10, 20, 20))
            n += 1
        else:
            anns.append(_box(n, 1, 2, x + 10, 10, 20, 20))
            n += 1
            anns.append(_box(n, 1, 3, x + 12, 12, 16, 16))
            n += 1
    coco = {
        "images": [
            {"id": 1, "file_name": "src.jpg", "width": 720, "height": 80},
            {"id": 2, "file_name": "d1.jpg", "width": 720, "height": 80},
            {"id": 3, "file_name": "d2.jpg", "width": 720, "height": 80},
        ],
        "categories": [
            {"id": 1, "name": "body"},
            {"id": 2, "name": "no-hat"},
            {"id": 3, "name": "hat"},
        ],
        "annotations": anns,
    }
    staging, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("no-hat", "S")],
        n_per_target=[5],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
        mutex_rate=0.3,
    )
    assert stats["cells"][0]["n_pasted"] == 5
    cats = {c["id"]: c["name"] for c in staging["categories"]}
    names = {cats[a["category_id"]] for a in staging["annotations"]}
    assert "no-hat" in names
    assert "hat" not in names


def test_crowded_hosts_still_paste(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    _save_rgb(images_dir / "crowd.jpg", 100, (8, 8, 8))
    _save_rgb(images_dir / "dst.jpg", 100, (40, 40, 40))
    coco = {
        "images": [
            {"id": 1, "file_name": "crowd.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "dst.jpg", "width": 100, "height": 100},
        ],
        "categories": [{"id": 1, "name": "body"}, {"id": 2, "name": "no-hat"}],
        "annotations": [
            _box(1, 1, 1, 0, 0, 70, 70),
            _box(2, 1, 2, 8, 8, 20, 20),
            _box(3, 1, 1, 20, 20, 70, 70),
            _box(4, 1, 2, 28, 28, 20, 20),
            _box(5, 1, 1, 10, 10, 70, 70),
            _box(6, 1, 2, 18, 18, 20, 20),
        ],
    }
    _, stats = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("no-hat", "S")],
        n_per_target=[2],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
        host_overlap_max=0.05,
    )
    assert stats["cells"][0]["n_sources"] >= 1
    assert stats["cells"][0]["n_pasted"] >= 1
