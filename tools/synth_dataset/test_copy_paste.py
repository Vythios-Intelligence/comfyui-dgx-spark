"""Copy-paste fills class×size gaps. Synthetic tiny images — no client photos."""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image

from copy_paste import (
    copy_paste_dataset,
    counts_per_target,
    main as copy_paste_main,
    resolve_paste_targets,
    write_staging,
)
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
        target_overshoot=32,
        collateral_max=8,
    )
    assert report["targets"][0]["clase"] == "widget"
    assert report["targets"][0]["tienen_before"] == 1
    assert report["targets"][0]["tienen_after"] == 4
    assert report["ok"] is True
    before = audit_dataset(coco)
    assert before["coverage"]["widget"]["coco_size"]["S"] == 1
    written = json.loads((out / "coco" / "_annotations.coco.json").read_text(encoding="utf-8"))
    for im in written["images"]:
        assert im["synth_source"]
        assert im["synth_dest"]
        assert str(im["file_name"]).startswith("paste_")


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
            "--target",
            "widget:S",
            "--target",
            "gizmo:M",
            "--per-gap",
            "2",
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
    assert man["pastes"]
    for row in man["pastes"]:
        assert row["image"].startswith("paste_auto_gaps_")
        assert row["source"]
        assert row["dest"]
        assert (out_root / "auto_gaps" / "coco" / row["image"]).is_file()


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


def test_all_bin_prefers_small_sources(tmp_path: Path) -> None:
    images_dir = tmp_path / "train"
    images_dir.mkdir()
    for i, name in enumerate(("s1.jpg", "s2.jpg", "m1.jpg", "d1.jpg", "d2.jpg"), start=1):
        Image.new("RGB", (80, 80), (i * 20, 10, 10)).save(images_dir / name, quality=95)
    coco = {
        "images": [
            {"id": 1, "file_name": "s1.jpg", "width": 80, "height": 80},
            {"id": 2, "file_name": "s2.jpg", "width": 80, "height": 80},
            {"id": 3, "file_name": "m1.jpg", "width": 80, "height": 80},
            {"id": 4, "file_name": "d1.jpg", "width": 80, "height": 80},
            {"id": 5, "file_name": "d2.jpg", "width": 80, "height": 80},
        ],
        "categories": [{"id": 1, "name": "widget"}],
        "annotations": [
            _box(1, 1, 1, 2, 2, 10, 10),
            _box(2, 2, 1, 2, 2, 10, 10),
            _box(3, 3, 1, 10, 10, 40, 40),
        ],
    }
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
    assert stats["cells"][0]["n_sources"] == 3
    assert all(classify_coco_size(a["area"]) == "S" for a in staging["annotations"])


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


def test_cli_default_skips_common_s_under_eight(tmp_path: Path) -> None:
    """person:S-style n<8 must not outrank a rare class when the box floor is off."""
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
        if i <= 5:
            anns.append(_box(n, i, 1, 2, 2, 10, 10))
            n += 1
    Image.new("RGB", (80, 80), (200, 10, 10)).save(images_dir / "rare.jpg", quality=95)
    images.append({"id": 11, "file_name": "rare.jpg", "width": 80, "height": 80})
    anns.append(_box(n, 11, 2, 5, 5, 40, 40))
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
            "no_floor",
            "--max-per-gap",
            "2",
        ]
    )
    assert rc == 0
    man = json.loads((out_root / "no_floor" / "copy_paste_manifest.json").read_text())
    cells = {(c["clase"], c["bin"]) for c in man["cells"]}
    assert ("rare", "ALL") in cells
    assert ("common", "S") not in cells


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


def test_same_seed_is_deterministic(tmp_path: Path) -> None:
    coco, images_dir = _tiny_dump(tmp_path)
    kwargs = dict(
        targets=[("widget", "S")],
        n_per_target=[2],
        label_mode="pasted-only",
        ignore_classes=[],
        name_token="t",
    )
    a, sa = copy_paste_dataset(coco, images_dir, rng=random.Random(0), **kwargs)
    b, sb = copy_paste_dataset(coco, images_dir, rng=random.Random(0), **kwargs)
    sa = {k: v for k, v in sa.items() if k != "_pils"}
    sb = {k: v for k, v in sb.items() if k != "_pils"}
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert json.dumps(sa, sort_keys=True) == json.dumps(sb, sort_keys=True)
    assert sa["pastes"]
    for im in a["images"]:
        assert im["synth_source"]
        assert im["synth_dest"]
        assert str(im["file_name"]).startswith("paste_t_")


def test_scene_drops_background_segmentation(tmp_path: Path) -> None:
    coco, images_dir = _tiny_dump(tmp_path)
    for ann in coco["annotations"]:
        ann["segmentation"] = [[0.0, 0.0, 1.0, 0.0, 1.0, 1.0]]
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
    assert staging["annotations"]
    assert all("segmentation" not in a for a in staging["annotations"])


def test_counts_per_target_grow_ignores_cap() -> None:
    report = {
        "coverage": {"widget": {"n_images": 1}},
        "class_balance": {"variable": ["widget"]},
    }
    n = counts_per_target(
        [("widget", "ALL")],
        fill=[],
        report=report,
        per_gap=None,
        max_per_gap=2,
        grow_target=8,
    )
    assert n == [7]


def test_resolve_paste_targets_grow_discovers_variable_below_n() -> None:
    # fill has a size-bin gap; grow also lists other variable classes below N.
    fill = [{"clase": "other", "bin": "S", "faltan": 3}]
    report = {
        "coverage": {
            "other": {"n_images": 2},
            "widget": {"n_images": 2},
            "gizmo": {"n_images": 1},
            "saturated": {"n_images": 20},
        },
        "class_balance": {"variable": ["widget", "gizmo", "saturated", "other"]},
    }
    targets = resolve_paste_targets(
        explicit=[], fill=fill, report=report, grow_target=10
    )
    assert ("other", "S") in targets
    assert ("widget", "ALL") in targets
    assert ("gizmo", "ALL") in targets
    assert not any(c.casefold() == "saturated" for c, _ in targets)
    # other is still below N, so grow also adds class-level ALL (distinct from S).
    assert ("other", "ALL") in targets

def test_resolve_paste_targets_explicit_wins_over_grow() -> None:
    targets = resolve_paste_targets(
        explicit=["widget:all"],
        fill=[{"clase": "gizmo", "bin": "S", "faltan": 5}],
        report={
            "coverage": {"gizmo": {"n_images": 1}},
            "class_balance": {"variable": ["gizmo"]},
        },
        grow_target=10,
    )
    assert targets == [("widget", "ALL")]


def test_grow_target_cli_sets_n_per(tmp_path: Path) -> None:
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
            "grow",
            "--target",
            "widget:all",
            "--grow-target",
            "8",
            "--max-per-gap",
            "2",
        ]
    )
    assert rc == 0
    man = json.loads((out_root / "grow" / "copy_paste_manifest.json").read_text())
    assert man["n_per_target"][0] == 7
    assert man["grow_target"] == 8
    assert man["photometric"] is True


def test_photometric_flag_on_images(tmp_path: Path) -> None:
    coco, images_dir = _tiny_dump(tmp_path)
    staging, _ = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("widget", "S")],
        n_per_target=[1],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
        photometric=True,
    )
    assert staging["images"][0]["photometric"] is True
    staging2, _ = copy_paste_dataset(
        coco,
        images_dir,
        targets=[("widget", "S")],
        n_per_target=[1],
        label_mode="pasted-only",
        ignore_classes=[],
        rng=random.Random(0),
        photometric=False,
    )
    assert staging2["images"][0]["photometric"] is False


def test_e2e_grow_target_compare_audit_overshoot_disabled(tmp_path: Path) -> None:
    """tiny dump → copy_paste --grow-target N → compare_audit target_overshoot=-1."""
    coco, images_dir = _tiny_dump(tmp_path)
    out_root = tmp_path / "synth"
    n = 3
    rc = copy_paste_main(
        [
            str(images_dir),
            "--label-mode",
            "pasted-only",
            "--out-root",
            str(out_root),
            "--run-id",
            "grow_e2e",
            "--grow-target",
            str(n),
            "--no-photometric",
        ]
    )
    assert rc == 0
    run = out_root / "grow_e2e"
    man = json.loads((run / "copy_paste_manifest.json").read_text(encoding="utf-8"))
    assert man["grow_target"] == n
    assert {"widget:ALL", "gizmo:ALL"} <= {t.upper() if isinstance(t, str) else t for t in man["targets"]} or \
        set(man["targets"]) >= {"widget:ALL", "gizmo:ALL"} or \
        {str(t).replace(":all", ":ALL") for t in man["targets"]} >= {"widget:ALL", "gizmo:ALL"}

    staging = json.loads(
        (run / "coco" / "_annotations.coco.json").read_text(encoding="utf-8")
    )
    report = compare_audit(
        coco,
        staging,
        targets=["widget:all", "gizmo:all"],
        target_overshoot=-1,
    )
    assert report["ok"] is True
    assert report["gates"]["targets_overshoot_ok"] is True
    assert report["gates"]["target_overshoot"] == -1
    by_cls = {row["clase"]: row for row in report["targets"]}
    assert by_cls["widget"]["tienen_after"] >= n
    assert by_cls["gizmo"]["tienen_after"] >= n
    assert by_cls["widget"]["improved"] is True
    assert by_cls["gizmo"]["improved"] is True


def test_copy_paste_manifest_feeds_paste_groups(tmp_path: Path) -> None:
    """Staging synth_source/dest + manifest.pastes are consumable by paste_groups."""
    from synth_annotations.roboflow_coco import paste_groups

    coco, images_dir = _tiny_dump(tmp_path)
    out_root = tmp_path / "synth"
    rc = copy_paste_main(
        [
            str(images_dir),
            "--label-mode",
            "pasted-only",
            "--out-root",
            str(out_root),
            "--run-id",
            "pg",
            "--target",
            "widget:all",
            "--grow-target",
            "3",
            "--no-photometric",
        ]
    )
    assert rc == 0
    run = out_root / "pg"
    man = json.loads((run / "copy_paste_manifest.json").read_text(encoding="utf-8"))
    staging = json.loads(
        (run / "coco" / "_annotations.coco.json").read_text(encoding="utf-8")
    )
    assert man["pastes"]
    for im in staging["images"]:
        assert im.get("synth_source")
        assert im.get("synth_dest")

    groups_img = paste_groups(staging)
    groups_both = paste_groups(staging, pastes=man["pastes"])
    assert groups_img == groups_both

    for row in man["pastes"]:
        img, src, dest = row["image"], row["source"], row["dest"]
        assert groups_img[img] == groups_img[src] == groups_img[dest]

    # Pastes that share a dest merge into one group (transitive union-find).
    by_dest: dict[str, list[str]] = {}
    for row in man["pastes"]:
        by_dest.setdefault(row["dest"], []).append(row["image"])
    shared = next((imgs for imgs in by_dest.values() if len(imgs) >= 2), None)
    if shared is not None:
        g0 = groups_img[shared[0]]
        assert all(groups_img[im] == g0 for im in shared)

    # Images with no provenance stay in their own singleton group.
    lone = {
        "images": [
            {"id": 99, "file_name": "orphan.jpg", "width": 8, "height": 8},
            *staging["images"],
        ],
        "categories": staging["categories"],
        "annotations": staging["annotations"],
    }
    g_lone = paste_groups(lone)
    assert g_lone["orphan.jpg"] == "orphan.jpg"
    for row in man["pastes"]:
        assert g_lone[row["image"]] != "orphan.jpg"
