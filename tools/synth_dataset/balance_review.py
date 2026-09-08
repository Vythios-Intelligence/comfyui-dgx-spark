#!/usr/bin/env python3
"""P0/P1 presence review for a sandbox train dump. Never reads shared/datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from workspace_paths import (  # noqa: E402
    assert_not_shared_datasets,
    require_train_coco,
)

SA_SRC = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
if str(SA_SRC) not in sys.path:
    sys.path.insert(0, str(SA_SRC))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Write class-balance review JSON (P0 size bins, P1 variable presence, "
            "hosted_by). Does not write train or datasets/raw/."
        )
    )
    p.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=None,
        help="Train split dir or annotations JSON under data/",
    )
    p.add_argument(
        "--name",
        default=None,
        help="Sandbox dataset name → data/datasets/<name>/train",
    )
    p.add_argument("--coco-size-threshold", type=int, default=8)
    p.add_argument(
        "--class-balance-ratio",
        type=float,
        default=0.5,
        help="Presence floor vs median of variable classes (0 disables).",
    )
    from synth_annotations.balance import add_balance_argparse

    add_balance_argparse(p)
    p.add_argument("--rel-size-threshold", type=int, default=0)
    p.add_argument(
        "--ignore-class",
        action="append",
        default=[],
        help="Extra class names to skip (construction-safety is always skipped)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write review JSON under data/ (default: data/exports/<name>_balance.json)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        name = args.name
        if args.name:
            path = require_train_coco(args.name)
        elif args.path is not None:
            path = args.path
        else:
            print("ERROR: pass a path or --name", file=sys.stderr)
            return 1
        assert_not_shared_datasets(path, what="path")
        out = args.out
        if out is None and name:
            out = Path("data/exports") / f"{name}_balance.json"
        if out is not None:
            assert_not_shared_datasets(out, what="--out")

        from synth_annotations.audit import audit_path, format_distribution_table
        from synth_annotations.balance import balance_kwargs_from_ns, build_balance_review

        report = audit_path(
            path,
            coco_size_threshold=args.coco_size_threshold,
            rel_size_threshold=args.rel_size_threshold,
            class_balance_ratio=args.class_balance_ratio,
            ignore_classes=args.ignore_class or None,
            **balance_kwargs_from_ns(args),
        )
        review = build_balance_review(report)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(format_distribution_table(report), file=sys.stderr)
    text = json.dumps(review, indent=2)
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
