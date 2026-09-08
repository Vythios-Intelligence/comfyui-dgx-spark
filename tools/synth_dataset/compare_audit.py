#!/usr/bin/env python3
"""Dry-union train vs synth_runs. Never writes raw/. Workspace wrapper."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from workspace_paths import (  # noqa: E402
    assert_not_shared_datasets,
)

SA_SRC = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
if str(SA_SRC) not in sys.path:
    sys.path.insert(0, str(SA_SRC))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Dry-union sandbox train with staging coco/ under data/synth_runs. "
            "Does not write train or datasets/raw/."
        )
    )
    p.add_argument("train", type=Path, help="Train split dir or annotations JSON (under data/)")
    p.add_argument(
        "staging",
        nargs="+",
        type=Path,
        help="Staging coco/ dirs or JSON under data/synth_runs",
    )
    p.add_argument("--target", action="append", default=[], help="clase:S|M|L|all (repeatable)")
    p.add_argument("--coco-size-threshold", type=int, default=8)
    p.add_argument("--rel-size-threshold", type=int, default=0)
    p.add_argument(
        "--class-balance-ratio",
        type=float,
        default=0.5,
        help="Presence floor vs median of variable classes (0 disables).",
    )
    from synth_annotations.balance import add_balance_argparse

    add_balance_argparse(p)
    p.add_argument("--ignore-class", action="append", default=[])
    p.add_argument("--collateral-max", type=int, default=8)
    p.add_argument(
        "--target-overshoot",
        type=int,
        default=32,
        help="Max boxes in a target cell above the S/M/L threshold (default 32). Negative disables.",
    )
    p.add_argument("--out", type=Path, default=None, help="Write report JSON (under data/)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        for label, path in [("train", args.train), *[(f"staging[{i}]", p) for i, p in enumerate(args.staging)]]:
            assert_not_shared_datasets(path, what=label)
        if args.out is not None:
            assert_not_shared_datasets(args.out, what="--out")

        from synth_annotations.balance import balance_kwargs_from_ns
        from synth_annotations.compare_audit import compare_audit_paths

        report = compare_audit_paths(
            args.train,
            args.staging,
            coco_size_threshold=args.coco_size_threshold,
            rel_size_threshold=args.rel_size_threshold,
            ignore_classes=args.ignore_class or None,
            targets=args.target or None,
            collateral_max=args.collateral_max,
            target_overshoot=args.target_overshoot,
            class_balance_ratio=args.class_balance_ratio,
            **balance_kwargs_from_ns(args),
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
