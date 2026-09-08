#!/usr/bin/env python3
"""Print SAM3 ontology / bridge pack that overlap this dump's category names."""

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Match in-repo ontologies/ and bridges/ to a dump by category names. "
            "No class names are hardcoded."
        )
    )
    p.add_argument("train", nargs="?", type=Path, default=None)
    p.add_argument("--name", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.name:
            path = require_train_coco(args.name)
        elif args.train is not None:
            path = args.train
        else:
            print("ERROR: pass a path or --name", file=sys.stderr)
            return 1
        path = assert_not_shared_datasets(path, what="train")
        if str(SA_SRC) not in sys.path:
            sys.path.insert(0, str(SA_SRC))
        from synth_annotations.audit import load_coco_from_path

        from lib.match_recipe import match_recipe

        coco = load_coco_from_path(path)
        print(json.dumps(match_recipe(coco), indent=2))
        return 0
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
