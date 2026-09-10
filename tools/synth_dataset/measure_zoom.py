#!/usr/bin/env python3
"""Score Qwen zoom views vs train seed boxes (workspace wrapper).

Delegates to ``run_multiangle_coco.py measure-zoom``. Does not fill S/M/L;
copy-paste remains the size engine until a measure-zoom PASS + explicit go.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_multiangle_coco import main  # noqa: E402


if __name__ == "__main__":
    # Prepend subcommand when invoked as this script.
    if len(sys.argv) == 1 or sys.argv[1] != "measure-zoom":
        sys.argv.insert(1, "measure-zoom")
    raise SystemExit(main())
