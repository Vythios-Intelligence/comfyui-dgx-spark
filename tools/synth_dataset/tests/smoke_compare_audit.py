#!/usr/bin/env python3
"""Smoke compare_audit on in-repo fixtures (no GPU, no shared/datasets)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
FIXTURE = HERE / "fixtures" / "compare_sandbox"
WRAPPER = REPO / "tools" / "synth_dataset" / "compare_audit.py"


def main() -> int:
    train = FIXTURE / "train"
    synth = FIXTURE / "synth"
    cmd = [
        sys.executable,
        str(WRAPPER),
        str(train),
        str(synth),
        "--target",
        "person:S",
    ]
    print(" ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO))
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
