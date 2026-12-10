"""Resolve host paths to ComfyUI LoadImage names without flat ``input/`` dumps.

LoadImage resolves via ``folder_paths.get_annotated_filepath``:
  - ``rel/path.png``           → under Comfy input/
  - ``rel/path.png [output]``  → under Comfy output/  (space before annotation)

Staging runs live under ``output/synth_runs/``; labeling should load them with
``[output]`` instead of re-copying into ``input/``. External seeds stage under
``input/seeds/``.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def resolve_load_image_name(
    src: Path,
    *,
    comfy_input: Path,
    comfy_output: Path,
    stage_subdir: str = "seeds",
) -> str:
    """Return a LoadImage widget/API value for ``src``.

    Prefer reading in place:
      1. Under ``comfy_output`` → ``<rel> [output]``
      2. Under ``comfy_input``  → ``<rel>`` (supports ``seeds/…``)
      3. Else copy into ``comfy_input/<stage_subdir>/`` and return that relpath
    """
    src = Path(src).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    out_root = Path(comfy_output).resolve()
    in_root = Path(comfy_input).resolve()

    try:
        rel_out = src.relative_to(out_root).as_posix()
        return f"{rel_out} [output]"
    except ValueError:
        pass

    try:
        return src.relative_to(in_root).as_posix()
    except ValueError:
        pass

    dest_dir = in_root / stage_subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dest)
    return f"{stage_subdir}/{src.name}"
