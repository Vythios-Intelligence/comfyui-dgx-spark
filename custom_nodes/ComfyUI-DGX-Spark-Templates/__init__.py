"""DGX Spark bundled workflow templates.

Also bridges sibling custom-node packages that may be omitted from an
entrypoint whitelist (e.g. ComfyUI-SAM3-DGX-Spark during intentional tests).
After a full compose recreate with no blacklist, those packages also load
themselves; importlib returns the cached module and mappings stay consistent.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

log = logging.getLogger("ComfyUI-DGX-Spark-Templates")

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

_CUSTOM_ROOT = Path(__file__).resolve().parent.parent
_BRIDGE_PACKAGES = (
    "ComfyUI-SAM3-DGX-Spark",
    "ComfyUI-SynthYOLO",
)


def _bridge_package(pkg: str) -> None:
    pkg_dir = _CUSTOM_ROOT / pkg
    if not (pkg_dir / "__init__.py").is_file():
        return
    root = str(_CUSTOM_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        # Drop a stale failed import so retries after fixes can succeed.
        sys.modules.pop(pkg, None)
        sys.modules.pop(f"{pkg}.nodes", None)
        mod = importlib.import_module(pkg)
    except Exception as exc:
        log.error("bridge failed for %s: %s", pkg, exc, exc_info=True)
        return
    mappings = getattr(mod, "NODE_CLASS_MAPPINGS", None) or {}
    display = getattr(mod, "NODE_DISPLAY_NAME_MAPPINGS", None) or {}
    NODE_CLASS_MAPPINGS.update(mappings)
    NODE_DISPLAY_NAME_MAPPINGS.update(display)
    log.info("bridged %s → %s", pkg, sorted(mappings.keys()))


for _pkg in _BRIDGE_PACKAGES:
    _bridge_package(_pkg)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
