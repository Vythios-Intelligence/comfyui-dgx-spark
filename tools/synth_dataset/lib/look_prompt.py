"""Optional Qwen look phrases (illumination only). Off by default.

These do not change camera widgets. They append to whatever text encode node
the workflow already has. Retry should drop the look (caller restores snapshot).
"""

from __future__ import annotations

import hashlib
from typing import Any

# Identity-preserving lighting only. No "add people", no pitch-black night.
LOOK_PRESETS: dict[str, str] = {
    "overcast": "overcast daylight, soft diffuse shadows",
    "sodium": "mild sodium-vapor orange CCTV cast",
    "fluorescent": "cool fluorescent indoor lighting",
    "dusk": "dusk, warm low sun, still clearly visible",
    "haze": "light industrial haze, slightly lower contrast",
}

LOOK_PREFIX = (
    "Do not add or remove people, PPE, or objects. "
    "Do not change camera framing or counts. Only adjust lighting: "
)

_TEXT_TYPES = {
    "TextEncodeQwenImageEditPlus",
    "TextEncodeQwenImageEdit",
    "CLIPTextEncode",
}
_TEXT_KEYS = ("prompt", "text", "positive", "instruction")


def parse_looks_arg(raw: str | None) -> list[str] | None:
    """None / empty / none → disabled. ``random`` → all presets. Else comma names."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"none", "off"}:
        return None
    if s.lower() == "random":
        return list(LOOK_PRESETS)
    out: list[str] = []
    for part in s.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if name not in LOOK_PRESETS:
            raise ValueError(
                f"unknown look {name!r}; have {sorted(LOOK_PRESETS)}"
            )
        out.append(name)
    return out or None


def look_phrase(name: str) -> str:
    key = str(name).strip().lower()
    body = LOOK_PRESETS.get(key)
    if not body:
        raise KeyError(key)
    return LOOK_PREFIX + body + "."


def sample_look(seed0: int, cell_i: int, names: list[str]) -> str:
    if not names:
        raise ValueError("empty looks list")
    blob = f"{int(seed0)}:{int(cell_i)}:qwen-look".encode()
    n = int.from_bytes(hashlib.sha256(blob).digest()[:8], "big")
    return names[n % len(names)]


def snapshot_text(prompt: dict[str, Any]) -> dict[str, dict[str, str]]:
    """node_id → {input_key: original string}."""
    snap: dict[str, dict[str, str]] = {}
    for nid, node in prompt.items():
        inputs = node.get("inputs") or {}
        kept: dict[str, str] = {}
        for k in _TEXT_KEYS:
            v = inputs.get(k)
            if isinstance(v, str):
                kept[k] = v
        if kept:
            snap[str(nid)] = kept
    return snap


def restore_text(prompt: dict[str, Any], snap: dict[str, dict[str, str]]) -> None:
    for nid, kept in snap.items():
        node = prompt.get(nid)
        if not node:
            continue
        inputs = node.setdefault("inputs", {})
        for k, v in kept.items():
            inputs[k] = v


def patch_look(prompt: dict[str, Any], phrase: str) -> list[str]:
    """Append ``phrase`` to string text inputs. Prefer known encode class types.

    Returns patched node ids. No-op (empty list) if the graph has no text field.
    """
    patched: list[str] = []
    preferred: list[tuple[str, dict[str, Any]]] = []
    fallback: list[tuple[str, dict[str, Any]]] = []
    for nid, node in prompt.items():
        inputs = node.get("inputs") or {}
        has_text = any(isinstance(inputs.get(k), str) for k in _TEXT_KEYS)
        if not has_text:
            continue
        row = (str(nid), node)
        if node.get("class_type") in _TEXT_TYPES:
            preferred.append(row)
        else:
            fallback.append(row)
    targets = preferred or fallback
    for nid, node in targets:
        inputs = node.setdefault("inputs", {})
        for k in _TEXT_KEYS:
            v = inputs.get(k)
            if not isinstance(v, str):
                continue
            base = v.strip()
            if phrase in base:
                continue
            inputs[k] = (base + " " + phrase).strip() if base else phrase
            patched.append(nid)
            break
    return patched
