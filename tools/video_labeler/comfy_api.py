"""Comfy prompt client. Raises on HTTP errors instead of exiting the process."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid


def base_url() -> str:
    return os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")


def api(path: str, data=None, timeout: int = 60):
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(
        base_url() + path,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"HTTP {exc.code} {path}: {detail}") from exc


def run_prompt(prompt: dict, timeout: int = 600) -> dict:
    """Queue a prompt and poll /history until it finishes."""
    client_id = f"labeler-{uuid.uuid4().hex[:8]}"
    queued = api("/prompt", {"prompt": prompt, "client_id": client_id})
    if "prompt_id" not in queued:
        raise RuntimeError(f"queue rejected: {json.dumps(queued)[:500]}")
    prompt_id = queued["prompt_id"]
    started = time.time()
    while time.time() - started < timeout:
        history = api(f"/history/{prompt_id}")
        if prompt_id not in history:
            time.sleep(0.25)
            continue
        entry = history[prompt_id]
        status = entry.get("status") or {}
        if status.get("status_str") == "error":
            messages = [item for item in status.get("messages", []) if item[0] == "execution_error"]
            raise RuntimeError(json.dumps(messages)[:800])
        if status.get("completed") or entry.get("outputs"):
            return {
                "prompt_id": prompt_id,
                "total_s": round(time.time() - started, 2),
                "history": entry,
            }
        time.sleep(0.25)
    raise RuntimeError(f"timeout after {timeout}s waiting for {prompt_id}")
