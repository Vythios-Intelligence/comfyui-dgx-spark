#!/usr/bin/env bash
# Recreate ComfyUI so entrypoint reloads custom nodes (SAM3-DGX-Spark + SynthYOLO).
# Requires docker group or sudo.
set -euo pipefail
cd /srv/vythios/shared/projects/gomez/comfyui-dgx-spark
docker compose down
docker compose up -d
echo "Waiting for ComfyUI nodes..."
for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8188/object_info/SAM3Grounding 2>/dev/null | grep -q SAM3Grounding \
    && curl -fsS http://127.0.0.1:8188/object_info/LoadSAM3Model 2>/dev/null | grep -q LoadSAM3Model \
    && curl -fsS http://127.0.0.1:8188/object_info/SaveYOLOLabels 2>/dev/null | grep -q SaveYOLOLabels; then
    echo "OK: SAM3Grounding + LoadSAM3Model + SaveYOLOLabels loaded"
    exit 0
  fi
  sleep 2
done
echo "TIMEOUT waiting for nodes (check: docker logs comfyui)" >&2
exit 1
