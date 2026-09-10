#!/usr/bin/env bash
# Smoke: 1-seed coco → validate OK. Requires Comfy up. Not for CI.
# Usage: tools/synth_dataset/scripts/smoke_coco_validate.sh <seed.png> [ontology.json] [run-id]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

SEED="${1:?usage: $0 <seed.png> [ontology.json] [run-id]}"
ONTOLOGY="${2:-tools/synth_dataset/ontologies/construction_ppe.json}"
RUN_ID="${3:-smoke_p2}"
PY="${PY:-./venv/bin/python}"

"$PY" -u tools/synth_dataset/run_multiangle_coco.py coco \
  --image "$SEED" \
  --source-coco "$ONTOLOGY" \
  --out-root data/synth_runs \
  --run-id "$RUN_ID"

"$PY" tools/synth_dataset/run_multiangle_coco.py validate \
  "data/synth_runs/${RUN_ID}/coco/_annotations.coco.json"

echo "smoke OK: data/synth_runs/${RUN_ID}/coco/_annotations.coco.json"
