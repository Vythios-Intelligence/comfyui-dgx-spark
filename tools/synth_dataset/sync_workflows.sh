#!/usr/bin/env bash
# List / verify ComfyUI workflows at the shared runtime root.
# Workflows are NOT stored in this git repo — edit only under:
#   /srv/vythios/shared/comfy/user/default/workflows/
set -euo pipefail

COMFY_WF="${COMFY_WORKFLOWS_DIR:-/srv/vythios/shared/comfy/user/default/workflows}"

# Expected synth / Isaac-related workflows (informational).
EXPECTED=(
  sam3_label.json
  multiangle_qwen_edit_2511.json
  equirect_pano_v1.json
)

usage() {
  cat <<EOF
Usage: $(basename "$0") [status|list]

  status  Show expected workflows and whether they exist under shared
  list    List all *.json under shared

Runtime (only place to edit / load): $COMFY_WF
EOF
}

_validate() {
  if [[ ! -d "$COMFY_WF" ]]; then
    echo "ERROR: Comfy workflows dir missing: $COMFY_WF" >&2
    exit 1
  fi
  case "$COMFY_WF" in
    /srv/vythios/shared/comfy/user/default/workflows|/srv/vythios/shared/comfy/user/default/workflows/) ;;
    *)
      if [[ -z "${COMFY_WORKFLOWS_DIR:-}" ]]; then
        echo "ERROR: refusing unexpected COMFY_WF=$COMFY_WF" >&2
        exit 1
      fi
      ;;
  esac
}

cmd_status() {
  _validate
  printf '%-36s %-10s %-22s\n' "file" "present" "mtime"
  for f in "${EXPECTED[@]}"; do
    local c="$COMFY_WF/$f" present="no" mt="-"
    if [[ -f "$c" ]]; then
      present="yes"
      mt="$(date -r "$c" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || stat -c '%y' "$c" | cut -d. -f1)"
    elif [[ -L "$c" ]]; then
      present="symlink"
      mt="$(readlink "$c")"
    fi
    printf '%-36s %-10s %-22s\n' "$f" "$present" "$mt"
  done
  echo
  echo "Runtime: $COMFY_WF"
}

cmd_list() {
  _validate
  echo "$COMFY_WF"
  ls -1 "$COMFY_WF"/*.json 2>/dev/null | xargs -r -n1 basename || echo "(no json)"
}

main() {
  local op="${1:-status}"
  case "$op" in
    status) cmd_status ;;
    list) cmd_list ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown op $op" >&2; usage; exit 2 ;;
  esac
}

main "$@"
