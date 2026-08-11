#!/usr/bin/env bash
# Sync ONLY the synth_dataset workflow JSON files between:
#   Comfy UI (canonical): /srv/vythios/shared/comfy/user/default/workflows/
#   Repo mirror:          tools/synth_dataset/workflows/
#
# Does not touch any other cluster paths, user dirs, or workflows.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_WF="${SCRIPT_DIR}/workflows"
COMFY_WF="${COMFY_WORKFLOWS_DIR:-/srv/vythios/shared/comfy/user/default/workflows}"

# Hard whitelist — never sync anything else.
FILES=(
  sam3_count.json
  sam3_count_tiled.json
  sam3_label.json
  multiangle_qwen_edit_2511.json
)

usage() {
  cat <<EOF
Usage: $(basename "$0") <pull|push|status>

  pull   Comfy → repo   (default direction; Comfy is canonical)
  push   repo → Comfy
  status Show which side is newer for each whitelisted file

Only these files are synced:
  ${FILES[*]}

Override Comfy dir with COMFY_WORKFLOWS_DIR if needed (still only the whitelist).
EOF
}

_validate_dirs() {
  if [[ ! -d "$REPO_WF" ]]; then
    echo "ERROR: repo workflows dir missing: $REPO_WF" >&2
    exit 1
  fi
  if [[ ! -d "$COMFY_WF" ]]; then
    echo "ERROR: Comfy workflows dir missing: $COMFY_WF" >&2
    exit 1
  fi
  # Refuse path escape / unexpected locations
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

_copy_one() {
  local src="$1" dest="$2"
  if [[ ! -f "$src" ]]; then
    echo "  SKIP (missing source): $src"
    return 0
  fi
  install -m 664 "$src" "$dest"
  echo "  OK  $(basename "$src") → $dest"
}

cmd_pull() {
  _validate_dirs
  echo "pull: $COMFY_WF → $REPO_WF"
  for f in "${FILES[@]}"; do
    _copy_one "$COMFY_WF/$f" "$REPO_WF/$f"
  done
}

cmd_push() {
  _validate_dirs
  echo "push: $REPO_WF → $COMFY_WF"
  for f in "${FILES[@]}"; do
    _copy_one "$REPO_WF/$f" "$COMFY_WF/$f"
  done
  echo "Refresh the ComfyUI 'Flujos de trabajo' panel if it was open."
}

cmd_status() {
  _validate_dirs
  printf '%-32s %-22s %-22s\n' "file" "comfy_mtime" "repo_mtime"
  for f in "${FILES[@]}"; do
    local c="$COMFY_WF/$f" r="$REPO_WF/$f"
    local cm="-" rm="-"
    [[ -f "$c" ]] && cm="$(date -r "$c" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || stat -c '%y' "$c" | cut -d. -f1)"
    [[ -f "$r" ]] && rm="$(date -r "$r" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || stat -c '%y' "$r" | cut -d. -f1)"
    printf '%-32s %-22s %-22s\n' "$f" "$cm" "$rm"
  done
}

main() {
  local op="${1:-}"
  case "$op" in
    pull) cmd_pull ;;
    push) cmd_push ;;
    status) cmd_status ;;
    -h|--help|"") usage; [[ -n "$op" ]] || exit 2; exit 0 ;;
    *) echo "ERROR: unknown op $op" >&2; usage; exit 2 ;;
  esac
}

main "$@"
