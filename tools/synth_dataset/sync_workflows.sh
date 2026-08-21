#!/usr/bin/env bash
# Workflows runtime source of truth:
#   /srv/vythios/shared/comfy/user/default/workflows/
#
# Edit / load / test ONLY from shared. The repo copy under
# tools/synth_dataset/workflows/ is an optional snapshot (git), not runtime.
#
#   pull   shared → repo snapshot (optional, before a commit)
#   push   repo snapshot → shared (seed / recover shared from git)
#   status compare
#   link   symlinks (NOT listed by ComfyUI — avoid)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_WF="${SCRIPT_DIR}/workflows"
COMFY_WF="${COMFY_WORKFLOWS_DIR:-/srv/vythios/shared/comfy/user/default/workflows}"

FILES=(
  sam3_count.json
  sam3_count_tiled.json
  sam3_count_twostage.json
  sam3_count_native_experimental.json
  sam3_label.json
  multiangle_qwen_edit_2511.json
)

usage() {
  cat <<EOF
Usage: $(basename "$0") <pull|push|status|link>

  pull   shared → repo snapshot (optional; for git if you want a backup)
  push   repo snapshot → shared (seed/recover; runtime remains shared afterward)
  status Show shared vs repo
  link   Symlinks shared → repo (avoid: ComfyUI does not list symlinks)

Runtime always reads: $COMFY_WF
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
  if [[ ! -f "$src" && ! -L "$src" ]]; then
    echo "  SKIP (missing source): $src"
    return 0
  fi
  local real
  real="$(readlink -f "$src")"
  install -m 664 "$real" "$dest"
  echo "  OK  $(basename "$src") → $dest"
}

cmd_link() {
  _validate_dirs
  echo "WARN: ComfyUI does not list symlinks in the workflows panel." >&2
  echo "link: $COMFY_WF → $REPO_WF"
  for f in "${FILES[@]}"; do
    local src="$REPO_WF/$f"
    local dest="$COMFY_WF/$f"
    [[ -f "$src" ]] || { echo "  SKIP missing $src"; continue; }
    rm -f "$dest"
    ln -s "$src" "$dest"
    echo "  LNK $f → $src"
  done
}

cmd_pull() {
  _validate_dirs
  echo "pull (snapshot): $COMFY_WF → $REPO_WF"
  for f in "${FILES[@]}"; do
    local src="$COMFY_WF/$f"
    if [[ -L "$src" ]]; then
      echo "  SKIP $f (symlink — convert to real file in shared first)"
      continue
    fi
    _copy_one "$src" "$REPO_WF/$f"
  done
}

cmd_push() {
  _validate_dirs
  echo "push (seed shared from repo snapshot): $REPO_WF → $COMFY_WF"
  for f in "${FILES[@]}"; do
    local dest="$COMFY_WF/$f"
    [[ -e "$dest" || -L "$dest" ]] && rm -f "$dest"
    _copy_one "$REPO_WF/$f" "$dest"
  done
  rm -f "$COMFY_WF"/*.bak_before_link
  echo "Runtime source of truth remains: $COMFY_WF"
  echo "Refresh the ComfyUI workflows panel if it was open."
}

cmd_status() {
  _validate_dirs
  printf '%-32s %-10s %-22s %-22s\n' "file" "shared_type" "shared_mtime" "repo_mtime"
  for f in "${FILES[@]}"; do
    local c="$COMFY_WF/$f" r="$REPO_WF/$f"
    local ctype="-" cinfo="-" rm="-"
    if [[ -L "$c" ]]; then
      ctype="symlink"
      cinfo="$(readlink "$c")"
    elif [[ -f "$c" ]]; then
      ctype="file"
      cinfo="$(date -r "$c" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || stat -c '%y' "$c" | cut -d. -f1)"
    fi
    [[ -f "$r" ]] && rm="$(date -r "$r" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || stat -c '%y' "$r" | cut -d. -f1)"
    printf '%-32s %-10s %-22s %-22s\n' "$f" "$ctype" "$cinfo" "$rm"
  done
}

main() {
  local op="${1:-}"
  case "$op" in
    link) cmd_link ;;
    pull) cmd_pull ;;
    push) cmd_push ;;
    status) cmd_status ;;
    -h|--help|"") usage; [[ -n "$op" ]] || exit 2; exit 0 ;;
    *) echo "ERROR: unknown op $op" >&2; usage; exit 2 ;;
  esac
}

main "$@"
