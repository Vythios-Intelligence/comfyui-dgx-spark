#!/usr/bin/env bash
# Single-copy synth workflows:
#   Canonical (git): tools/synth_dataset/workflows/
#   Comfy UI path:   /srv/vythios/shared/comfy/user/default/workflows/
#
# Prefer: link (shared → repo symlinks). pull/push remain escape hatches if the
# Comfy UI replaces a symlink with a real file on save.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_WF="${SCRIPT_DIR}/workflows"
COMFY_WF="${COMFY_WORKFLOWS_DIR:-/srv/vythios/shared/comfy/user/default/workflows}"

FILES=(
  sam3_count.json
  sam3_count_tiled.json
  sam3_label.json
  multiangle_qwen_edit_2511.json
)

usage() {
  cat <<EOF
Usage: $(basename "$0") <link|status|pull|push>

  link   Make Comfy paths symlinks → repo (single copy; preferred)
  status Show comfy vs repo (file/symlink/mtime)
  pull   Comfy → repo   (escape if UI broke a symlink)
  push   repo → Comfy   (copies real files; undoes link mode)

Only these files are synced:
  ${FILES[*]}

Override Comfy dir with COMFY_WORKFLOWS_DIR if needed.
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
  # Resolve symlink source to real file for copy
  local real
  real="$(readlink -f "$src")"
  install -m 664 "$real" "$dest"
  echo "  OK  $(basename "$src") → $dest"
}

cmd_link() {
  _validate_dirs
  echo "link: $COMFY_WF → $REPO_WF (symlinks)"
  for f in "${FILES[@]}"; do
    local src="$REPO_WF/$f"
    local dest="$COMFY_WF/$f"
    if [[ ! -f "$src" ]]; then
      echo "  SKIP (missing repo file): $src"
      continue
    fi
    if [[ -L "$dest" ]]; then
      local cur
      cur="$(readlink -f "$dest")"
      local want
      want="$(readlink -f "$src")"
      if [[ "$cur" == "$want" ]]; then
        echo "  OK  $f (already linked)"
        continue
      fi
    fi
    if [[ -e "$dest" || -L "$dest" ]]; then
      # Keep a one-shot backup only if dest is a regular file (not our symlink)
      if [[ -f "$dest" && ! -L "$dest" ]]; then
        local bak="${dest}.bak_before_link"
        if [[ ! -e "$bak" ]]; then
          cp -a "$dest" "$bak"
          echo "  BAK $f → $(basename "$bak")"
        fi
      fi
      rm -f "$dest"
    fi
    ln -s "$src" "$dest"
    echo "  LNK $f → $src"
  done
  echo "Comfy UI loads the repo JSON via symlink (single copy)."
}

cmd_pull() {
  _validate_dirs
  echo "pull: $COMFY_WF → $REPO_WF"
  for f in "${FILES[@]}"; do
    local src="$COMFY_WF/$f"
    local dest="$REPO_WF/$f"
    if [[ -L "$src" ]]; then
      echo "  SKIP $f (symlink; already single-copy — edit repo or use status)"
      continue
    fi
    _copy_one "$src" "$dest"
  done
}

cmd_push() {
  _validate_dirs
  echo "push: $REPO_WF → $COMFY_WF (real files; prefer 'link')"
  for f in "${FILES[@]}"; do
    local dest="$COMFY_WF/$f"
    [[ -e "$dest" || -L "$dest" ]] && rm -f "$dest"
    _copy_one "$REPO_WF/$f" "$dest"
  done
  echo "Refresh the ComfyUI workflows panel if it was open."
}

cmd_status() {
  _validate_dirs
  printf '%-32s %-10s %-22s %-22s\n' "file" "comfy_type" "comfy_target/mtime" "repo_mtime"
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
