#!/usr/bin/env bash
set -euo pipefail

SKILL_NAME="voicestudio-hyperframes-pipeline"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-}"

if [[ "$TARGET" == "--target" ]]; then
  TARGET="${2:-}"
fi

if [[ -z "$TARGET" ]]; then
  echo "Usage: ./install.sh --target <antigravity|claude|opencode|codex|all>"
  exit 1
fi

install_to() {
  local dest_root="$1"
  local dest="$dest_root/$SKILL_NAME"
  mkdir -p "$dest_root"
  rm -rf "$dest"
  ln -s "$SRC_DIR" "$dest"
  echo "Installed skill -> $dest (symlink -> $SRC_DIR)"
}

case "$TARGET" in
  antigravity) install_to "$HOME/.gemini/config/skills" ;;
  claude)      install_to "$HOME/.claude/skills" ;;
  opencode)    install_to "$HOME/.config/opencode/skills" ;;
  codex)       install_to "$HOME/.codex/skills" ;;
  all)
    install_to "$HOME/.gemini/config/skills"
    install_to "$HOME/.claude/skills"
    install_to "$HOME/.config/opencode/skills"
    install_to "$HOME/.codex/skills"
    ;;
  *)
    echo "Unknown target: $TARGET"
    echo "Supported targets: antigravity, claude, opencode, codex, all"
    exit 1
    ;;
esac
