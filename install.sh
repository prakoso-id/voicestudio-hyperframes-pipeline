#!/usr/bin/env bash
set -euo pipefail

SKILL_NAME="voicestudio-hyperframes-pipeline"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage:
  ./install.sh --target <agents|antigravity|claude|cursor|windsurf|opencode|codex|cline|roo|copilot|all>
  ./install.sh --dir </custom/path/to/skills>

Targets:
  agents       ~/.agents/skills        (Universal Agent Skills standard)
  antigravity  ~/.gemini/config/skills (Google Antigravity)
  claude       ~/.claude/skills        (Claude Code)
  cursor       ~/.cursor/skills        (Cursor)
  windsurf     ~/.codeium/windsurf/skills (Windsurf)
  opencode     ~/.config/opencode/skills (OpenCode)
  codex        ~/.codex/skills         (OpenAI Codex)
  cline        ~/.cline/skills         (Cline)
  roo          ~/.roo/skills           (Roo Code)
  copilot      ~/.copilot/skills       (GitHub Copilot)
  all          Install into all supported agent directories above
EOF
}

TARGET=""
CUSTOM_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      TARGET="${2:-}"
      shift 2
      ;;
    --dir)
      CUSTOM_DIR="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      if [[ -z "$TARGET" ]]; then
        TARGET="$1"
        shift
      else
        echo "Unknown argument: $1" >&2
        usage >&2
        exit 1
      fi
      ;;
  esac
done

install_to() {
  local dest_root="$1"
  local dest="$dest_root/$SKILL_NAME"
  mkdir -p "$dest_root"

  local src_real dest_real
  src_real="$(realpath "$SRC_DIR")"
  dest_real="$(realpath -m "$dest")"

  if [[ "$src_real" == "$dest_real" ]]; then
    echo "Already located in $dest (skipping symlink to prevent self-deletion)"
    return 0
  fi

  rm -rf "$dest"
  ln -s "$SRC_DIR" "$dest"
  echo "Installed skill -> $dest (symlink -> $SRC_DIR)"
}

if [[ -n "$CUSTOM_DIR" ]]; then
  install_to "$CUSTOM_DIR"
  exit 0
fi

if [[ -z "$TARGET" ]]; then
  usage >&2
  exit 1
fi

case "$TARGET" in
  agents|universal) install_to "$HOME/.agents/skills" ;;
  antigravity)      install_to "$HOME/.gemini/config/skills" ;;
  claude)           install_to "$HOME/.claude/skills" ;;
  cursor)           install_to "$HOME/.cursor/skills" ;;
  windsurf)         install_to "$HOME/.codeium/windsurf/skills" ;;
  opencode)         install_to "$HOME/.config/opencode/skills" ;;
  codex)            install_to "$HOME/.codex/skills" ;;
  cline)            install_to "$HOME/.cline/skills" ;;
  roo)              install_to "$HOME/.roo/skills" ;;
  copilot)          install_to "$HOME/.copilot/skills" ;;
  all)
    install_to "$HOME/.agents/skills"
    install_to "$HOME/.gemini/config/skills"
    install_to "$HOME/.claude/skills"
    install_to "$HOME/.cursor/skills"
    install_to "$HOME/.codeium/windsurf/skills"
    install_to "$HOME/.config/opencode/skills"
    install_to "$HOME/.codex/skills"
    install_to "$HOME/.cline/skills"
    install_to "$HOME/.roo/skills"
    install_to "$HOME/.copilot/skills"
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    usage >&2
    exit 1
    ;;
esac
