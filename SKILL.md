---
name: voicestudio-hyperframes-pipeline
description: >-
  Local-first, zero-API-cost automated video production pipeline orchestrating
  VoiceStudio (VoxCPM2 Apache-2.0 voice cloning), Faster-Whisper (CPU int8
  word-level forced alignment, 0 MB VRAM), and HyperFrames (deterministic
  HTML/CSS/GSAP video rendering + QA gate). Designed for 8 GB consumer GPUs
  with zero OOM failures. Compatible with Antigravity, Claude Code, OpenCode,
  and Codex.
---

# VoiceStudio + Faster-Whisper + HyperFrames Pipeline (`voicestudio-hyperframes-pipeline`)

Use this skill whenever orchestrating a **100% local, zero-API-cost, deterministic video production pipeline** that combines:
1. **VoiceStudio (`voxcpm2`, Apache-2.0)** — local voice-cloned narration (commercial-safe, 8 GB VRAM-safe).
2. **Faster-Whisper (`large-v3-turbo-ct2`, CPU `int8`)** — word-level forced alignment for karaoke captions & cue-synced animations (`0 MB VRAM`).
3. **HyperFrames (`HTML + CSS + GSAP + FFmpeg`)** — frame-accurate deterministic rendering, automated quality checks (`lint`, `runtime`, `layout`, `motion`, `contrast`, `craft`, `audio`), visual contact-sheet snapshots, and live Studio preview.

## Prerequisites
- **VoiceStudio** installed locally with at least one saved voice profile (e.g., `voicestudio voices list --json`) and the Apache-2.0 `voxcpm2` engine downloaded.
- **uv** (`https://docs.astral.sh/uv/`) for isolated CPU `faster-whisper` execution (`uv run --with faster-whisper --with "av<14"`).
- **Node.js + HyperFrames** (`npx hyperframes` or bundled plugin CLI).
- **FFmpeg / FFprobe** on `PATH`.
- **NVIDIA GPU (≥ 8 GB VRAM)** for VoxCPM2 synthesis & GPU-accelerated Chromium capture.

## Pipeline Architecture (8 GB VRAM-Safe Lifecycle)

```text
scenes.json
  │
  ▼ [1] scripts/run_tts.py  (VoxCPM2 · GPU ~5.5 GB peak -> exits to free 100% VRAM)
  │     • Reads voice ref_wav + ref_text via `voicestudio voices list --json`
  │     • Immediately stops auto-spawned VoiceStudio daemon (`voicestudio stop`)
  │       so GPU VRAM is 100% free before loading PyTorch weights
  │     • Offloads base_lm to CPU during `build_prompt_cache`
  │     • Generates 1 continuous take per scene (`cfg=1.6, steps=16, max_len=1024, streaming=True`)
  │     • Trims silence + normalizes to -16 LUFS, 44.1 kHz mono PCM via FFmpeg
  │
  ▼ [2] scripts/run_align.py  (Faster-Whisper · CPU int8 · 0 MB VRAM)
  │     • Runs via `uv run --with faster-whisper --with "av<14"` (avoids PyAV 14+ regression)
  │     • Aligns Whisper word timestamps back to exact `display_text` tokens
  │     • Optionally stitches a reusable outro WAV + metadata JSON
  │     • Emits `assets/transcript.json` (scene timings + per-word local/global timestamps)
  │
  ▼ [3] Project Builder (`scripts/build_video.py`)
  │     • Generates `index.html`, `compositions/s1..sN.html`, `compositions/captions.html`
  │     • Syncs animation cues directly to word timestamps in `assets/transcript.json`
  │
  ▼ [4] HyperFrames QA Gate & Render (`scripts/run_pipeline.py`)
        • `hyperframes check --json` (0 errors across lint/runtime/layout/motion/contrast/audio)
        • `hyperframes snapshot --at ...` (visual contact sheet inspection before render)
        • `hyperframes render --output renders/<slug>-final.mp4`
        • Optional handoff: starts `hyperframes preview --background` + restarts `voicestudio`
```

## Quick Commands

All scripts live in `scripts/` inside this skill folder (`SKILL_DIR`).

### 1. Run Voiceover Synthesis Only (8 GB VRAM-Safe)
```bash
"${VOXCPM2_PYTHON:-$HOME/.omnivoice/engines/voxcpm2/voxcpm2/.venv/bin/python}" \
  "$SKILL_DIR/scripts/run_tts.py" \
  --project /path/to/video-project \
  --scenes /path/to/video-project/assets/scenes_script.json \
  --voice "your-voice-profile"
```
To re-synthesize a single scene with a new seed:
```bash
SEED=405 "${VOXCPM2_PYTHON:-$HOME/.omnivoice/engines/voxcpm2/voxcpm2/.venv/bin/python}" \
  "$SKILL_DIR/scripts/run_tts.py" \
  --project /path/to/video-project \
  --scenes /path/to/video-project/assets/scenes_script.json \
  --voice "your-voice-profile" \
  --only s3
```

### 2. Run CPU Word-Level Alignment (`0 MB VRAM`)
```bash
uv run --with faster-whisper --with "av<14" python3 \
  "$SKILL_DIR/scripts/run_align.py" \
  --project /path/to/video-project \
  --scenes /path/to/video-project/assets/scenes_script.json \
  --language id
```
With an optional reusable outro:
```bash
uv run --with faster-whisper --with "av<14" python3 \
  "$SKILL_DIR/scripts/run_align.py" \
  --project /path/to/video-project \
  --scenes /path/to/video-project/assets/scenes_script.json \
  --language id \
  --outro-wav /path/to/outro.wav \
  --outro-meta /path/to/outro_meta.json
```

### 3. Run Full End-to-End Orchestrator
```bash
python3 "$SKILL_DIR/scripts/run_pipeline.py" \
  --project /path/to/video-project \
  --scenes /path/to/video-project/assets/scenes_script.json \
  --voice "your-voice-profile" \
  --builder /path/to/video-project/scripts/build_video.py \
  --output renders/final.mp4 \
  --language id \
  --start-preview
```

## Critical Rules for Agents
1. **Always write conversational narration** (`display_text` for clean captions + `tts_text` with phonetic hints for acronyms/loanwords).
2. **Never skip `voicestudio stop`** before loading VoxCPM2 on 8 GB GPUs — calling `voicestudio voices list --json` auto-spawns the VoiceStudio daemon (~140 MB VRAM), which can trigger CUDA OOM on tight 8 GB cards. `scripts/run_tts.py` handles this automatically.
3. **Always pin `av<14`** when running `faster-whisper` via `uv` to avoid the `av.open(..., metadata_errors="ignore")` `TypeError` in PyAV 14+.
4. **Always inspect `.snapshots/contact-sheet.jpg`** and verify `0` errors in `hyperframes check` before delivering the final MP4.
5. **Respect commercial licensing**: default to Apache-2.0 `voxcpm2` for commercial/monetized content; avoid CC-BY-NC engines unless strictly non-commercial.
