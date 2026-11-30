# VoiceStudio + Faster-Whisper + HyperFrames Pipeline

A **100% local, zero-API-cost, deterministic automated video production pipeline** and **cross-agent AI Skill** (compatible with **Antigravity**, **Claude Code**, **OpenCode**, **Codex**, and standalone CLI).

Built to orchestrate **voice-cloned neural TTS**, **word-level forced alignment**, and **frame-accurate HTML/GSAP video rendering** on a single **8 GB consumer GPU** with **zero OOM failures**.

---

## Architecture

```mermaid
flowchart TD
    A["scenes.json<br/>(display_text + phonetic tts_text)"] --> B["Stage 1: scripts/run_tts.py<br/>VoiceStudio + VoxCPM2 (Apache-2.0)"]
    B -->|"Stop daemon -> Offload base_lm -> Stream VAE (~5.5 GB VRAM)<br/>Exit worker (100% VRAM freed) -> FFmpeg -16 LUFS"| C["assets/voice/s1..sN.wav<br/>(44.1 kHz Mono PCM)"]
    C --> D["Stage 2: scripts/run_align.py<br/>Faster-Whisper large-v3-turbo (CPU int8 · 0 MB VRAM)"]
    D -->|"difflib token alignment + optional outro stitch"| E["assets/transcript.json<br/>(scene timings + word timestamps)"]
    E --> F["Stage 3: Project Composition Builder<br/>HTML + CSS + GSAP + Karaoke Captions"]
    F --> G["Stage 4: Automated QA Gate<br/>hyperframes check + visual contact-sheet snapshots"]
    G --> H["Stage 5: Deterministic Render<br/>hyperframes render -> 1080x1920 30fps MP4"]
    H --> I["Live Studio Preview<br/>hyperframes preview --background"]
```

## Key Engineering Highlights

- **8 GB Consumer GPU VRAM Safety (`~5.5 GB` peak, 0 OOM)**:
  - Automatically reads the saved voice profile from VoiceStudio (`voicestudio voices list --json`) and immediately stops the auto-spawned VoiceStudio daemon before loading PyTorch weights.
  - Temporarily offloads `base_lm` to CPU during `build_prompt_cache`, caps KV cache (`--max-len 1024`), and streams AudioVAE decoding.
  - Exits the TTS worker process before downstream stages so **100% of GPU VRAM is freed** for headless Chromium GPU rendering.
- **Hybrid GPU/CPU Scheduling (`0 MB VRAM` Alignment)**:
  - Runs `faster-whisper-large-v3-turbo-ct2` purely on CPU (`int8`) via `uv run --with faster-whisper --with "av<14"` (preventing PyAV 14+ `metadata_errors` regressions).
  - Maps Whisper timestamps back onto exact `display_text` tokens so karaoke captions keep accurate technical spelling while TTS uses phonetic hints.
- **Commercial-Safe & Privacy-First**:
  - Defaults to Apache-2.0 **VoxCPM2** (avoiding CC-BY-NC engines for monetized content).
  - 100% offline/local — zero cloud TTS or video rendering API fees, and voice samples never leave your machine.
- **Automated Quality Gate**:
  - Normalizes all narration clips to **-16 LUFS** (`44.1 kHz` mono PCM).
  - Runs `hyperframes check` (lint, runtime, layout, motion, contrast, craft, audio) and captures a visual contact-sheet snapshot before rendering the final MP4.

### Measured Benchmarks (RTX 3060 Ti 8 GB · 2m 15s 1080×1920 30fps Video)

| Stage | Device | Peak VRAM | Duration |
| :--- | :--- | :---: | :---: |
| VoiceStudio + VoxCPM2 (7 scenes, 1 continuous take/scene) | GPU (`bf16`) | **~5.50 GB** | ~90 s |
| Faster-Whisper `large-v3-turbo-ct2` alignment | CPU (`int8`) | **0 MB** | ~25 s |
| HyperFrames GPU render (4,100+ frames, 6 workers, CRF 16) | GPU + CPU | ~1.5 GB | **~36 s** |
| **Total End-to-End** | **100% Local** | **< 6 GB** | **~2.5–3 min** |

---

## Cross-Agent Installation (Antigravity, Claude Code, OpenCode, Codex)

This repository follows the open **Agent Skills (`SKILL.md`)** convention so it works seamlessly across AI coding agents:

```bash
git clone https://github.com/prakoso-id/voicestudio-hyperframes-pipeline.git
cd voicestudio-hyperframes-pipeline

# Install into your preferred agent(s):
./install.sh --target antigravity   # ~/.gemini/config/skills/voicestudio-hyperframes-pipeline
./install.sh --target claude        # ~/.claude/skills/voicestudio-hyperframes-pipeline
./install.sh --target opencode      # ~/.config/opencode/skills/voicestudio-hyperframes-pipeline
./install.sh --target codex         # ~/.codex/skills/voicestudio-hyperframes-pipeline
./install.sh --target all           # Install into all supported agents
```

---

## Standalone CLI Usage

### Prerequisites
- [VoiceStudio](https://voicestudio.ai) installed locally with a saved voice profile and the Apache-2.0 `voxcpm2` engine.
- [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).
- Node.js + [HyperFrames](https://hyperframes.heygen.com) (`npx hyperframes`).
- `ffmpeg` and `ffprobe` on `PATH`.

### 1. Prepare `scenes.json`
See [`examples/scenes.example.json`](examples/scenes.example.json):
```json
[
  {
    "id": "s1",
    "seed": 101,
    "display_text": "Python has a GIL, so only one thread executes bytecode at a time.",
    "tts_text": "Python has a G-I-L, so only one thread executes bytecode at a time."
  }
]
```

### 2. Run End-to-End Orchestrator
```bash
python3 scripts/run_pipeline.py \
  --project /path/to/your-hyperframes-project \
  --scenes /path/to/your-hyperframes-project/assets/scenes_script.json \
  --voice "your-voice-profile" \
  --builder /path/to/your-hyperframes-project/scripts/build_video.py \
  --output renders/final.mp4 \
  --language en \
  --start-preview
```

### 3. Run Individual Stages
```bash
# Stage 1: TTS only (or re-synthesize a single scene with a new seed)
SEED=205 ~/.omnivoice/engines/voxcpm2/voxcpm2/.venv/bin/python scripts/run_tts.py \
  --project /path/to/project \
  --scenes /path/to/scenes.json \
  --voice "your-voice-profile" \
  --only s3

# Stage 2: CPU word-level alignment only (0 MB VRAM)
uv run --with faster-whisper --with "av<14" python3 scripts/run_align.py \
  --project /path/to/project \
  --scenes /path/to/scenes.json \
  --language en
```

---

## License

MIT License — see [LICENSE](LICENSE).
