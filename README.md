# VoiceStudio + Faster-Whisper + HyperFrames Pipeline

A **100% local, zero-API-cost, deterministic video production pipeline** and **universal AI Coding Agent Skill**.

Combine **local voice cloning** ([VoiceStudio](https://voicestudio.ai) + Apache-2.0 **VoxCPM2**), **word-level forced alignment** (**Faster-Whisper** CPU `int8`), and **frame-accurate HTML/CSS/GSAP video rendering** ([HyperFrames](https://hyperframes.heygen.com)) on a single **8 GB consumer GPU** with **zero OOM failures** — while leaving visual style, aspect ratio (`9:16`, `16:9`, `1:1`, `4:5`), and motion completely open to your creativity.

---

## One-Prompt Usage (Works in Any Coding Agent)

Once installed, simply prompt your coding agent in any language:

> **"Use `voicestudio-hyperframes-pipeline` to create a 9:16 video about Python's GIL vs Asyncio using voice profile `my-voice`."**

*(Bahasa Indonesia)*:
> **"Pakai skill `voicestudio-hyperframes-pipeline`, buatkan video 9:16 tentang Python GIL vs Asyncio menggunakan profil suara `suara-saya`."**

Your coding agent automatically handles script writing, phonetic hints, local voice-cloned synthesis, word-level timestamp alignment, custom HTML/CSS/GSAP scene design, visual QA checks, and deterministic MP4 rendering.

---

## Why This Exists (Why Not Just Ask AI From Scratch?)

If you own a 24 GB RTX 4090, pay for cloud TTS/video APIs, or only want to make a single one-off clip, you don't need this repository — you can ask an LLM to glue a script together once and move on.

However, if you ask an AI coding agent **from scratch** to *"build a local voice-cloned video with word-level captions and render it in HyperFrames on an 8 GB GPU"*, it almost always hits the same **5 integration walls**, burning an hour of debugging and tens of thousands of tokens per session:

1. **Cascading CUDA OOMs on 8 GB GPUs**: LLMs load VoxCPM2 + Whisper on GPU in the same process, don't know that `voicestudio voices list` silently spawns a background daemon holding VRAM, and don't offload `base_lm` to CPU during `build_prompt_cache` — crashing RTX 3060/4060 cards immediately.
2. **Pronunciation vs. Caption Spelling Dilemma (`GIL` vs. `G-I-L`)**: Write `Asyncio` and TTS mispronounces it; write `A-sync-I-O` and on-screen captions look broken. Without forced token re-alignment back to `display_text`, you can't have both natural speech and clean technical captions.
3. **Hidden Dependency & Licensing Traps**: Unpinned `faster-whisper` pulls `PyAV >= 14` (`TypeError: metadata_errors`), and default local voice engines often carry **CC-BY-NC** licenses (unsafe for monetized YouTube/TikTok/Reels) instead of Apache-2.0 **VoxCPM2**.
4. **Silent Audio & Drifting Captions in HyperFrames**: Without explicit rules (`id` required on `<audio>`, `audio_start` vs. `scene_start` padding, `local_start` vs. global `start`), first-attempt AI renders frequently come out muted or 250–500 ms out of sync.
5. **Zero Consistency Across Episode 2..50**: Re-prompting from scratch reinvents a different brittle script every time instead of giving your agent a deterministic `-16 LUFS` pipeline so 100% of its token budget goes into **designing your video**, not debugging audio plumbing.

### Who Is This For?
- **Tech Creators & Indie Hackers** producing recurring Shorts, Reels, TikToks, or explainers in their own cloned voice at **$0/month API cost**.
- **8–12 GB Consumer GPU Owners** who want fast neural voice cloning + GPU video rendering (`< 6 GB` peak VRAM, ~2.5–3 min end-to-end) without cloud GPUs.
- **Privacy-Conscious Developers** who want biometric voice samples to stay 100% offline on their own machine while working inside any AI coding agent.

---

## Architecture (2-Phase 8 GB VRAM-Safe Lifecycle)

```mermaid
flowchart TD
    P["User Prompt<br/>(Format + Topic + Voice Profile)"] --> S["scenes.json<br/>(display_text + phonetic tts_text)"]
    S --> T["Phase A1: scripts/run_tts.py<br/>VoiceStudio + VoxCPM2 (~5.5 GB VRAM -> exits to free 100% VRAM)"]
    T -->|"44.1 kHz Mono WAV (-16 LUFS)"| W["Phase A2: scripts/run_align.py<br/>Faster-Whisper large-v3-turbo (CPU int8 · 0 MB VRAM)"]
    W -->|"Auto language + difflib alignment"| J["assets/transcript.json<br/>(exact scene durations + word timestamps)"]
    J --> C["Phase B: Creative Visuals (Agent or --builder)<br/>Any style & aspect ratio in HTML + CSS + GSAP"]
    C --> Q["Phase C1: Automated QA Gate<br/>hyperframes check + .snapshots inspection"]
    Q --> R["Phase C2: Deterministic Render<br/>hyperframes render -> MP4 + Studio Preview"]
```

## Key Engineering Highlights

- **8 GB Consumer GPU VRAM Safety (`~5.5 GB` peak, 0 OOM)**:
  - Reads saved voice profiles from VoiceStudio (`voicestudio voices list --json`) and stops any idle daemon before loading PyTorch weights.
  - Offloads `base_lm` to CPU during `build_prompt_cache`, caps KV cache (`--max-len 1024`), streams AudioVAE decoding, and exits the worker process so **100% of GPU VRAM is freed** before Chromium video rendering.
  - Gracefully falls back to Apple Silicon `mps` or `cpu` when NVIDIA CUDA is unavailable.
- **Zero-VRAM Forced Alignment (`0 MB VRAM`, Multi-Language)**:
  - Runs `faster-whisper-large-v3-turbo-ct2` on CPU (`int8`) via `uv run --with faster-whisper --with "av<14"` (preventing PyAV 14+ `metadata_errors` regressions) with automatic language detection (`--language auto`).
  - Maps Whisper timestamps back onto exact `display_text` tokens (Unicode-safe, monotonic, zero-overlap) so karaoke captions display clean technical spelling while TTS speaks natural phonetic hints.
- **Style-Agnostic & Universal Across Coding Agents**:
  - Zero opinionated visual templates — works for `9:16` Shorts/Reels/TikTok, `16:9` YouTube explainers, `1:1` feeds, kinetic typography, diagrams, or custom brand styles.
  - Ships with both [`SKILL.md`](SKILL.md) and [`AGENTS.md`](AGENTS.md) plus a multi-agent installer supporting `~/.agents/skills`, Claude Code, Cursor, Windsurf, Google Antigravity, OpenCode, OpenAI Codex, Cline, Roo Code, and GitHub Copilot.
- **Commercial-Safe & Privacy-First**:
  - Uses Apache-2.0 **VoxCPM2** by default (safe for monetized content) and runs 100% locally — voice samples never leave your machine.

### Measured Benchmarks (RTX 3060 Ti 8 GB · 2m 15s 1080×1920 30fps Video)

| Stage | Device | Peak VRAM | Duration |
| :--- | :--- | :---: | :---: |
| VoiceStudio + VoxCPM2 (7 scenes, 1 continuous take/scene) | GPU (`bf16`) | **~5.50 GB** | ~90 s |
| Faster-Whisper `large-v3-turbo-ct2` alignment | CPU (`int8`) | **0 MB** | ~25 s |
| HyperFrames GPU render (4,100+ frames, 6 workers, CRF 16) | GPU + CPU | ~1.5 GB | **~36 s** |
| **Total End-to-End** | **100% Local** | **< 6 GB** | **~2.5–3 min** |

---

## Installation (Universal Coding Agents)

### Option A: Universal `npx skills` CLI
```bash
npx skills add prakoso-id/voicestudio-hyperframes-pipeline
```

### Option B: Git Clone + `install.sh`
```bash
git clone https://github.com/prakoso-id/voicestudio-hyperframes-pipeline.git
cd voicestudio-hyperframes-pipeline

# Install into all supported coding agents at once:
./install.sh --target all

# Or pick a specific agent / custom directory:
./install.sh --target agents       # ~/.agents/skills (Universal standard)
./install.sh --target claude       # ~/.claude/skills
./install.sh --target cursor       # ~/.cursor/skills
./install.sh --target windsurf     # ~/.codeium/windsurf/skills
./install.sh --target antigravity  # ~/.gemini/config/skills
./install.sh --target opencode     # ~/.config/opencode/skills
./install.sh --target codex        # ~/.codex/skills
./install.sh --target cline        # ~/.cline/skills
./install.sh --target roo          # ~/.roo/skills
./install.sh --target copilot      # ~/.copilot/skills
./install.sh --dir /custom/skills  # Any custom agent skills folder
```

---

## Prerequisites & Preflight Check (`--doctor`)

### Prerequisites
- [VoiceStudio](https://voicestudio.ai) installed locally with at least one saved voice profile and the Apache-2.0 `voxcpm2` engine downloaded.
- [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).
- Node.js + [HyperFrames](https://hyperframes.heygen.com) (`npx hyperframes`).
- `ffmpeg` and `ffprobe` on `PATH`.

### Verify Your Setup in 2 Seconds
```bash
python3 scripts/run_pipeline.py --doctor --voice "your-voice-profile"
```

---

## Standalone CLI Usage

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

### 2. Two-Phase Workflow (Audio First $\rightarrow$ Visuals $\rightarrow$ Render)
```bash
# Phase A: Generate -16 LUFS WAVs + word-level assets/transcript.json
python3 scripts/run_pipeline.py \
  --project /path/to/video-project \
  --scenes /path/to/video-project/assets/scenes.json \
  --voice "your-voice-profile" \
  --audio-only

# Phase B: Build index.html & compositions/*.html synced to assets/transcript.json

# Phase C: Run HyperFrames check + snapshots + deterministic MP4 render
python3 scripts/run_pipeline.py \
  --project /path/to/video-project \
  --render-only \
  --output renders/final.mp4 \
  --start-preview
```

### 3. Single-Command Orchestrator (With Optional `--builder` Script)
```bash
python3 scripts/run_pipeline.py \
  --project /path/to/video-project \
  --scenes /path/to/video-project/assets/scenes.json \
  --voice "your-voice-profile" \
  --builder /path/to/video-project/scripts/build_video.py \
  --output renders/final.mp4 \
  --language auto \
  --start-preview
```

### 4. Run Tests
```bash
python3 -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
