---
name: voicestudio-hyperframes-pipeline
description: >-
  Local-first, zero-API-cost automated video production pipeline bridging
  VoiceStudio (VoxCPM2 Apache-2.0 voice cloning), Faster-Whisper (CPU int8
  word-level forced alignment, 0 MB VRAM), and HyperFrames (deterministic
  HTML/CSS/GSAP video rendering + QA gate). Visual style and aspect ratio are
  100% open to user creativity. Safe for 8 GB consumer GPUs. Compatible with
  any AI coding agent.
---

# VoiceStudio + Faster-Whisper + HyperFrames Pipeline (`voicestudio-hyperframes-pipeline`)

Use this skill whenever asked to create or render a **local, zero-API-cost video** combining:
1. **VoiceStudio (`voxcpm2`, Apache-2.0)** — local voice-cloned narration (commercial-safe, ~5.5 GB peak VRAM on 8 GB GPUs).
2. **Faster-Whisper (`large-v3-turbo-ct2`, CPU `int8`)** — word-level forced alignment (`0 MB VRAM`, auto language detection).
3. **HyperFrames (`HTML + CSS + GSAP + FFmpeg`)** — frame-accurate deterministic rendering in any format (`9:16`, `16:9`, `1:1`, `4:5`) and any creative visual style.

> **Important Path Rule**: All helper scripts (`scripts/run_pipeline.py`, `scripts/run_tts.py`, `scripts/run_align.py`) live inside **the same folder as this `SKILL.md` file**. Resolve the absolute directory path of this `SKILL.md` (referred to below as `<SKILL_ROOT>`) before running commands — never rely on an unset `$SKILL_DIR` environment variable.

---

## Autonomous Workflow (From 1 User Prompt to Final MP4)

Because natural voiceover duration is only known **after** TTS synthesis, always execute a new video in **two phases** (Audio & Timing first $\rightarrow$ Creative Visuals & Render second):

### Step 0: Preflight Check (`--doctor`)
Verify local prerequisites (`ffmpeg`, `uv`, `voicestudio`, `voxcpm2`, `hyperframes`) and confirm the requested `<voice-profile>` exists:
```bash
python3 "<SKILL_ROOT>/scripts/run_pipeline.py" --doctor --voice "<voice-profile>"
```

### Step 1: Scaffold Project & Write `assets/scenes.json`
1. Resolve canvas dimensions from the user's requested format:
   - `9:16` / vertical / Shorts / Reels / TikTok $\rightarrow$ `1080×1920` (`30 fps`)
   - `16:9` / landscape / YouTube $\rightarrow$ `1920×1080` (`30 fps`)
   - `1:1` / square $\rightarrow$ `1080×1080` (`30 fps`)
   - `4:5` / portrait feed $\rightarrow$ `1080×1350` (`30 fps`)
2. Create the target project directory (e.g. `npx hyperframes init <project-dir> --skip-skills` or `mkdir -p <project-dir>/assets`).
3. Write `<project-dir>/assets/scenes.json` as a JSON array of conversational scenes:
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
   - **Scene Length Rule**: Keep each scene **~25–45 words (~10–20 seconds)**. Split longer scripts into multiple scenes (`s1..sN`) so VoxCPM2 never truncates at `--max-len 1024`.
   - **`display_text` vs `tts_text`**: Keep clean spelling in `display_text` (shown in captions) and write phonetic hints for acronyms/technical terms in `tts_text` (spoken by TTS).

### Step 2 (Phase A): Synthesize Voice & Align Word Timestamps (`--audio-only`)
```bash
python3 "<SKILL_ROOT>/scripts/run_pipeline.py" \
  --project "<project-dir>" \
  --scenes "<project-dir>/assets/scenes.json" \
  --voice "<voice-profile>" \
  --language auto \
  --audio-only
```
- Automatically reads `<voice-profile>` from VoiceStudio, stops any idle VoiceStudio daemon so GPU VRAM stays under 6 GB, synthesizes `-16 LUFS` `44.1 kHz` mono WAVs (`assets/voice/s1..sN.wav`), exits the GPU worker (**100% VRAM freed**), and runs CPU `int8` Faster-Whisper (`0 MB VRAM`) to produce `<project-dir>/assets/transcript.json`.

### Step 3 (Phase B): Build Creative HTML/CSS/GSAP Compositions Synced to `transcript.json`
Visual design, typography, layout, illustrations, and animations are **100% open to user creativity**.
- If the `/hyperframes` skill is available in your agent, load it for motion/visual craft; otherwise run `npx hyperframes docs format` and `npx hyperframes docs captions` for CLI format rules.
- Read `<project-dir>/assets/transcript.json`, which follows this exact schema:
  ```json
  {
    "total_duration": 35.485,
    "scenes": [
      {
        "id": "s1",
        "scene_start": 0.0,
        "audio_start": 0.25,
        "audio_duration": 17.151,
        "scene_duration": 17.851,
        "text": "Python has a GIL..."
      }
    ],
    "words": [
      {
        "scene": "s1",
        "text": "Python",
        "local_start": 0.25,
        "local_end": 0.61,
        "start": 0.25,
        "end": 0.61
      }
    ]
  }
  ```
- **5 Mandatory HyperFrames Wiring Rules (Prevent Audio Mute & Caption Drift)**:
  1. **Root `#root` (`index.html`)**: Set `data-composition-id="main"`, `data-width="<W>"`, `data-height="<H>"`, `data-fps="30"`, `data-duration="<total_duration>"`, and register a paused GSAP timeline: `window.__timelines = window.__timelines || {}; window.__timelines["main"] = mainTl;`.
  2. **Scene Hosts (`index.html`)**: Mount each scene using **`scene_start`** and **`scene_duration`**:
     ```html
     <div id="host-s1" class="clip" data-start="0.0" data-duration="17.851" data-composition-id="s1" data-composition-src="compositions/s1.html"></div>
     ```
  3. **Voiceover `<audio>` Tags (`index.html`)**: Every `<audio>` **must have a unique `id`** (otherwise HyperFrames omits it from the mix!) and **must use `audio_start` and `audio_duration`** (not `scene_start`, which includes `pad_head`):
     ```html
     <audio id="vo-s1" src="assets/voice/s1.wav" data-start="0.25" data-duration="17.151" data-volume="1.0"></audio>
     ```
  4. **Scene Sub-Compositions (`compositions/s1.html`)**: Wrap `<style>`, `<div id="root">`, and `<script>` inside `<template>`, register `window.__timelines["s1"] = tl`, and trigger scene animations using **`local_start` / `local_end`** (time relative to `scene_start`). Never use `Date.now()`, unseeded `Math.random()`, timers, or `repeat: -1`.
  5. **Karaoke / Timed Captions (`compositions/captions.html`)**: If mounting a root-spanning caption track (`data-start="0" data-duration="<total_duration>" data-track-kind="captions"`), use global **`start` / `end`** on each word/cue.

### Step 4 (Phase C): Automated QA Gate, Visual Inspection & Render (`--render-only`)
```bash
python3 "<SKILL_ROOT>/scripts/run_pipeline.py" \
  --project "<project-dir>" \
  --render-only \
  --output renders/final.mp4 \
  --start-preview
```
- Runs `hyperframes check`, captures visual frames at 80% of each scene into `<project-dir>/.snapshots/`, renders `renders/final.mp4`, and starts `hyperframes preview --background`.
- **Always visually inspect `<project-dir>/.snapshots/`** and fix any layout clipping, overlap, or contrast issues before delivering the final MP4.

---

## Targeted Re-runs & Advanced Flags

### Re-synthesize a Single Scene with a New Seed
```bash
SEED=205 "${VOXCPM2_PYTHON:-$HOME/.omnivoice/engines/voxcpm2/voxcpm2/.venv/bin/python}" \
  "<SKILL_ROOT>/scripts/run_tts.py" \
  --project "<project-dir>" \
  --scenes "<project-dir>/assets/scenes.json" \
  --voice "<voice-profile>" \
  --only s2

uv run --with faster-whisper --with "av<14" python3 \
  "<SKILL_ROOT>/scripts/run_align.py" \
  --project "<project-dir>" \
  --scenes "<project-dir>/assets/scenes.json" \
  --language auto
```

### Single-Command Run with a Custom Builder Script
If the project generates HTML compositions via a Python builder script (`--builder`), run all 5 stages in one command:
```bash
python3 "<SKILL_ROOT>/scripts/run_pipeline.py" \
  --project "<project-dir>" \
  --scenes "<project-dir>/assets/scenes.json" \
  --voice "<voice-profile>" \
  --builder "<project-dir>/scripts/build_video.py" \
  --output renders/final.mp4
```

### Append an Optional Reusable Outro
Pass both `--outro-wav /path/to/outro.wav` and `--outro-meta /path/to/outro_meta.json` together to `run_pipeline.py` or `run_align.py`.

---

## Critical Rules
1. **Never skip stopping idle VoiceStudio daemons on 8 GB GPUs** — `run_tts.py` automatically stops the auto-spawned daemon after reading the voice profile so VoxCPM2 stays safely around `~5.5 GB` VRAM. Pass `--restart-voicestudio` to `run_pipeline.py` if the user wants the background backend warmed back up afterward.
2. **Always pin `av<14`** when invoking `faster-whisper` via `uv` to avoid the PyAV 14+ `metadata_errors` `TypeError`.
3. **Respect commercial licensing**: default to Apache-2.0 `voxcpm2` for monetized/commercial videos; avoid CC-BY-NC engines unless strictly non-commercial.
