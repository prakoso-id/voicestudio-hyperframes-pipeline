# Agent Instructions — `voicestudio-hyperframes-pipeline`

This repository provides a **100% local, zero-API-cost video production pipeline** bridging **VoiceStudio (VoxCPM2 Apache-2.0)**, **Faster-Whisper (CPU `int8`)**, and **HyperFrames (`HTML + CSS + GSAP + FFmpeg`)**.

## For Coding Agents Using This Pipeline

Read **[`SKILL.md`](./SKILL.md)** in this directory first and follow its 2-phase workflow whenever asked to generate a video:

1. **Preflight**: `python3 scripts/run_pipeline.py --doctor --voice "<voice-profile>"`
2. **Phase A (Audio + Word Timestamps)**: Write `assets/scenes.json` (~25–45 words per scene, `display_text` + phonetic `tts_text`) and run `python3 scripts/run_pipeline.py --project <dir> --scenes <dir>/assets/scenes.json --voice "<voice-profile>" --audio-only`.
3. **Phase B (Creative Visuals)**: Read `<dir>/assets/transcript.json` and create HyperFrames compositions (`index.html` + `compositions/*.html`) in the user's requested aspect ratio and visual style, following the 5 wiring rules in `SKILL.md`.
4. **Phase C (QA + Render)**: Run `python3 scripts/run_pipeline.py --project <dir> --render-only --output renders/final.mp4`, inspect `<dir>/.snapshots/`, and fix any check/visual issues before delivery.

## Developing or Modifying This Repository

- Keep zero external Python package dependencies in the orchestrator (`scripts/run_pipeline.py` uses Python stdlib only).
- Run the test suite after any script or installer change:
  ```bash
  python3 -m unittest discover -s tests -v
  ```
