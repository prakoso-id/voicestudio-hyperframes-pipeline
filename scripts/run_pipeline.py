#!/usr/bin/env python3
"""End-to-end local video pipeline orchestrator:
VoiceStudio (VoxCPM2 Apache-2.0) -> Faster-Whisper (CPU int8) -> Builder -> HyperFrames QA & Render.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent


def run_step(cmd: list[str], cwd: Path | None = None, label: str = "") -> None:
    print(f"\n==> {label or ' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def resolve_hyperframes_cmd(explicit: str | None) -> list[str]:
    if explicit:
        return shlex.split(explicit)
    env_cli = os.environ.get("HYPERFRAMES_CLI")
    if env_cli:
        return shlex.split(env_cli)
    plugin_cli = Path.home() / ".gemini/config/plugins/hyperframes/skills/hyperframes/scripts/plugin-cli.mjs"
    if plugin_cli.exists():
        return ["node", str(plugin_cli)]
    return ["npx", "hyperframes"]


def resolve_voxcpm_python(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_py = os.environ.get("VOXCPM2_PYTHON")
    if env_py:
        return env_py
    default_venv = Path.home() / ".omnivoice/engines/voxcpm2/voxcpm2/.venv/bin/python"
    if default_venv.exists():
        return str(default_venv)
    return sys.executable


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate VoiceStudio + Faster-Whisper + HyperFrames locally.")
    parser.add_argument("--project", required=True, help="Path to the HyperFrames video project directory.")
    parser.add_argument("--scenes", required=True, help="Path to scenes JSON file.")
    parser.add_argument("--voice", required=True, help="Saved VoiceStudio voice profile name.")
    parser.add_argument("--builder", default=None, help="Optional Python script that generates index.html & compositions/.")
    parser.add_argument("--output", default="renders/final.mp4", help="Output MP4 path relative to project (default: renders/final.mp4).")
    parser.add_argument("--language", default="id", help="Whisper language code (default: id).")
    parser.add_argument("--outro-wav", default=None, help="Optional reusable outro WAV path.")
    parser.add_argument("--outro-meta", default=None, help="Optional reusable outro metadata JSON path.")
    parser.add_argument("--voxcpm-python", default=None, help="Python executable for VoxCPM2 venv.")
    parser.add_argument("--hyperframes-cli", default=None, help="HyperFrames CLI command (e.g., 'npx hyperframes').")
    parser.add_argument("--skip-tts", action="store_true", help="Skip TTS synthesis (reuse existing WAVs).")
    parser.add_argument("--skip-align", action="store_true", help="Skip Whisper alignment (reuse existing transcript.json).")
    parser.add_argument("--skip-check", action="store_true", help="Skip `hyperframes check`.")
    parser.add_argument("--skip-snapshot", action="store_true", help="Skip snapshot contact-sheet generation.")
    parser.add_argument("--skip-render", action="store_true", help="Stop before MP4 render (useful for preview-only runs).")
    parser.add_argument("--start-preview", action="store_true", help="Start persistent `hyperframes preview --background` at the end.")
    args = parser.parse_args()

    proj = Path(args.project).resolve()
    scenes_path = Path(args.scenes).resolve()
    hf_cmd = resolve_hyperframes_cmd(args.hyperframes_cli)
    uv_bin = os.environ.get("UV_BIN", shutil.which("uv") or "uv")

    # 1. Local VoiceStudio + VoxCPM2 TTS (8 GB VRAM-safe)
    if not args.skip_tts:
        vox_py = resolve_voxcpm_python(args.voxcpm_python)
        run_step(
            [
                vox_py,
                str(SCRIPTS_DIR / "run_tts.py"),
                "--project", str(proj),
                "--scenes", str(scenes_path),
                "--voice", args.voice,
            ],
            label="Stage 1/5: Local TTS Synthesis (VoxCPM2 Apache-2.0, 8 GB VRAM-safe)",
        )

    # 2. CPU Word-Level Alignment (0 MB VRAM)
    if not args.skip_align:
        align_cmd = [
            uv_bin, "run", "--with", "faster-whisper", "--with", "av<14",
            "python3", str(SCRIPTS_DIR / "run_align.py"),
            "--project", str(proj),
            "--scenes", str(scenes_path),
            "--language", args.language,
        ]
        if args.outro_wav and args.outro_meta:
            align_cmd += ["--outro-wav", str(Path(args.outro_wav).resolve()), "--outro-meta", str(Path(args.outro_meta).resolve())]
        run_step(align_cmd, label="Stage 2/5: CPU Word-Level Alignment (Faster-Whisper int8, 0 MB VRAM)")

    # 3. Optional Composition Builder
    if args.builder:
        run_step([sys.executable, str(Path(args.builder).resolve())], cwd=proj, label="Stage 3/5: Build HyperFrames Compositions")

    # 4. Automated QA Gate (check + visual snapshots)
    if not args.skip_check:
        run_step(hf_cmd + ["check"], cwd=proj, label="Stage 4a/5: HyperFrames Quality Check")

    if not args.skip_snapshot:
        transcript_file = proj / "assets" / "transcript.json"
        if transcript_file.exists():
            t = json.loads(transcript_file.read_text(encoding="utf-8"))
            pts = [str(round(s["scene_start"] + s["scene_duration"] * 0.80, 1)) for s in t.get("scenes", [])]
            if pts:
                run_step(
                    hf_cmd + ["snapshot", "--at", ",".join(pts), "--output", ".snapshots"],
                    cwd=proj,
                    label="Stage 4b/5: Capture Visual Contact-Sheet Snapshots",
                )

    # 5. Deterministic MP4 Render
    if not args.skip_render:
        out_path = proj / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        run_step(hf_cmd + ["render", "--output", str(out_path)], cwd=proj, label="Stage 5/5: Deterministic MP4 Render")

    # Optional Studio Preview Handoff
    if args.start_preview:
        run_step(hf_cmd + ["preview", "--background"], cwd=proj, label="Starting Persistent HyperFrames Studio Preview")
        run_step(hf_cmd + ["preview", "--status"], cwd=proj, label="Verifying Studio Preview Status")

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
