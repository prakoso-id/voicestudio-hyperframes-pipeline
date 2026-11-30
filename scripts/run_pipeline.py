#!/usr/bin/env python3
"""End-to-end local video pipeline orchestrator:
VoiceStudio (VoxCPM2 Apache-2.0) -> Faster-Whisper (CPU int8) -> Creative HTML/GSAP -> HyperFrames QA & Render.

Supports:
- `--doctor`: preflight check for VoiceStudio profiles, VoxCPM2 venv, GPU/VRAM, uv, FFmpeg, and HyperFrames.
- `--audio-only`: runs TTS + Whisper alignment only (for 2-phase agent workflows before writing HTML/GSAP).
- `--render-only`: runs optional builder + HyperFrames QA check + snapshots + MP4 render.
- Full end-to-end single-command execution when `--builder` or existing compositions are used.
"""
import argparse
import glob
import importlib.util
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


def resolve_hyperframes_cmd(explicit: str | None, project_dir: Path | None = None) -> list[str]:
    if explicit:
        return shlex.split(explicit)
    env_cli = os.environ.get("HYPERFRAMES_CLI")
    if env_cli:
        return shlex.split(env_cli)
    if project_dir is not None:
        local_bin = project_dir / "node_modules" / ".bin" / "hyperframes"
        if local_bin.exists():
            return [str(local_bin)]

    home = Path(os.environ.get("HOME") or os.path.expanduser("~"))
    plugin_candidates = [
        home / ".agents/skills/hyperframes/scripts/plugin-cli.mjs",
        home / ".claude/skills/hyperframes/scripts/plugin-cli.mjs",
        home / ".gemini/config/plugins/hyperframes/skills/hyperframes/scripts/plugin-cli.mjs",
        home / ".cursor/skills/hyperframes/scripts/plugin-cli.mjs",
        home / ".codeium/windsurf/skills/hyperframes/scripts/plugin-cli.mjs",
        home / ".config/opencode/skills/hyperframes/scripts/plugin-cli.mjs",
        home / ".codex/skills/hyperframes/scripts/plugin-cli.mjs",
    ]
    plugin_candidates.extend(
        Path(p) for p in sorted(glob.glob(f"{home}/.claude/plugins/**/hyperframes/scripts/plugin-cli.mjs", recursive=True))
    )
    if shutil.which("node"):
        for cand in plugin_candidates:
            if cand.is_file():
                return ["node", str(cand)]

    which_hf = shutil.which("hyperframes")
    if which_hf:
        return [which_hf]
    return ["npx", "hyperframes"]


def resolve_voxcpm_python(explicit: str | None) -> str:
    if explicit:
        if not Path(explicit).exists() and not shutil.which(explicit):
            raise SystemExit(f"Specified --voxcpm-python does not exist: {explicit}")
        return explicit
    env_py = os.environ.get("VOXCPM2_PYTHON")
    if env_py:
        if not Path(env_py).exists() and not shutil.which(env_py):
            raise SystemExit(f"VOXCPM2_PYTHON does not exist: {env_py}")
        return env_py

    home = Path(os.environ.get("HOME") or os.path.expanduser("~"))
    candidates = [
        home / ".omnivoice/engines/voxcpm2/voxcpm2/.venv/bin/python",
        home / ".omnivoice/engines/voxcpm2/.venv/bin/python",
        home / ".voicestudio/engines/voxcpm2/voxcpm2/.venv/bin/python",
        home / ".voicestudio/engines/voxcpm2/.venv/bin/python",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    if importlib.util.find_spec("voxcpm") is not None:
        return sys.executable

    raise SystemExit(
        "VoxCPM2 Python environment not found. Download the Apache-2.0 'voxcpm2' engine in VoiceStudio "
        "or set VOXCPM2_PYTHON=/path/to/voxcpm2/python."
    )


def run_doctor(
    voice: str | None = None,
    voxcpm_python: str | None = None,
    hyperframes_cli: str | None = None,
    voicestudio_bin: str = "voicestudio",
) -> int:
    print("[doctor] Checking local VoiceStudio + Faster-Whisper + HyperFrames environment...")
    ok = True

    for tool in ("ffmpeg", "ffprobe", "uv", "node"):
        loc = shutil.which(tool)
        if loc:
            print(f"  [OK] {tool}: {loc}")
        else:
            print(f"  [MISSING] {tool}: not found on PATH")
            ok = False

    hf_cmd = resolve_hyperframes_cmd(hyperframes_cli)
    if hf_cmd[0] == "npx" and not shutil.which("npx"):
        print("  [MISSING] hyperframes: neither plugin-cli.mjs, hyperframes, nor npx found")
        ok = False
    else:
        print(f"  [OK] hyperframes CLI: {' '.join(hf_cmd)}")

    if shutil.which("nvidia-smi"):
        try:
            gpu_info = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
                text=True,
            ).strip()
            print(f"  [OK] GPU: {gpu_info}")
        except Exception:
            print("  [WARN] nvidia-smi present but GPU query failed")
    else:
        print("  [WARN] nvidia-smi not found (will fall back to MPS/CPU during TTS)")

    try:
        vox_py = resolve_voxcpm_python(voxcpm_python)
        print(f"  [OK] VoxCPM2 Python: {vox_py}")
    except SystemExit as exc:
        print(f"  [MISSING] {exc}")
        ok = False

    vs_loc = shutil.which(voicestudio_bin) or (voicestudio_bin if Path(voicestudio_bin).is_file() else None)
    if not vs_loc:
        print(f"  [MISSING] voicestudio CLI ('{voicestudio_bin}') not found on PATH")
        ok = False
    else:
        was_running = False
        try:
            st_raw = subprocess.check_output([voicestudio_bin, "--json", "status"], text=True, stderr=subprocess.DEVNULL)
            was_running = bool(json.loads(st_raw).get("running"))
        except Exception:
            pass

        try:
            raw = subprocess.check_output([voicestudio_bin, "voices", "list", "--json"], text=True)
            data = json.loads(raw)
            voices = data.get("voices", []) if isinstance(data, dict) else data
            names = [v.get("name") or v.get("id") for v in voices]
            print(f"  [OK] VoiceStudio profiles ({len(names)}): {names}")
            if voice and voice not in names and not any(v.get("id") == voice for v in voices):
                print(f"  [MISSING] Requested voice profile '{voice}' not found in {names}")
                ok = False
        except Exception as exc:
            print(f"  [MISSING] Failed to list VoiceStudio voices: {exc}")
            ok = False
        finally:
            if not was_running:
                subprocess.run([voicestudio_bin, "stop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("[doctor] Environment ready!" if ok else "[doctor] Missing prerequisites detected above.")
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate VoiceStudio + Faster-Whisper + HyperFrames locally.")
    parser.add_argument("--doctor", action="store_true", help="Run preflight check on local tools, GPU, and voice profiles.")
    parser.add_argument("--project", default=None, help="Path to the HyperFrames video project directory.")
    parser.add_argument("--scenes", default=None, help="Path to scenes JSON file.")
    parser.add_argument("--voice", default=None, help="Saved VoiceStudio voice profile name or ID.")
    parser.add_argument("--builder", default=None, help="Optional Python script that generates index.html & compositions/.")
    parser.add_argument("--output", default="renders/final.mp4", help="Output MP4 path relative to project (default: renders/final.mp4).")
    parser.add_argument("--language", default="auto", help="Whisper language code or 'auto' (default: auto).")
    parser.add_argument("--pad-head", type=float, default=0.25, help="Leading silence padding per scene in seconds (default: 0.25).")
    parser.add_argument("--pad-tail", type=float, default=0.45, help="Trailing pause padding per scene in seconds (default: 0.45).")
    parser.add_argument("--outro-wav", default=None, help="Optional reusable outro WAV path.")
    parser.add_argument("--outro-meta", default=None, help="Optional reusable outro metadata JSON path.")
    parser.add_argument("--voicestudio-bin", default=os.environ.get("VOICESTUDIO_BIN", "voicestudio"))
    parser.add_argument("--voxcpm-python", default=None, help="Python executable for VoxCPM2 venv.")
    parser.add_argument("--hyperframes-cli", default=None, help="HyperFrames CLI command (e.g., 'npx hyperframes').")
    parser.add_argument("--audio-only", action="store_true", help="Run Stage 1 (TTS) + Stage 2 (Align) only, stopping after transcript.json.")
    parser.add_argument("--render-only", action="store_true", help="Skip TTS & alignment; run optional builder + QA check + snapshot + render.")
    parser.add_argument("--skip-tts", action="store_true", help="Skip TTS synthesis (reuse existing WAVs).")
    parser.add_argument("--skip-align", action="store_true", help="Skip Whisper alignment (reuse existing transcript.json).")
    parser.add_argument("--skip-check", action="store_true", help="Skip `hyperframes check`.")
    parser.add_argument("--skip-snapshot", action="store_true", help="Skip snapshot contact-sheet generation.")
    parser.add_argument("--skip-render", action="store_true", help="Stop before MP4 render (useful for preview-only runs).")
    parser.add_argument("--start-preview", action="store_true", help="Start persistent `hyperframes preview --background` at the end.")
    parser.add_argument("--restart-voicestudio", action="store_true", help="Warm VoiceStudio background backend back up after completion.")
    parser.add_argument("--offline", action="store_true", help="Strictly forbid HuggingFace model downloads on cache miss.")
    args = parser.parse_args()

    if args.doctor:
        raise SystemExit(
            run_doctor(
                voice=args.voice,
                voxcpm_python=args.voxcpm_python,
                hyperframes_cli=args.hyperframes_cli,
                voicestudio_bin=args.voicestudio_bin,
            )
        )

    if bool(args.outro_wav) != bool(args.outro_meta):
        parser.error("Both --outro-wav and --outro-meta must be provided together.")

    skip_tts = args.skip_tts or args.render_only
    skip_align = args.skip_align or args.render_only
    skip_check = args.skip_check or args.audio_only
    skip_snapshot = args.skip_snapshot or args.audio_only
    skip_render = args.skip_render or args.audio_only

    if not args.project:
        parser.error("--project is required (unless running --doctor).")
    if not (skip_tts and skip_align) and not args.scenes:
        parser.error("--scenes is required unless --render-only (or --skip-tts --skip-align) is set.")
    if not skip_tts and not args.voice:
        parser.error("--voice is required unless --skip-tts or --render-only is set.")

    proj = Path(args.project).resolve()
    proj.mkdir(parents=True, exist_ok=True)
    scenes_path = Path(args.scenes).resolve() if args.scenes else None
    hf_cmd = resolve_hyperframes_cmd(args.hyperframes_cli, project_dir=proj)
    uv_bin = os.environ.get("UV_BIN", shutil.which("uv") or "uv")

    # 1. Local VoiceStudio + VoxCPM2 TTS (8 GB VRAM-safe)
    if not skip_tts:
        vox_py = resolve_voxcpm_python(args.voxcpm_python)
        tts_cmd = [
            vox_py,
            str(SCRIPTS_DIR / "run_tts.py"),
            "--project", str(proj),
            "--scenes", str(scenes_path),
            "--voice", args.voice,
            "--voicestudio-bin", args.voicestudio_bin,
        ]
        if args.offline:
            tts_cmd.append("--offline")
        run_step(tts_cmd, label="Stage 1/5: Local TTS Synthesis (VoxCPM2 Apache-2.0, 8 GB VRAM-safe)")

    # 2. CPU Word-Level Alignment (0 MB VRAM)
    if not skip_align:
        align_cmd = [
            uv_bin, "run", "--with", "faster-whisper", "--with", "av<14",
            "python3", str(SCRIPTS_DIR / "run_align.py"),
            "--project", str(proj),
            "--scenes", str(scenes_path),
            "--language", args.language,
            "--pad-head", str(args.pad_head),
            "--pad-tail", str(args.pad_tail),
        ]
        if args.outro_wav and args.outro_meta:
            align_cmd += [
                "--outro-wav", str(Path(args.outro_wav).resolve()),
                "--outro-meta", str(Path(args.outro_meta).resolve()),
            ]
        run_step(align_cmd, label="Stage 2/5: CPU Word-Level Alignment (Faster-Whisper int8, 0 MB VRAM)")

    if args.audio_only:
        print(f"\nAudio + alignment ready at: {proj / 'assets' / 'transcript.json'}")
        return

    # 3. Optional Composition Builder
    if args.builder:
        run_step([sys.executable, str(Path(args.builder).resolve())], cwd=proj, label="Stage 3/5: Build HyperFrames Compositions")

    # 4. Automated QA Gate (check + visual snapshots)
    if not skip_check:
        run_step(hf_cmd + ["check"], cwd=proj, label="Stage 4a/5: HyperFrames Quality Check")

    if not skip_snapshot:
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
    if not skip_render:
        out_path = proj / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        run_step(hf_cmd + ["render", "--output", str(out_path)], cwd=proj, label="Stage 5/5: Deterministic MP4 Render")

    # Optional Studio Preview Handoff
    if args.start_preview:
        run_step(hf_cmd + ["preview", "--background"], cwd=proj, label="Starting Persistent HyperFrames Studio Preview")
        run_step(hf_cmd + ["preview", "--status"], cwd=proj, label="Verifying Studio Preview Status")

    if args.restart_voicestudio:
        subprocess.run(
            [args.voicestudio_bin, "voices", "list", "--json"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
