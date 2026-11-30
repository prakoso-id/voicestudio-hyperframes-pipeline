#!/usr/bin/env python3
"""8 GB VRAM-safe local TTS synthesizer using VoiceStudio voice profiles + VoxCPM2 (Apache-2.0).

Features:
- Validates scene definitions and --only filter before touching VoiceStudio daemon or GPU VRAM.
- Reads reference voice (ref_wav + ref_text) from `voicestudio voices list --json`.
- Stops auto-spawned VoiceStudio daemon before loading PyTorch weights to maximize free GPU VRAM.
- Auto-uses cached local weights when available, falling back cleanly to one-time HF download on first run.
- Supports CUDA (with base_lm CPU offload during prompt cache build), Apple Silicon MPS, and CPU fallback.
- Synthesizes 1 continuous take per scene with streaming VAE decode (`max_len=1024`) + truncation warnings.
- Trims leading/trailing silence and normalizes every clip to -16 LUFS, 44.1 kHz mono PCM.
"""
import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def select_device(torch_mod) -> str:
    if torch_mod.cuda.is_available():
        return "cuda"
    mps = getattr(torch_mod.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def validate_scenes(scenes: object, only_ids: list[str] | None) -> set[str]:
    if not isinstance(scenes, list) or not scenes:
        raise SystemExit("Scenes JSON must be a non-empty list of scene objects.")

    seen: set[str] = set()
    for idx, sc in enumerate(scenes):
        if not isinstance(sc, dict) or not sc.get("id"):
            raise SystemExit(f"Scene at index {idx} is missing a non-empty 'id'.")
        sid = str(sc["id"])
        if sid in seen:
            raise SystemExit(f"Duplicate scene id '{sid}' in scenes JSON.")
        seen.add(sid)
        text = (sc.get("tts_text") or sc.get("display_text") or "").strip()
        if not text:
            raise SystemExit(f"Scene '{sid}' is missing both 'tts_text' and 'display_text'.")
        word_count = len(text.split())
        if word_count > 55:
            print(
                f"[tts] WARNING: Scene '{sid}' has {word_count} words (> 55). "
                "Consider splitting into 15-25s scenes (~30-45 words) to avoid hitting --max-len."
            )

    if only_ids:
        target = set(only_ids)
        unknown = target - seen
        if unknown:
            raise SystemExit(f"Unknown scene ID(s) in --only: {sorted(unknown)}. Available: {sorted(seen)}")
        return target
    return seen


def load_voice_profile(voice_name: str, voicestudio_bin: str) -> tuple[str, str]:
    try:
        raw = subprocess.check_output([voicestudio_bin, "voices", "list", "--json"], text=True)
    except FileNotFoundError:
        raise SystemExit(
            f"'{voicestudio_bin}' CLI not found on PATH. Install VoiceStudio or set VOICESTUDIO_BIN."
        )
    data = json.loads(raw)
    voices = data.get("voices", []) if isinstance(data, dict) else data
    target = next((v for v in voices if v.get("name") == voice_name or v.get("id") == voice_name), None)
    if not target:
        available = [v.get("name") for v in voices]
        raise SystemExit(f"Voice profile '{voice_name}' not found. Available profiles: {available}")

    ref_wav = target.get("ref_audio_path") or target.get("ref_wav")
    if ref_wav and not os.path.isabs(ref_wav):
        home = Path(os.environ.get("HOME") or os.path.expanduser("~"))
        for candidate_dir in (home / ".omnivoice" / "voices", home / ".voicestudio" / "voices"):
            cand = candidate_dir / ref_wav
            if cand.exists():
                ref_wav = str(cand)
                break
        else:
            ref_wav = str(home / ".omnivoice" / "voices" / ref_wav)
    if not ref_wav or not os.path.exists(ref_wav):
        raise SystemExit(f"Reference audio file not found: {ref_wav}")

    ref_text = target.get("ref_text") or ""
    return ref_wav, ref_text


def stop_voicestudio_daemon(voicestudio_bin: str) -> None:
    """Stop any auto-spawned VoiceStudio daemon so 100% of GPU VRAM is free for VoxCPM2."""
    subprocess.run([voicestudio_bin, "engines", "unload-all"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([voicestudio_bin, "stop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)


def _probe_duration(path: Path) -> float | None:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        text=True,
    ).strip()
    if not raw or raw == "N/A":
        return None
    val = float(raw)
    return val if val > 0.0 else None


def normalize_audio(raw_path: Path, out_path: Path, lufs: float, sid: str) -> float:
    af_trimmed = (
        "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,"
        "areverse,silenceremove=start_periods=1:start_silence=0.08:start_threshold=-45dB,areverse,"
        f"loudnorm=I={lufs}:TP=-1.5:LRA=11"
    )
    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_path), "-af", af_trimmed, "-ar", "44100", "-ac", "1", str(out_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"FFmpeg normalization failed on scene '{sid}':\n{proc.stderr[-600:]}")

    dur = _probe_duration(out_path)
    if dur is None:
        # Fallback if whole clip was quieter than -45dB so silenceremove stripped everything
        print(f"[tts] WARNING: Scene '{sid}' was below -45dB threshold; retrying normalization without silence trim.")
        af_plain = f"loudnorm=I={lufs}:TP=-1.5:LRA=11"
        proc2 = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_path), "-af", af_plain, "-ar", "44100", "-ac", "1", str(out_path)],
            capture_output=True,
            text=True,
        )
        if proc2.returncode != 0:
            raise SystemExit(f"FFmpeg fallback failed on scene '{sid}':\n{proc2.stderr[-600:]}")
        dur = _probe_duration(out_path)
        if dur is None:
            raise SystemExit(f"Synthesized audio for scene '{sid}' has zero readable duration.")
    return dur


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize scene voiceovers locally with VoiceStudio + VoxCPM2.")
    parser.add_argument("--project", required=True, help="Path to the HyperFrames video project directory.")
    parser.add_argument("--scenes", required=True, help="Path to scenes JSON file (list of {id, display_text, tts_text, seed}).")
    parser.add_argument("--voice", required=True, help="Saved VoiceStudio voice profile name or ID.")
    parser.add_argument("--voice-dir", default=None, help="Output directory for WAV files (default: <project>/assets/voice).")
    parser.add_argument("--voicestudio-bin", default=os.environ.get("VOICESTUDIO_BIN", "voicestudio"))
    parser.add_argument("--model-id", default="openbmb/VoxCPM2", help="HuggingFace model ID or local path.")
    parser.add_argument("--cfg", type=float, default=1.6, help="Classifier-free guidance value (default: 1.6).")
    parser.add_argument("--steps", type=int, default=16, help="Diffusion inference timesteps (default: 16).")
    parser.add_argument("--max-len", type=int, default=1024, help="Max token length for KV cache (default: 1024 for 8 GB VRAM safety).")
    parser.add_argument("--lufs", type=float, default=-16.0, help="Target integrated loudness in LUFS (default: -16.0).")
    parser.add_argument("--only", nargs="*", default=None, help="Optional list of scene IDs to synthesize (e.g., --only s1 s3).")
    parser.add_argument("--keep-daemon", action="store_true", help="Do not stop VoiceStudio daemon before loading VoxCPM2.")
    parser.add_argument("--allow-download", action="store_true", help="Allow HuggingFace downloads (enabled automatically on cache miss unless --offline).")
    parser.add_argument("--offline", action="store_true", help="Strictly forbid HuggingFace network downloads on cache miss.")
    args = parser.parse_args()

    proj = Path(args.project).resolve()
    voice_dir = Path(args.voice_dir).resolve() if args.voice_dir else (proj / "assets" / "voice")
    voice_dir.mkdir(parents=True, exist_ok=True)

    with open(args.scenes, "r", encoding="utf-8") as f:
        scenes = json.load(f)
    only = validate_scenes(scenes, args.only)

    ref_wav, ref_text = load_voice_profile(args.voice, args.voicestudio_bin)
    print(f"[tts] Loaded VoiceStudio profile '{args.voice}': {ref_wav}")

    if not args.keep_daemon:
        stop_voicestudio_daemon(args.voicestudio_bin)

    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    device = select_device(torch)
    if device != "cuda":
        print(f"[tts] Running on device='{device}' (CUDA GPU not detected; synthesis may be slower).")

    t0 = time.time()
    try:
        model = VoxCPM.from_pretrained(
            args.model_id,
            load_denoiser=False,
            optimize=False,
            local_files_only=True,
        )
    except Exception:
        if args.offline:
            raise
        print(f"[tts] Model '{args.model_id}' not in local cache; downloading once from HuggingFace...")
        model = VoxCPM.from_pretrained(
            args.model_id,
            load_denoiser=False,
            optimize=False,
            local_files_only=False,
        )

    vram_msg = f", VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB" if device == "cuda" else ""
    print(f"[tts] Model loaded in {time.time() - t0:.1f}s (device={device}{vram_msg})")

    if device == "cuda":
        # Offload base_lm to CPU during prompt-cache build to keep peak VRAM < 6 GB on 8 GB GPUs
        model.tts_model.base_lm.to("cpu")
        torch.cuda.empty_cache()
        gc.collect()

    prompt_cache = model.tts_model.build_prompt_cache(
        prompt_wav_path=ref_wav,
        prompt_text=ref_text,
    )

    if device == "cuda":
        model.tts_model.base_lm.to("cuda")
        torch.cuda.empty_cache()
        print(f"[tts] Prompt cache built, VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB")
    else:
        print("[tts] Prompt cache built")

    env_seed = os.environ.get("SEED")
    for idx, sc in enumerate(scenes):
        sid = sc["id"]
        if sid not in only:
            continue
        seed = int(env_seed) if env_seed is not None else int(sc.get("seed", 101 + idx))
        text = sc.get("tts_text") or sc.get("display_text")

        torch.manual_seed(seed)
        np.random.seed(seed)
        t1 = time.time()
        chunks = []
        for chunk in model.tts_model._generate_with_prompt_cache(
            target_text=text,
            prompt_cache=prompt_cache,
            min_len=2,
            max_len=args.max_len,
            inference_timesteps=args.steps,
            cfg_value=args.cfg,
            retry_badcase=False,
            streaming=True,
        ):
            chunks.append(chunk[0].squeeze(0).cpu().numpy())

        if not chunks:
            raise SystemExit(f"VoxCPM2 returned empty audio chunks for scene '{sid}'.")
        if len(chunks) >= args.max_len - 2:
            print(
                f"[tts] WARNING: Scene '{sid}' hit max_len={args.max_len} tokens and may be truncated! "
                "Split the scene text or increase --max-len."
            )

        wav = np.concatenate(chunks, axis=-1)
        raw_path = voice_dir / f"{sid}_raw.wav"
        out_path = voice_dir / f"{sid}.wav"
        sf.write(str(raw_path), wav, model.tts_model.sample_rate)

        dur = normalize_audio(raw_path, out_path, args.lufs, sid)
        raw_path.unlink(missing_ok=True)

        print(f"  [{sid}] {dur:.2f}s (gen {time.time() - t1:.1f}s, seed={seed})")
        if device == "cuda":
            torch.cuda.empty_cache()

    print("[tts] All requested scenes synthesized cleanly!")


if __name__ == "__main__":
    main()
