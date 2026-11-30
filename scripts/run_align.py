#!/usr/bin/env python3
"""CPU-only (0 MB VRAM) word-level forced aligner using faster-whisper-large-v3-turbo-ct2.

Aligns synthesized scene WAVs to exact `display_text` tokens (preserving proper technical spelling
for karaoke captions) and optionally stitches a reusable outro clip into `assets/transcript.json`.
"""
import argparse
import difflib
import glob
import json
import os
import shutil
import subprocess
from pathlib import Path


def get_dur(path: Path) -> float:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        text=True,
    ).strip()
    if not raw or raw == "N/A":
        raise SystemExit(f"Could not read valid audio duration from: {path}")
    return float(raw)


def norm(tok: str) -> str:
    return "".join(ch for ch in tok.lower() if ch.isalnum())


def align_words(display_text: str, whisper_words: list[dict], audio_dur: float) -> list[dict]:
    disp_tokens = display_text.split()
    if not disp_tokens:
        return []
    audio_dur = round(max(0.0, audio_dur), 3)
    if audio_dur == 0.0:
        return [{"text": t, "start": 0.0, "end": 0.0} for t in disp_tokens]

    if not whisper_words:
        step = audio_dur / len(disp_tokens)
        return [
            {"text": t, "start": round(i * step, 3), "end": round((i + 1) * step, 3)}
            for i, t in enumerate(disp_tokens)
        ]

    # Distinct sentinels prevent standalone symbols ("—", "+", "!") from matching each other as "" == ""
    d_keys = [norm(t) or f"__d{i}__" for i, t in enumerate(disp_tokens)]
    w_keys = [norm(w["word"]) or f"__w{j}__" for j, w in enumerate(whisper_words)]
    sm = difflib.SequenceMatcher(None, d_keys, w_keys, autojunk=False)

    aligned: list[tuple[float, float] | None] = [None] * len(disp_tokens)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                ww = whisper_words[j1 + k]
                aligned[i1 + k] = (float(ww["start"]), float(ww["end"]))
        elif tag == "replace":
            span_start = float(whisper_words[j1]["start"])
            span_end = max(span_start, float(whisper_words[j2 - 1]["end"]))
            n = i2 - i1
            dt = (span_end - span_start) / n
            for k in range(n):
                aligned[i1 + k] = (span_start + k * dt, span_start + (k + 1) * dt)

    # Interpolate contiguous runs of unmatched display tokens within available neighbor gap
    idx = 0
    total_n = len(disp_tokens)
    while idx < total_n:
        if aligned[idx] is not None:
            idx += 1
            continue
        end_idx = idx + 1
        while end_idx < total_n and aligned[end_idx] is None:
            end_idx += 1
        prev_end = aligned[idx - 1][1] if idx > 0 and aligned[idx - 1] is not None else 0.0
        next_start = aligned[end_idx][0] if end_idx < total_n and aligned[end_idx] is not None else audio_dur
        span_end = max(prev_end, min(audio_dur, next_start))
        count = end_idx - idx
        dt = (span_end - prev_end) / count
        for k in range(count):
            aligned[idx + k] = (prev_end + k * dt, prev_end + (k + 1) * dt)
        idx = end_idx

    out = []
    cursor_t = 0.0
    for i, (tok, span) in enumerate(zip(disp_tokens, aligned)):
        raw_st, raw_en = span if span is not None else (cursor_t, cursor_t)
        next_limit = audio_dur
        if i + 1 < total_n and aligned[i + 1] is not None:
            next_limit = min(audio_dur, max(cursor_t, aligned[i + 1][0]))
        st = round(max(cursor_t, min(audio_dur, raw_st)), 3)
        en = round(max(st, min(audio_dur, raw_en)), 3)
        if en == st and round(next_limit, 3) > st:
            en = round(min(next_limit, st + 0.04), 3)
        cursor_t = en
        out.append({"text": tok, "start": st, "end": en})
    return out


def resolve_whisper_model(explicit: str | None) -> tuple[str, bool]:
    if explicit:
        return explicit, os.path.isdir(explicit)
    home = os.environ.get("HOME") or os.path.expanduser("~")
    patterns = [
        f"{home}/.cache/huggingface/hub/models--*faster-whisper-large-v3-turbo*/snapshots/*",
        f"{home}/.cache/huggingface/hub/models--*whisper-large-v3-turbo*/snapshots/*",
    ]
    for pat in patterns:
        valid = [p for p in glob.glob(pat) if os.path.isfile(os.path.join(p, "model.bin"))]
        if valid:
            valid.sort(key=os.path.getmtime, reverse=True)
            return valid[0], True
    return "deepdml/faster-whisper-large-v3-turbo-ct2", False


def main() -> None:
    parser = argparse.ArgumentParser(description="Align scene WAVs to word-level timestamps on CPU (0 MB VRAM).")
    parser.add_argument("--project", required=True, help="Path to the HyperFrames video project directory.")
    parser.add_argument("--scenes", required=True, help="Path to scenes JSON file.")
    parser.add_argument("--voice-dir", default=None, help="Directory containing scene WAVs (default: <project>/assets/voice).")
    parser.add_argument("--out", default=None, help="Output transcript JSON path (default: <project>/assets/transcript.json).")
    parser.add_argument("--language", default="auto", help="ISO language code for Whisper or 'auto' (default: auto).")
    parser.add_argument("--model", default=None, help="Optional faster-whisper model path or HF repo ID.")
    parser.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4), help="CPU threads for CTranslate2.")
    parser.add_argument("--pad-head", type=float, default=0.25, help="Leading silence padding per scene in seconds.")
    parser.add_argument("--pad-tail", type=float, default=0.45, help="Trailing pause padding per scene in seconds.")
    parser.add_argument("--outro-wav", default=None, help="Optional reusable outro WAV path to append as final scene.")
    parser.add_argument("--outro-meta", default=None, help="Optional reusable outro metadata JSON path.")
    parser.add_argument("--outro-id", default=None, help="Optional scene ID for outro (default: s<N+1>).")
    args = parser.parse_args()

    if bool(args.outro_wav) != bool(args.outro_meta):
        raise SystemExit("Both --outro-wav and --outro-meta must be provided together.")

    from faster_whisper import WhisperModel

    proj = Path(args.project).resolve()
    voice_dir = Path(args.voice_dir).resolve() if args.voice_dir else (proj / "assets" / "voice")
    out_json = Path(args.out).resolve() if args.out else (proj / "assets" / "transcript.json")

    with open(args.scenes, "r", encoding="utf-8") as f:
        scenes = json.load(f)

    lang = None if args.language in (None, "", "auto") else args.language
    model_ref, is_local = resolve_whisper_model(args.model)
    print(f"[align] Loading faster-whisper (CPU int8, threads={args.threads}): {model_ref}")
    model = WhisperModel(model_ref, device="cpu", compute_type="int8", cpu_threads=args.threads, local_files_only=is_local)

    scene_entries = []
    all_words = []
    cursor = 0.0

    for sc in scenes:
        sid = sc["id"]
        wav_path = voice_dir / f"{sid}.wav"
        if not wav_path.exists():
            raise SystemExit(f"Missing audio file for scene '{sid}': {wav_path}")

        adur = round(get_dur(wav_path), 3)
        segments, info = model.transcribe(str(wav_path), language=lang, word_timestamps=True, vad_filter=False)
        ww = []
        raw_txt = []
        for seg in segments:
            raw_txt.append(seg.text.strip())
            if seg.words:
                for w in seg.words:
                    ww.append({"word": w.word.strip(), "start": w.start, "end": w.end})
        det_lang = getattr(info, "language", lang or "auto")
        print(f"  [{sid}] ({adur:.2f}s, lang={det_lang}) WHISPER: {' '.join(raw_txt)}")

        display_text = sc.get("display_text") or sc.get("tts_text") or " ".join(raw_txt)
        local_words = align_words(display_text, ww, adur)
        scene_start = round(cursor, 3)
        audio_start = round(scene_start + args.pad_head, 3)
        scene_dur = round(args.pad_head + adur + args.pad_tail, 3)

        scene_entries.append({
            "id": sid,
            "scene_start": scene_start,
            "audio_start": audio_start,
            "audio_duration": adur,
            "scene_duration": scene_dur,
            "text": display_text,
        })
        for lw in local_words:
            all_words.append({
                "scene": sid,
                "text": lw["text"],
                "local_start": round(args.pad_head + lw["start"], 3),
                "local_end": round(args.pad_head + lw["end"], 3),
                "start": round(audio_start + lw["start"], 3),
                "end": round(audio_start + lw["end"], 3),
            })
        cursor = round(scene_start + scene_dur, 3)

    if args.outro_wav and args.outro_meta:
        outro_id = args.outro_id or f"s{len(scenes) + 1}"
        outro_dst = voice_dir / f"{outro_id}.wav"
        if Path(args.outro_wav).resolve() != outro_dst.resolve():
            shutil.copy2(args.outro_wav, outro_dst)
        with open(args.outro_meta, "r", encoding="utf-8") as f:
            om = json.load(f)
        o_adur = round(get_dur(outro_dst), 3)
        o_start = round(cursor, 3)
        o_audio_start = round(o_start + 0.2, 3)
        o_dur = round(max(om.get("scene_duration", o_adur + 0.6), o_adur + 0.5), 3)
        scene_entries.append({
            "id": outro_id,
            "scene_start": o_start,
            "audio_start": o_audio_start,
            "audio_duration": o_adur,
            "scene_duration": o_dur,
            "text": om.get("text", ""),
        })
        for ow in om.get("words", []):
            ws = ow.get("rel_start", ow.get("start", 0.0))
            we = ow.get("rel_end", ow.get("end", ws + 0.1))
            all_words.append({
                "scene": outro_id,
                "text": ow["text"],
                "local_start": round(0.2 + ws, 3),
                "local_end": round(0.2 + we, 3),
                "start": round(o_audio_start + ws, 3),
                "end": round(o_audio_start + we, 3),
            })
        cursor = round(o_start + o_dur, 3)

    transcript = {
        "total_duration": round(cursor, 3),
        "scenes": scene_entries,
        "words": all_words,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=2, ensure_ascii=False)
    print(
        f"[align] Saved {out_json} ({len(scene_entries)} scenes, {len(all_words)} words, "
        f"total {cursor:.2f}s / {int(cursor // 60)}m {cursor % 60:.2f}s)"
    )


if __name__ == "__main__":
    main()
