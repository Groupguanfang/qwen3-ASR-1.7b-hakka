#!/usr/bin/env python3
"""
Batch Hakka Interview Extractor Pipeline:
  1. Download video (URL / .m3u8 / .mp4) or read local video file
  2. Extract 16kHz mono WAV and slice clean speech segments via Silero VAD
  3. Filter out Mandarin news anchor segments using Dual-Model (Base Qwen3-ASR vs Fine-tuned Meizhou-v1)
  4. Save candidate Hakka sub-video (.mp4) + audio (.wav) + draft text into hakka_clips/<video_name>/

Usage:
  # Process all videos in raw_videos/ folder:
  uv run extract_hakka_clips.py --input-dir raw_videos

  # Process a single video file or URL:
  uv run extract_hakka_clips.py --input "https://example.com/jiaoling_news.m3u8" --name "20261209_蕉岭新闻"

  # Process a batch list file (each line: `URL` or `名称|URL`):
  uv run extract_hakka_clips.py --url-file news_urls.txt
"""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

ROOT_DIR = Path(__file__).parent
CLIPS_ROOT = ROOT_DIR / "hakka_clips"
DEFAULT_FT_MODEL = ROOT_DIR / "outputs" / "meizhou-v1"
HAKKA_MARKERS = ("涯", "𠊎", "唔", "冇", "吂", "恁", "喽", "诶", "莫", "屋卡", "今奔日", "天光日", "暗部", "食饭")


def sanitize_name(name: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", name).strip()
    return s[:80] or "video"


def resolve_base_model(model_id: str) -> str:
    if os.path.isdir(model_id):
        return model_id
    for cand in [
        Path.home() / ".cache/modelscope/hub/models" / model_id,
        Path.home() / ".cache/modelscope/hub" / model_id,
    ]:
        if (cand / "config.json").exists():
            return str(cand)
    from modelscope import snapshot_download
    return snapshot_download(model_id)


def load_asr_model(model_path: str, device: str):
    from qwen_asr import Qwen3ASRModel

    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    return Qwen3ASRModel.from_pretrained(model_path, dtype=dtype, device_map=device)


def download_or_resolve_video(source: str, work_dir: Path) -> Path:
    if os.path.isfile(source):
        return Path(source).resolve()

    out_mp4 = work_dir / "source_video.mp4"
    if out_mp4.exists() and out_mp4.stat().st_size > 1024:
        return out_mp4

    print(f"[Download] Fetching video via ffmpeg: {source}", flush=True)
    cmd = [
        "ffmpeg", "-y", "-i", source,
        "-c", "copy", "-bsf:a", "aac_adtstoasc",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_mp4.exists():
        # Fallback re-encode if stream copy fails
        cmd2 = [
            "ffmpeg", "-y", "-i", source,
            "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac",
            str(out_mp4),
        ]
        subprocess.run(cmd2, check=True)
    return out_mp4


def extract_full_wav(video_path: Path, wav_path: Path):
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def slice_sub_video(video_path: Path, start_s: float, end_s: float, out_mp4: Path):
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_s:.2f}",
        "-to", f"{end_s:.2f}",
        "-i", str(video_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-c:a", "aac", "-ar", "16000", "-ac", "1",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def is_hakka_candidate(base_lang: str, base_text: str, ft_text: str, sim_threshold: float) -> tuple[bool, str]:
    reasons = []
    if base_lang and base_lang.lower() not in ("chinese", "mandarin", "zh"):
        reasons.append(f"lang={base_lang}")
    ratio = difflib.SequenceMatcher(None, base_text, ft_text).ratio()
    if ratio < sim_threshold:
        reasons.append(f"diff={1 - ratio:.2f}")
    if any(m in ft_text for m in HAKKA_MARKERS):
        reasons.append("hakka_marker")
    return (len(reasons) > 0), ",".join(reasons)


def process_one_video(
    source: str,
    name: str,
    base_model,
    ft_model,
    vad_model,
    sim_threshold: float,
    min_sec: float,
    max_sec: float,
    save_mp4: bool,
):
    video_name = sanitize_name(name)
    out_dir = CLIPS_ROOT / video_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    print(f"\n========== Processing: {video_name} ==========", flush=True)
    video_path = download_or_resolve_video(source, tmp_dir)
    full_wav = tmp_dir / "full_16k.wav"
    extract_full_wav(video_path, full_wav)

    wav_np, sr = sf.read(str(full_wav), dtype="float32")
    wav_tensor = torch.from_numpy(wav_np)
    timestamps = get_speech_timestamps(
        wav_tensor,
        vad_model,
        sampling_rate=16000,
        min_speech_duration_ms=int(min_sec * 1000),
        max_speech_duration_s=max_sec,
        min_silence_duration_ms=400,
    )
    print(f"[VAD] Detected {len(timestamps)} speech segments ({min_sec}s ~ {max_sec}s)", flush=True)

    candidates = []
    kept = 0
    for idx, ts in enumerate(timestamps, start=1):
        start_s = ts["start"] / 16000.0
        end_s = ts["end"] / 16000.0
        dur = end_s - start_s
        if dur < min_sec:
            continue

        seg_wav = tmp_dir / f"seg_{idx:04d}.wav"
        sf.write(str(seg_wav), wav_np[ts["start"]:ts["end"]], 16000)

        base_res = base_model.transcribe(audio=str(seg_wav), language=None)
        base_lang = getattr(base_res[0], "language", "") if base_res else ""
        base_text = getattr(base_res[0], "text", "").strip() if base_res else ""

        ft_res = ft_model.transcribe(audio=str(seg_wav), language=None)
        ft_text = getattr(ft_res[0], "text", "").strip() if ft_res else ""

        if not ft_text and not base_text:
            continue

        keep, reason = is_hakka_candidate(base_lang, base_text, ft_text, sim_threshold)
        if keep:
            kept += 1
            clip_stem = f"clip_{kept:03d}_{int(start_s):04d}s_{int(end_s):04d}s"
            final_wav = out_dir / f"{clip_stem}.wav"
            sf.write(str(final_wav), wav_np[ts["start"]:ts["end"]], 16000)

            final_mp4 = ""
            if save_mp4:
                mp4_path = out_dir / f"{clip_stem}.mp4"
                slice_sub_video(video_path, start_s, end_s, mp4_path)
                final_mp4 = mp4_path.name

            rec = {
                "clip_wav": final_wav.name,
                "clip_mp4": final_mp4,
                "start_sec": round(start_s, 2),
                "end_sec": round(end_s, 2),
                "base_lang": base_lang,
                "base_text": base_text,
                "meizhou_text": ft_text,
                "reason": reason,
            }
            candidates.append(rec)
            print(f"  [KEEP #{kept:02d}] {start_s:.1f}s-{end_s:.1f}s ({reason}) | {ft_text}", flush=True)

    manifest_out = out_dir / "candidates.jsonl"
    manifest_out.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in candidates) + ("\n" if candidates else ""),
        encoding="utf-8",
    )
    # Clean temp wav segments
    for p in tmp_dir.glob("seg_*.wav"):
        p.unlink(missing_ok=True)
    full_wav.unlink(missing_ok=True)

    print(f"[Done] {video_name}: kept {kept}/{len(timestamps)} candidate Hakka clips -> {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Batch extract Hakka interview clips from news videos")
    parser.add_argument("--input", type=str, help="Single video file path or URL (.mp4 / .m3u8)")
    parser.add_argument("--name", type=str, help="Folder name for --input")
    parser.add_argument("--input-dir", type=str, help="Directory containing local video files (.mp4/.mov/.mkv)")
    parser.add_argument("--url-file", type=str, help="Text file with one URL (or `name|URL`) per line")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--ft-model", type=str, default=str(DEFAULT_FT_MODEL))
    parser.add_argument("--sim-threshold", type=float, default=0.72, help="Max similarity to treat as Hakka candidate")
    parser.add_argument("--min-sec", type=float, default=2.0)
    parser.add_argument("--max-sec", type=float, default=12.0)
    parser.add_argument("--no-mp4", action="store_true", help="Only save .wav clips (skip .mp4 sub-videos)")
    args = parser.parse_args()

    jobs: list[tuple[str, str]] = []
    if args.input:
        name = args.name or Path(args.input).stem
        jobs.append((args.input, name))
    if args.input_dir:
        for p in sorted(Path(args.input_dir).iterdir()):
            if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".flv", ".ts", ".m4a", ".mp3", ".wav"):
                jobs.append((str(p), p.stem))
    if args.url_file:
        for idx, line in enumerate(Path(args.url_file).read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                name, url = line.split("|", 1)
                jobs.append((url.strip(), name.strip()))
            else:
                jobs.append((line, f"news_{idx:03d}"))

    if not jobs:
        print("请提供 --input、--input-dir 或 --url-file！", file=sys.stderr)
        sys.exit(1)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] Loading Silero VAD + Base model + Meizhou-v1 on {device} ...", flush=True)
    vad_model = load_silero_vad()
    base_model = load_asr_model(resolve_base_model(args.base_model), device)
    ft_model = load_asr_model(args.ft_model, device)

    t0 = time.perf_counter()
    for src, name in jobs:
        process_one_video(
            source=src,
            name=name,
            base_model=base_model,
            ft_model=ft_model,
            vad_model=vad_model,
            sim_threshold=args.sim_threshold,
            min_sec=args.min_sec,
            max_sec=args.max_sec,
            save_mp4=not args.no_mp4,
        )
    print(f"\nAll {len(jobs)} video(s) processed in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
