#!/usr/bin/env python3
"""
Local Qwen3-ASR Hakka transcription & benchmark script for Apple Silicon / CPU.

Usage:
  uv run transcribe.py samples/test.wav
  uv run transcribe.py samples/test.wav --model <model_id_or_local_path> --device mps
  uv run transcribe.py samples/test.wav --device cpu
"""

import argparse
import os
import sys
import time
from pathlib import Path

import soundfile as sf
import torch


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def download_from_modelscope(model_id: str) -> str:
    from modelscope import snapshot_download

    print(f"[ModelScope] Resolving / downloading model: {model_id} ...")
    return snapshot_download(model_id)


def load_qwen_asr(model_path: str, device: str):
    from qwen_asr import Qwen3ASRModel

    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    print(f"[Load] Loading {model_path} on device={device}, dtype={dtype} ...")
    t0 = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )
    print(f"[Load] Done in {time.perf_counter() - t0:.2f}s")
    return model


def get_audio_duration(audio_path: Path) -> float:
    try:
        info = sf.info(str(audio_path))
        return info.duration
    except Exception:
        return 0.0


def main():
    parser = argparse.ArgumentParser(description="Qwen3-ASR Hakka local inference")
    parser.add_argument("audio", type=str, help="Path to audio file (.wav, .mp3, .m4a, etc.)")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-ASR-1.7B",
        help="Model ID (ModelScope/HuggingFace) or local model directory",
    )
    parser.add_argument(
        "--source",
        choices=["modelscope", "huggingface", "local"],
        default="modelscope",
        help="Where to download the model if not a local path (default: modelscope)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu", "cuda"],
        default="auto",
        help="Inference device (default: auto -> mps on Apple Silicon)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Optional language hint (e.g., 'Hakka', 'Chinese'). Leave empty for auto-detect.",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.exists():
        print(f"Error: audio file not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    device = resolve_device(args.device)

    model_path = args.model
    if not os.path.isdir(model_path) and args.source == "modelscope":
        model_path = download_from_modelscope(model_path)

    model = load_qwen_asr(model_path, device)

    duration = get_audio_duration(audio_path)
    print(f"\n[Transcribe] File: {audio_path.name} ({duration:.2f}s)")
    t0 = time.perf_counter()
    results = model.transcribe(
        audio=str(audio_path),
        language=args.language,
    )
    elapsed = time.perf_counter() - t0

    print("\n--- Result ---")
    for r in results:
        lang = getattr(r, "language", "unknown")
        text = getattr(r, "text", str(r))
        print(f"Language : {lang}")
        print(f"Text     : {text}")
    print("--------------")
    if duration > 0:
        print(f"Time     : {elapsed:.2f}s (RTF = {elapsed / duration:.3f})")
    else:
        print(f"Time     : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
