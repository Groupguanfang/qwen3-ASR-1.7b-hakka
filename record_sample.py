#!/usr/bin/env python3
"""
Quick microphone recorder for Meizhou Hakka test clips (16kHz mono WAV via ffmpeg).

Usage:
  uv run record_sample.py samples/test_01.wav --seconds 8
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Record a 16kHz mono WAV clip using ffmpeg")
    parser.add_argument("output", type=str, nargs="?", default="samples/test_01.wav", help="Output WAV path")
    parser.add_argument("--seconds", type=int, default=8, help="Recording duration in seconds (default: 8)")
    parser.add_argument("--device", type=str, default=":0", help="avfoundation audio device index (default: ':0')")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-f", "avfoundation",
        "-i", args.device,
        "-t", str(args.seconds),
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(out_path),
    ]
    print(f"Recording {args.seconds}s to {out_path} ... Speak Meizhou Hakka now!")
    try:
        subprocess.run(cmd, check=True)
        print(f"Saved: {out_path}")
    except subprocess.CalledProcessError as e:
        print(
            "\nRecording failed. Tip: run `ffmpeg -f avfoundation -list_devices true -i \"\"` "
            "to check your microphone index, and make sure Terminal has Microphone permission.",
            file=sys.stderr,
        )
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
