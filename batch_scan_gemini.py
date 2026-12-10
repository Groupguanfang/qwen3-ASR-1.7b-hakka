#!/usr/bin/env python3
"""
Direct Whole-Audio Hakka Timestamp Finder using Gemini 3.5 Flash-Lite.
- Extracts lightweight 32kbps mono MP3 (~2.5MB per 10-min episode)
- Sends the ENTIRE episode audio in ONE single API call (~4 cents RMB / Free Tier $0)
- Never misses Hakka interviews that local models misclassify as Mandarin
- Saves exact timestamp markers into manual_clips/<video_stem>/auto_markers.json

Usage:
  uv run batch_scan_gemini.py --limit 3 --force
  uv run batch_scan_gemini.py
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT_DIR = Path(__file__).parent
RAW_VIDEOS_DIR = ROOT_DIR / "raw_videos"
MANUAL_CLIPS_DIR = ROOT_DIR / "manual_clips"

WHOLE_AUDIO_PROMPT = """你是一位精通广东梅州/蕉岭客家话的音频分析师。
这是一段 2 分钟左右的《蕉岭新闻》音频片段，其中大部分是标准普通话新闻播报，穿插有本地村民/受访者讲**客家话（蕉岭/梅县/梅州口音）**的片段。

原则：**宁可多标，绝不漏掉任何一段客家话！** 只要听到疑似客家话、方言口音采访或非标准普通话对话，请全部标出时间段（忽略标准普通话主播播报和纯音乐）。
时间格式严格用本段内的 `MM:SS`（例如 `00:15` 到 `00:48`）。如果没有，返回空数组 []。

只返回纯 JSON 数组：
[
  {"start": "00:15", "end": "00:48", "note": "疑似客家话"}
]
"""


def _parse_mmss(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    parts = s.split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return float(s)
    except Exception:
        return 0.0


def _merge_markers(markers: list[dict], gap_sec: float = 2.0) -> list[dict]:
    if not markers:
        return []
    markers = sorted(markers, key=lambda x: x["start"])
    merged = [dict(markers[0])]
    for m in markers[1:]:
        prev = merged[-1]
        if m["start"] <= prev["end"] + gap_sec:
            prev["end"] = max(prev["end"], m["end"])
        else:
            merged.append(dict(m))
    return merged


def _get_duration(path: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(res.stdout.strip())


def scan_whole_audio_with_gemini(client: genai.Client, model_name: str, video_path: Path, tmp_mp3: Path) -> list[dict]:
    total_dur = _get_duration(video_path)
    window_sec = 120.0
    step_sec = 110.0  # 10s overlap so no Hakka sentence is ever cut at boundaries
    raw_markers: list[dict] = []

    offset = 0.0
    while offset < total_dur:
        chunk_dur = min(window_sec, total_dur - offset)
        if chunk_dur < 3.0:
            break
        subprocess.run(
            [
                "ffmpeg", "-y", "-ss", f"{offset:.2f}", "-t", f"{chunk_dur:.2f}",
                "-i", str(video_path), "-vn", "-ar", "16000", "-ac", "1", "-b:a", "32k", str(tmp_mp3),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        audio_bytes = tmp_mp3.read_bytes()
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
                        WHOLE_AUDIO_PROMPT,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                items = json.loads((resp.text or "[]").strip())
                if isinstance(items, list):
                    for it in items:
                        s = _parse_mmss(it.get("start", 0))
                        e = _parse_mmss(it.get("end", 0))
                        if 0 <= s < e <= chunk_dur + 2.0 and (e - s) >= 0.8:
                            raw_markers.append({
                                "start": round(offset + s, 2),
                                "end": round(min(total_dur, offset + e), 2),
                                "lang": it.get("note") or "客家话",
                                "text": "",
                            })
                break
            except Exception as e:
                msg = str(e)
                if "429" in msg or "503" in msg or "RESOURCE_EXHAUSTED" in msg or "UNAVAILABLE" in msg:
                    wait = 10 * (attempt + 1)
                    print(f"    [Retry] {msg[:70]}... waiting {wait}s", flush=True)
                    time.sleep(wait)
                else:
                    print(f"    [Gemini Err] {e}", flush=True)
                    break
        offset += step_sec
        time.sleep(0.5)

    return _merge_markers(raw_markers, gap_sec=2.0)


QWEN_DRAFT_PROMPT = """你是一位广东梅州/蕉岭客家话语音转写专家。
请仔细听这段客家话语音，**严格按照客家话音译汉字**忠实转写为简体中文口语（不要意译成普通话书面语！）。

必须遵守的蕉岭/梅县常用音译字规范：
- 第一人称“我”写“涯”
- 否定词“不”写“唔”，“不要/别”写“莫”，“没有”写“莫”或“冇”
- “是”写“系”，“吃”写“食”，“喝”写“食”或“饮”，“给”写“奔”，“和/跟”写“同”
- “今天”写“今奔日”，“明天”写“天光日”，“昨天”写“昨奔日”，“晚上”写“暗部”，“家里”写“屋家”，“回家”写“转屋家”
- “什么”写“嘛诶/嘛介”，“怎么”写“酿”，“这么/那么”写“暗/恁”，“很/非常”写“十分/怪”
- 句尾语气词按实际读音保留（如“诶、喽、哦、呀、呐”）

只输出转写后的客家话音译文本本身，不要解释、不要加引号、不要额外说明。"""


def transcribe_clip_with_qwen(api_key: str, model_name: str, video_path: Path, start_s: float, end_s: float, tmp_mp3: Path) -> str:
    from openai import OpenAI

    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{start_s:.2f}", "-to", f"{end_s:.2f}",
            "-i", str(video_path), "-vn", "-ar", "16000", "-ac", "1", "-b:a", "48k", str(tmp_mp3),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    b64_audio = base64.b64encode(tmp_mp3.read_bytes()).decode("ascii")
    client = OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {"data": f"data:;base64,{b64_audio}", "format": "mp3"},
                            },
                            {"type": "text", "text": QWEN_DRAFT_PROMPT},
                        ],
                    }
                ],
                temperature=0.1,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            msg = str(e)
            if "429" in msg or "Throttling" in msg:
                time.sleep(5 * (attempt + 1))
            else:
                print(f"    [Qwen Draft Err] {e}", flush=True)
                return ""
    return ""


def scan_and_draft_video(
    gemini_key: str,
    dashscope_key: str,
    video_path: Path,
    tmp_mp3: Path,
    gemini_model: str = "gemini-3.5-flash-lite",
    qwen_model: str = "qwen3.5-omni-flash",
    min_duration: float = 3.0,
) -> list[dict]:
    client = genai.Client(api_key=gemini_key)
    markers = scan_whole_audio_with_gemini(client, gemini_model, video_path, tmp_mp3)
    # Drop segments shorter than min_duration (default 3.0s)
    markers = [m for m in markers if (m["end"] - m["start"]) >= min_duration]

    if dashscope_key and markers:
        for m in markers:
            draft = transcribe_clip_with_qwen(dashscope_key, qwen_model, video_path, m["start"], m["end"], tmp_mp3)
            m["text"] = draft
            m["lang"] = "客家话(千问初稿)" if draft else "客家话"
            time.sleep(0.3)
    return markers


def main():
    load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="Gemini range finder (>=3s) + Qwen-Omni draft transcriber")
    parser.add_argument("--gemini-model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--qwen-model", type=str, default="qwen3.5-omni-flash")
    parser.add_argument("--min-sec", type=float, default=3.0, help="Drop segments shorter than this (default: 3.0s)")
    parser.add_argument("--limit", type=int, default=0, help="Max videos to scan (0 = all)")
    parser.add_argument("--force", action="store_true", help="Re-scan videos that already have auto_markers.json")
    parser.add_argument("--redraft-existing", action="store_true", help="Keep Gemini timestamps in existing auto_markers.json and re-run Qwen transliteration draft only")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds between videos (default: 1.0)")
    args = parser.parse_args()

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not gemini_key:
        print("Error: 未找到 GEMINI_API_KEY！请在 .env 中配置。", file=sys.stderr)
        sys.exit(1)
    if not dashscope_key:
        print("[Warn] 未配置 DASHSCOPE_API_KEY，将只用 Gemini 找范围，不生成千问初稿。", flush=True)

    videos = sorted(
        [p for p in RAW_VIDEOS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv"} and not p.name.startswith(".")],
        reverse=True,
    )
    if args.limit > 0:
        videos = videos[: args.limit]

    print(f"[Batch] Gemini({args.gemini_model}) 找范围(>= {args.min_sec}s) + Qwen({args.qwen_model}) 出初稿，共 {len(videos)} 期 ...", flush=True)
    total = 0

    for idx, video_path in enumerate(videos, start=1):
        clip_dir = MANUAL_CLIPS_DIR / video_path.stem
        markers_file = clip_dir / "auto_markers.json"
        if markers_file.exists() and not args.force:
            if args.redraft_existing and dashscope_key:
                existing = json.loads(markers_file.read_text(encoding="utf-8"))
                if not existing:
                    print(f"[{idx}/{len(videos)}] Skip (0 markers): {video_path.name}", flush=True)
                    continue
                tmp_mp3 = clip_dir / "_full_32k.mp3"
                t0 = time.perf_counter()
                print(f"[{idx}/{len(videos)}] Re-drafting {len(existing)} clip(s) with Qwen transliteration: {video_path.name} ...", flush=True)
                for m in existing:
                    draft = transcribe_clip_with_qwen(dashscope_key, args.qwen_model, video_path, m["start"], m["end"], tmp_mp3)
                    m["text"] = draft
                    m["lang"] = "客家话(千问音译)" if draft else "客家话"
                    time.sleep(0.3)
                tmp_mp3.unlink(missing_ok=True)
                markers_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
                total += len(existing)
                print(f"  -> Re-drafted {len(existing)} clip(s) in {time.perf_counter() - t0:.1f}s", flush=True)
                continue
            print(f"[{idx}/{len(videos)}] Skip (already scanned): {video_path.name}", flush=True)
            continue

        clip_dir.mkdir(parents=True, exist_ok=True)
        tmp_mp3 = clip_dir / "_full_32k.mp3"
        t0 = time.perf_counter()
        print(f"[{idx}/{len(videos)}] Scanning: {video_path.name} ...", flush=True)
        markers = scan_and_draft_video(
            gemini_key=gemini_key,
            dashscope_key=dashscope_key,
            video_path=video_path,
            tmp_mp3=tmp_mp3,
            gemini_model=args.gemini_model,
            qwen_model=args.qwen_model,
            min_duration=args.min_sec,
        )
        tmp_mp3.unlink(missing_ok=True)

        markers_file.write_text(json.dumps(markers, ensure_ascii=False, indent=2), encoding="utf-8")
        total += len(markers)
        print(f"  -> Found {len(markers)} segment(s) (>= {args.min_sec}s) in {time.perf_counter() - t0:.1f}s", flush=True)
        for m in markers:
            print(f"     {m['start']}s - {m['end']}s | {m['text']}", flush=True)
        if args.sleep > 0 and idx < len(videos):
            time.sleep(args.sleep)

    print(f"\nDone! Total Hakka segments marked: {total}", flush=True)


if __name__ == "__main__":
    main()
