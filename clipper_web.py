#!/usr/bin/env python3
"""
Web-based Manual Video Clipper & WAV Converter for Meizhou/Jiaoling Hakka ASR.
Features:
  - Lists all videos in raw_videos/
  - Bilibili-style Hold-Spacebar for 2x / 3x fast-forward (short press Space = play/pause)
  - Single toggle button (or key 'M') to mark Start -> End
  - Textarea for Hakka transcript + One-click export to:
      manual_clips/<video_name>/<text>.mp4
      manual_clips/<video_name>/<text>.wav (16kHz mono)
      manual_clips/<video_name>/clips.jsonl
    and optionally directly into dataset/audio/ + dataset/manifest.jsonl!

Usage:
  uv run clipper_web.py
"""

import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).parent
RAW_VIDEOS_DIR = ROOT_DIR / "raw_videos"
MANUAL_CLIPS_DIR = ROOT_DIR / "manual_clips"
DATASET_DIR = ROOT_DIR / "dataset"
DATASET_AUDIO_DIR = DATASET_DIR / "audio"
DATASET_MANIFEST = DATASET_DIR / "manifest.jsonl"

RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
MANUAL_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
UI_STATE_FILE = MANUAL_CLIPS_DIR / "_ui_state.json"

app = FastAPI(title="蕉岭/梅州客家话视频人工切片台")

_SCAN_CACHE: dict[str, object] = {}


def _get_scanner_models():
    if "vad" not in _SCAN_CACHE:
        from silero_vad import load_silero_vad
        _SCAN_CACHE["vad"] = load_silero_vad()
    if "sv" not in _SCAN_CACHE:
        from funasr import AutoModel
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        _SCAN_CACHE["sv"] = AutoModel(
            model="iic/SenseVoiceSmall",
            device=device,
            disable_update=True,
        )
    return _SCAN_CACHE["vad"], _SCAN_CACHE["sv"]


def sanitize_filename(text: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\r\n\t]', "", text).strip()
    s = re.sub(r"[，。！？、；：,.!?;:\s]+$", "", s)
    return (s or "clip")[:60]


class ExportReq(BaseModel):
    video: str
    start: float
    end: float
    text: str
    also_add_to_dataset: bool = True


class StateReq(BaseModel):
    last_video: str | None = None
    video: str | None = None
    time: float | None = None
    zoom: float | None = None
    hold_speed: float | None = None


def _read_ui_state() -> dict:
    if UI_STATE_FILE.exists():
        try:
            return json.loads(UI_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_video": None, "positions": {}, "zoom": 4.0, "hold_speed": 3}


@app.get("/api/state")
def get_ui_state():
    return _read_ui_state()


@app.post("/api/state")
def save_ui_state(req: StateReq):
    state = _read_ui_state()
    if req.last_video is not None:
        state["last_video"] = req.last_video
    if req.video is not None and req.time is not None:
        state.setdefault("positions", {})[req.video] = round(req.time, 2)
    if req.zoom is not None:
        state["zoom"] = round(req.zoom, 2)
    if req.hold_speed is not None:
        state["hold_speed"] = req.hold_speed
    UI_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


def _video_sort_key(p: Path):
    m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", p.name)
    if m:
        return (1, int(m.group(1)), int(m.group(2)), int(m.group(3)), p.name)
    return (0, 0, 0, 0, p.name)


@app.get("/api/videos")
def list_videos():
    exts = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
    items = []
    for p in sorted(RAW_VIDEOS_DIR.iterdir(), key=_video_sort_key, reverse=True):
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."):
            clip_dir = MANUAL_CLIPS_DIR / p.stem
            clip_count = 0
            if clip_dir.exists():
                clip_count = len(list(clip_dir.glob("*.wav")))
            items.append({
                "name": p.name,
                "stem": p.stem,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                "clip_count": clip_count,
            })
    return {"videos": items}


@app.get("/api/video/{filename}")
def stream_video(filename: str):
    path = (RAW_VIDEOS_DIR / filename).resolve()
    if not path.exists() or path.parent != RAW_VIDEOS_DIR.resolve():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/clips/{video_stem}")
def list_clips(video_stem: str):
    clip_dir = MANUAL_CLIPS_DIR / video_stem
    jsonl = clip_dir / "clips.jsonl"
    clips = []
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                clips.append(json.loads(line))
    markers_file = clip_dir / "auto_markers.json"
    markers = json.loads(markers_file.read_text(encoding="utf-8")) if markers_file.exists() else []
    return {"clips": list(reversed(clips)), "markers": markers}


@app.post("/api/scan/{filename}")
def scan_non_mandarin(filename: str):
    video_path = (RAW_VIDEOS_DIR / filename).resolve()
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="视频不存在")

    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not gemini_key:
        raise HTTPException(status_code=400, detail="未配置 GEMINI_API_KEY（请检查 .env）")

    from batch_scan_gemini import scan_and_draft_video

    clip_dir = MANUAL_CLIPS_DIR / video_path.stem
    clip_dir.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = clip_dir / "_full_32k.mp3"
    try:
        markers = scan_and_draft_video(
            gemini_key=gemini_key,
            dashscope_key=dashscope_key,
            video_path=video_path,
            tmp_mp3=tmp_mp3,
            min_duration=3.0,
        )
    finally:
        tmp_mp3.unlink(missing_ok=True)

    (clip_dir / "auto_markers.json").write_text(json.dumps(markers, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "total_segments": len(markers), "markers": markers}


@app.post("/api/export")
def export_clip(req: ExportReq):
    video_path = (RAW_VIDEOS_DIR / req.video).resolve()
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="视频文件不存在")
    if req.end <= req.start + 0.2:
        raise HTTPException(status_code=400, detail="结束时间必须大于开始时间（至少 0.2 秒）")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="请输入切片文本内容")

    video_stem = video_path.stem
    out_dir = MANUAL_CLIPS_DIR / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    base = sanitize_filename(text)
    wav_path = out_dir / f"{base}.wav"
    mp4_path = out_dir / f"{base}.mp4"
    idx = 2
    while wav_path.exists() or mp4_path.exists():
        wav_path = out_dir / f"{base}-{idx}.wav"
        mp4_path = out_dir / f"{base}-{idx}.mp4"
        idx += 1

    # 1. Cut sub-video (.mp4)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{req.start:.3f}",
            "-to", f"{req.end:.3f}",
            "-i", str(video_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
            "-c:a", "aac", "-ar", "16000", "-ac", "1",
            str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 2. Convert to 16kHz mono WAV
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(mp4_path),
            "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(wav_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    rec = {
        "video": req.video,
        "mp4": mp4_path.name,
        "wav": wav_path.name,
        "start": round(req.start, 2),
        "end": round(req.end, 2),
        "duration": round(req.end - req.start, 2),
        "text": text,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with (out_dir / "clips.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dataset_msg = ""
    if req.also_add_to_dataset:
        DATASET_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        ds_wav = DATASET_AUDIO_DIR / wav_path.name
        ds_idx = 2
        while ds_wav.exists():
            ds_wav = DATASET_AUDIO_DIR / f"{base}-{ds_idx}.wav"
            ds_idx += 1
        shutil.copy2(wav_path, ds_wav)
        ds_rec = {
            "audio": f"audio/{ds_wav.name}",
            "text": text,
            "source_video": req.video,
            "created_at": rec["created_at"],
        }
        with DATASET_MANIFEST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ds_rec, ensure_ascii=False) + "\n")
        dataset_msg = f"（已同步入库 dataset/{ds_rec['audio']}）"

    return {
        "ok": True,
        "message": f"已输出 {video_stem}/{wav_path.name} + .mp4 {dataset_msg}",
        "record": rec,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>客家话视频人工切片转换器</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #0f1117; color: #e6edf3; display: flex; height: 100vh; overflow: hidden; }
  .sidebar { width: 290px; background: #161b22; border-right: 1px solid #30363d; display: flex; flex-direction: column; }
  .sidebar-header { padding: 14px 16px; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; }
  .sidebar-header h2 { margin: 0; font-size: 15px; }
  .video-list { flex: 1; overflow-y: auto; padding: 8px; }
  .video-item { padding: 10px 12px; border-radius: 8px; cursor: pointer; margin-bottom: 6px; background: #1c2128; border: 1px solid transparent; transition: 0.15s; }
  .video-item:hover { background: #262c36; }
  .video-item.active { border-color: #f97316; background: #2a1f16; }
  .video-item .name { font-size: 13px; font-weight: 500; word-break: break-all; }
  .video-item .meta { font-size: 11px; color: #8b949e; margin-top: 4px; display: flex; justify-content: space-between; }
  .main { flex: 1; display: flex; flex-direction: column; padding: 16px 20px; overflow-y: auto; gap: 14px; }
  .topbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  .topbar .title { font-size: 16px; font-weight: 600; }
  .speed-badge { background: #f97316; color: #fff; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; display: none; }
  .speed-badge.show { display: inline-block; }
  .player-wrap { flex-shrink: 0; position: relative; background: #000; border-radius: 10px; overflow: hidden; height: 42vh; min-height: 260px; display: flex; justify-content: center; }
  video { width: 100%; height: 100%; object-fit: contain; outline: none; }
  .timeline-card { flex-shrink: 0; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 10px 14px; display: flex; flex-direction: column; gap: 8px; user-select: none; }
  .timeline-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .timeline-scroll { position: relative; overflow-x: auto; overflow-y: hidden; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; height: 118px; cursor: crosshair; }
  .timeline-track { position: relative; height: 100%; min-width: 100%; }
  .ruler { position: absolute; top: 0; left: 0; right: 0; height: 22px; border-bottom: 1px solid #21262d; pointer-events: none; }
  .tick { position: absolute; top: 0; height: 22px; border-left: 1px solid #30363d; font-size: 10px; color: #8b949e; padding-left: 3px; line-height: 20px; white-space: nowrap; }
  .auto-layer { position: absolute; top: 24px; left: 0; right: 0; height: 26px; border-bottom: 1px dashed #21262d; }
  .saved-layer { position: absolute; top: 52px; left: 0; right: 0; height: 26px; border-bottom: 1px dashed #21262d; }
  .saved-seg { position: absolute; top: 2px; height: 22px; background: rgba(34, 197, 94, 0.28); border: 1px solid #22c55e; border-radius: 4px; font-size: 10px; color: #bbf7d0; padding: 2px 4px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; cursor: pointer; }
  .saved-seg:hover { background: rgba(34, 197, 94, 0.48); }
  .auto-seg { position: absolute; top: 2px; height: 22px; background: rgba(168, 85, 247, 0.32); border: 1px solid #a855f7; border-radius: 4px; font-size: 10px; color: #e9d5ff; padding: 2px 4px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; cursor: pointer; }
  .auto-seg:hover { background: rgba(168, 85, 247, 0.55); }
  .active-layer { position: absolute; top: 80px; left: 0; right: 0; height: 32px; }
  .active-seg { position: absolute; top: 2px; height: 28px; background: rgba(249, 115, 22, 0.32); border: 1px solid #f97316; border-radius: 4px; display: none; }
  .active-handle { position: absolute; top: 0; width: 10px; height: 100%; background: #f97316; cursor: ew-resize; }
  .active-handle.left { left: -5px; border-radius: 3px 0 0 3px; }
  .active-handle.right { right: -5px; border-radius: 0 3px 3px 0; }
  .playhead { position: absolute; top: 0; bottom: 0; width: 2px; background: #ef4444; pointer-events: none; z-index: 10; }
  .playhead::before { content: ""; position: absolute; top: 0; left: -5px; border-left: 6px solid transparent; border-right: 6px solid transparent; border-top: 8px solid #ef4444; }
  .controls-card { flex-shrink: 0; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  button { background: #21262d; color: #e6edf3; border: 1px solid #30363d; padding: 8px 14px; border-radius: 7px; cursor: pointer; font-size: 13px; font-weight: 500; }
  button:hover { background: #30363d; }
  button.primary { background: #f97316; border-color: #f97316; color: #fff; }
  button.primary:hover { background: #ea580c; }
  button.mark-start { background: #2563eb; border-color: #2563eb; color: #fff; }
  button.mark-end { background: #dc2626; border-color: #dc2626; color: #fff; }
  input[type="number"], select, textarea { background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 7px 10px; font-size: 13px; }
  textarea { width: 100%; min-height: 68px; resize: vertical; font-size: 14px; }
  .hint { font-size: 12px; color: #8b949e; }
  .status { font-size: 13px; color: #4ade80; min-height: 20px; }
  .status.err { color: #f87171; }
  .clips-list { flex-shrink: 0; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px 16px; }
  #clipsContainer { max-height: 180px; overflow-y: auto; }
  .mobile-menu-btn { display: none; }
  .mobile-touch-bar { display: none; }
  @media (max-width: 768px) {
    body { flex-direction: column; height: auto; min-height: 100vh; overflow-y: auto; }
    .sidebar { position: fixed; top: 0; left: 0; bottom: 0; width: 82vw; max-width: 320px; z-index: 100; transform: translateX(-100%); transition: transform 0.2s ease; box-shadow: 4px 0 24px rgba(0,0,0,0.6); }
    .sidebar.open { transform: translateX(0); }
    .sidebar-backdrop { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.55); z-index: 90; }
    .sidebar-backdrop.open { display: block; }
    .mobile-menu-btn { display: inline-block; padding: 6px 10px; font-size: 13px; }
    .main { padding: 10px 12px; gap: 10px; overflow-y: visible; }
    .topbar .title { font-size: 14px; }
    .player-wrap { height: 28vh; min-height: 190px; }
    .active-handle { width: 18px; }
    .active-handle.left { left: -9px; }
    .active-handle.right { right: -9px; }
    .desktop-hint { display: none; }
    .mobile-touch-bar { display: flex; gap: 6px; flex-wrap: wrap; }
    .mobile-touch-bar button { flex: 1; min-width: 56px; padding: 9px 6px; font-size: 13px; touch-action: manipulation; }
    button { padding: 10px 12px; }
    textarea { font-size: 16px; }
  }
  .clips-list h3 { margin: 0 0 8px 0; font-size: 14px; }
  .clip-row { font-size: 12px; padding: 6px 0; border-bottom: 1px solid #21262d; display: flex; justify-content: space-between; gap: 10px; }
</style>
</head>
<body>
  <div class="sidebar-backdrop" id="sidebarBackdrop" onclick="toggleSidebar(false)"></div>
  <div class="sidebar" id="sidebar">
    <div class="sidebar-header">
      <h2>视频列表 (<span id="videoCount">0</span>)</h2>
      <div class="row" style="gap:6px;">
        <button onclick="loadVideos()" style="padding:4px 8px;font-size:12px;">刷新</button>
        <button class="mobile-menu-btn" onclick="toggleSidebar(false)" style="padding:4px 8px;font-size:12px;">关闭</button>
      </div>
    </div>
    <div class="video-list" id="videoList"></div>
  </div>

  <div class="main">
    <div class="topbar">
      <div class="row" style="gap:8px;">
        <button class="mobile-menu-btn" onclick="toggleSidebar(true)">📂 视频列表</button>
        <div class="title" id="currentTitle">请从左侧选择一个视频</div>
      </div>
      <div class="row">
        <span class="speed-badge" id="speedBadge">⚡ 2.0x 快进中</span>
        <label class="hint">按住空格倍速：</label>
        <select id="holdSpeed">
          <option value="2">2x</option>
          <option value="3" selected>3x</option>
        </select>
      </div>
    </div>

    <div class="player-wrap">
      <video id="player" controls playsinline></video>
    </div>

    <div class="timeline-card">
      <div class="timeline-header">
        <div class="row">
          <span style="font-size:13px;font-weight:600;">剪辑时间轴</span>
          <span class="hint" id="timeReadout">00:00.00 / 00:00.00</span>
          <button id="scanBtn" onclick="scanNonMandarin()" style="padding:4px 10px;background:#7e22ce;border-color:#9333ea;color:#fff;font-size:12px;">🔍 扫描非普通话</button>
          <span class="hint">（紫块=疑似非普通话 | 绿块=已切 | 橙块=当前选区）</span>
        </div>
        <div class="row">
          <span class="hint">缩放:</span>
          <button onclick="changeZoom(-0.5)" style="padding:3px 8px;">-</button>
          <input type="range" id="zoomSlider" min="1" max="40" step="0.5" value="4" style="width:120px;" oninput="setZoom(Number(this.value))" />
          <button onclick="changeZoom(0.5)" style="padding:3px 8px;">+</button>
          <span class="hint" id="zoomLabel">4.0x</span>
        </div>
      </div>
      <div class="timeline-scroll" id="timelineScroll">
        <div class="timeline-track" id="timelineTrack">
          <div class="ruler" id="ruler"></div>
          <div class="auto-layer" id="autoLayer"></div>
          <div class="saved-layer" id="savedLayer"></div>
          <div class="active-layer" id="activeLayer">
            <div class="active-seg" id="activeSeg">
              <div class="active-handle left" id="handleLeft" title="拖动微调开始时间"></div>
              <div class="active-handle right" id="handleRight" title="拖动微调结束时间"></div>
            </div>
          </div>
          <div class="playhead" id="playhead"></div>
        </div>
      </div>
    </div>

    <div class="controls-card">
      <div class="mobile-touch-bar">
        <button onclick="nudge(-2)">-2s</button>
        <button onclick="nudge(-0.2)">-0.2s</button>
        <button onclick="nudge(0.2)">+0.2s</button>
        <button onclick="nudge(2)">+2s</button>
        <button id="holdFfBtn" style="background:#7c2d12;border-color:#f97316;color:#fff;flex:1.6;">⚡ 按住快进</button>
      </div>
      <div class="row">
        <button id="markBtn" class="mark-start" onclick="toggleMark()">标记开始 (快捷键 M)</button>
        <span class="hint">开始(s):</span>
        <input type="number" id="startSec" step="0.05" value="0" style="width:80px;" oninput="renderActiveSeg()" />
        <span class="hint">结束(s):</span>
        <input type="number" id="endSec" step="0.05" value="0" style="width:80px;" oninput="renderActiveSeg()" />
        <button onclick="previewSegment()">试听选段</button>
        <span class="hint desktop-hint"><b>←/→</b> ±0.2s | <b>Shift+←/→</b> ±0.05s | <b>Alt+←/→</b> ±2s | <b>[ / ]</b> 设起止点 | <b>按住空格</b> 倍速</span>
      </div>

      <textarea id="clipText" placeholder="输入这段客家话切片的实际文本内容（例如：涯天光日要下新铺）..."></textarea>

      <div class="row" style="justify-content:space-between;">
        <label class="hint" style="cursor:pointer;">
          <input type="checkbox" id="alsoDataset" checked /> 同时自动加入训练数据集 (dataset/manifest.jsonl)
        </label>
        <button class="primary" onclick="exportClip()" id="exportBtn">输出切片 (.mp4 + .wav)</button>
      </div>
      <div class="status" id="statusMsg"></div>
    </div>

    <div class="clips-list">
      <h3>当前视频已切出片段 (<span id="clipCount">0</span>)</h3>
      <div id="clipsContainer"></div>
    </div>
  </div>

<script>
let videos = [];
let currentVideo = null;
let currentClips = [];
let currentMarkers = [];
let savedState = { last_video: null, positions: {}, zoom: 4.0, hold_speed: 3 };
let pendingSeekTime = null;
let lastSaveTs = 0;
let markState = "start"; // "start" or "end"
let spaceDownTime = 0;
let isFastForwarding = false;
let spaceTimer = null;
let zoom = 4.0;
let dragMode = null; // "scrub" | "left" | "right"

const player = document.getElementById("player");
const speedBadge = document.getElementById("speedBadge");
const holdSpeedSel = document.getElementById("holdSpeed");
const markBtn = document.getElementById("markBtn");
const startInput = document.getElementById("startSec");
const endInput = document.getElementById("endSec");
const clipText = document.getElementById("clipText");
const statusMsg = document.getElementById("statusMsg");
const timelineScroll = document.getElementById("timelineScroll");
const timelineTrack = document.getElementById("timelineTrack");
const rulerEl = document.getElementById("ruler");
const autoLayer = document.getElementById("autoLayer");
const savedLayer = document.getElementById("savedLayer");
const activeSeg = document.getElementById("activeSeg");
const playhead = document.getElementById("playhead");
const timeReadout = document.getElementById("timeReadout");
const zoomSlider = document.getElementById("zoomSlider");
const zoomLabel = document.getElementById("zoomLabel");

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(2).padStart(5, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

function pxPerSec() {
  const dur = player.duration || 60;
  const base = timelineScroll.clientWidth / dur;
  return Math.max(base * zoom, 2);
}

function timeToX(sec) {
  return sec * pxPerSec();
}

function xToTime(x) {
  const dur = player.duration || 0;
  return Math.max(0, Math.min(dur, x / pxPerSec()));
}

function persistState(force = false) {
  const now = Date.now();
  if (!force && now - lastSaveTs < 2000) return;
  lastSaveTs = now;
  const payload = {
    last_video: currentVideo ? currentVideo.name : savedState.last_video,
    video: currentVideo ? currentVideo.name : null,
    time: currentVideo ? Number((player.currentTime || 0).toFixed(2)) : null,
    zoom: zoom,
    hold_speed: Number(holdSpeedSel.value),
  };
  if (currentVideo) {
    savedState.last_video = currentVideo.name;
    savedState.positions = savedState.positions || {};
    savedState.positions[currentVideo.name] = payload.time;
  }
  fetch("/api/state", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    keepalive: true,
  }).catch(() => {});
}

function setZoom(val) {
  zoom = Math.max(1, Math.min(40, val));
  zoomSlider.value = zoom;
  zoomLabel.textContent = zoom.toFixed(1) + "x";
  renderTimeline();
  ensurePlayheadVisible(true);
  persistState(false);
}

function changeZoom(delta) {
  setZoom(zoom + delta * (zoom >= 10 ? 4 : 2));
}

function renderTimeline() {
  const dur = player.duration || 0;
  const pps = pxPerSec();
  const totalW = Math.max(timelineScroll.clientWidth, Math.ceil(dur * pps));
  timelineTrack.style.width = totalW + "px";

  // Ruler ticks
  rulerEl.innerHTML = "";
  if (dur > 0) {
    let step = 60;
    if (pps >= 120) step = 0.5;
    else if (pps >= 50) step = 1;
    else if (pps >= 18) step = 5;
    else if (pps >= 6) step = 15;
    else if (pps >= 2.5) step = 30;
    for (let t = 0; t <= dur; t += step) {
      const tick = document.createElement("div");
      tick.className = "tick";
      tick.style.left = timeToX(t) + "px";
      tick.textContent = step < 1 ? fmtTime(t) : fmtTime(t).slice(0, 5);
      rulerEl.appendChild(tick);
    }
  }

  // Auto-scanned non-Mandarin purple markers (own row) + Saved green clips (own row)
  autoLayer.innerHTML = "";
  savedLayer.innerHTML = "";
  currentMarkers.forEach((m) => {
    const el = document.createElement("div");
    el.className = "auto-seg";
    el.style.left = timeToX(m.start) + "px";
    el.style.width = Math.max(6, timeToX(m.end - m.start)) + "px";
    el.title = `[疑似非普通话: ${m.lang}] ${m.start}s - ${m.end}s\n${m.text}`;
    el.textContent = `🔍 ${m.lang}`;
    el.onclick = (ev) => {
      ev.stopPropagation();
      startInput.value = m.start;
      endInput.value = m.end;
      if (m.text) clipText.value = m.text;
      renderActiveSeg();
      previewSegment();
      setStatus(`已定位到疑似非普通话片段 (${m.lang}: ${m.start}s - ${m.end}s)，已预填初稿文本，可微调后直接输出`);
    };
    autoLayer.appendChild(el);
  });
  currentClips.forEach((c) => {
    const el = document.createElement("div");
    el.className = "saved-seg";
    el.style.left = timeToX(c.start) + "px";
    el.style.width = Math.max(4, timeToX(c.end - c.start)) + "px";
    el.title = `${c.wav} (${c.start}s - ${c.end}s): ${c.text}`;
    el.textContent = c.text;
    el.onclick = (ev) => {
      ev.stopPropagation();
      startInput.value = c.start;
      endInput.value = c.end;
      renderActiveSeg();
      previewSegment();
    };
    savedLayer.appendChild(el);
  });

  renderActiveSeg();
  updatePlayhead();
}

function renderActiveSeg() {
  const s = Number(startInput.value) || 0;
  const e = Number(endInput.value) || 0;
  if (e > s && (player.duration || 0) > 0) {
    activeSeg.style.display = "block";
    activeSeg.style.left = timeToX(s) + "px";
    activeSeg.style.width = Math.max(6, timeToX(e - s)) + "px";
  } else {
    activeSeg.style.display = "none";
  }
}

function updatePlayhead() {
  const cur = player.currentTime || 0;
  const dur = player.duration || 0;
  playhead.style.left = timeToX(cur) + "px";
  timeReadout.textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;
}

function ensurePlayheadVisible(center = false) {
  const x = timeToX(player.currentTime || 0);
  const w = timelineScroll.clientWidth;
  if (center) {
    timelineScroll.scrollLeft = Math.max(0, x - w / 2);
  } else if (x < timelineScroll.scrollLeft + 30 || x > timelineScroll.scrollLeft + w - 30) {
    timelineScroll.scrollLeft = Math.max(0, x - w * 0.3);
  }
}

player.addEventListener("loadedmetadata", () => {
  if (pendingSeekTime !== null && isFinite(pendingSeekTime)) {
    player.currentTime = Math.min(player.duration || 0, Math.max(0, pendingSeekTime));
    pendingSeekTime = null;
  }
  renderTimeline();
  ensurePlayheadVisible(true);
});

player.addEventListener("timeupdate", () => {
  updatePlayhead();
  if (!player.paused) {
    ensurePlayheadVisible(false);
    persistState(false);
  }
});

player.addEventListener("pause", () => persistState(true));
player.addEventListener("seeked", () => persistState(false));
holdSpeedSel.addEventListener("change", () => persistState(true));
window.addEventListener("beforeunload", () => persistState(true));

timelineScroll.addEventListener("wheel", (e) => {
  if (e.ctrlKey || e.metaKey || Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.25 : 0.8;
    setZoom(zoom * factor);
  }
}, { passive: false });

timelineTrack.addEventListener("mousedown", (e) => {
  if (e.target.id === "handleLeft") {
    dragMode = "left";
  } else if (e.target.id === "handleRight") {
    dragMode = "right";
  } else {
    dragMode = "scrub";
    const rect = timelineTrack.getBoundingClientRect();
    player.currentTime = xToTime(e.clientX - rect.left);
    updatePlayhead();
  }
});

window.addEventListener("mousemove", (e) => {
  if (!dragMode) return;
  const rect = timelineTrack.getBoundingClientRect();
  const t = Number(xToTime(e.clientX - rect.left).toFixed(2));
  if (dragMode === "scrub") {
    player.currentTime = t;
    updatePlayhead();
  } else if (dragMode === "left") {
    const endT = Number(endInput.value) || 0;
    startInput.value = Math.min(t, Math.max(0, endT - 0.1)).toFixed(2);
    player.currentTime = Number(startInput.value);
    renderActiveSeg();
    updatePlayhead();
  } else if (dragMode === "right") {
    const startT = Number(startInput.value) || 0;
    endInput.value = Math.max(t, startT + 0.1).toFixed(2);
    player.currentTime = Number(endInput.value);
    renderActiveSeg();
    updatePlayhead();
  }
});

window.addEventListener("mouseup", () => {
  dragMode = null;
});

function toggleSidebar(open) {
  document.getElementById("sidebar").classList.toggle("open", open);
  document.getElementById("sidebarBackdrop").classList.toggle("open", open);
}

function nudge(delta) {
  player.currentTime = Math.max(0, Math.min(player.duration || 0, (player.currentTime || 0) + delta));
  updatePlayhead();
  ensurePlayheadVisible(false);
  persistState(false);
}

// Touch support for timeline scrubbing & handle dragging
timelineTrack.addEventListener("touchstart", (e) => {
  if (!e.touches.length) return;
  const touch = e.touches[0];
  if (e.target.id === "handleLeft") {
    dragMode = "left";
    e.preventDefault();
  } else if (e.target.id === "handleRight") {
    dragMode = "right";
    e.preventDefault();
  } else {
    dragMode = "scrub";
    const rect = timelineTrack.getBoundingClientRect();
    player.currentTime = xToTime(touch.clientX - rect.left);
    updatePlayhead();
  }
}, { passive: false });

window.addEventListener("touchmove", (e) => {
  if (!dragMode || !e.touches.length) return;
  const touch = e.touches[0];
  const rect = timelineTrack.getBoundingClientRect();
  const t = Number(xToTime(touch.clientX - rect.left).toFixed(2));
  if (dragMode === "scrub") {
    player.currentTime = t;
    updatePlayhead();
  } else if (dragMode === "left") {
    e.preventDefault();
    const endT = Number(endInput.value) || 0;
    startInput.value = Math.min(t, Math.max(0, endT - 0.1)).toFixed(2);
    player.currentTime = Number(startInput.value);
    renderActiveSeg();
    updatePlayhead();
  } else if (dragMode === "right") {
    e.preventDefault();
    const startT = Number(startInput.value) || 0;
    endInput.value = Math.max(t, startT + 0.1).toFixed(2);
    player.currentTime = Number(endInput.value);
    renderActiveSeg();
    updatePlayhead();
  }
}, { passive: false });

window.addEventListener("touchend", () => {
  if (dragMode) {
    dragMode = null;
    persistState(false);
  }
});

// Mobile hold-to-fast-forward button
const holdFfBtn = document.getElementById("holdFfBtn");
if (holdFfBtn) {
  const startFf = (e) => {
    e.preventDefault();
    const spd = Number(holdSpeedSel.value);
    player.playbackRate = spd;
    if (player.paused) player.play();
    speedBadge.textContent = `⚡ ${spd}.0x 快进中`;
    speedBadge.classList.add("show");
  };
  const stopFf = (e) => {
    e.preventDefault();
    player.playbackRate = 1.0;
    speedBadge.classList.remove("show");
  };
  holdFfBtn.addEventListener("touchstart", startFf, { passive: false });
  holdFfBtn.addEventListener("touchend", stopFf, { passive: false });
  holdFfBtn.addEventListener("touchcancel", stopFf, { passive: false });
  holdFfBtn.addEventListener("mousedown", startFf);
  holdFfBtn.addEventListener("mouseup", stopFf);
  holdFfBtn.addEventListener("mouseleave", stopFf);
}

async function loadVideos(isInit = false) {
  if (isInit) {
    try {
      const stRes = await fetch("/api/state");
      savedState = await stRes.json();
      if (savedState.zoom) {
        zoom = Number(savedState.zoom);
        zoomSlider.value = zoom;
        zoomLabel.textContent = zoom.toFixed(1) + "x";
      }
      if (savedState.hold_speed) {
        holdSpeedSel.value = String(savedState.hold_speed);
      }
    } catch (e) {}
  }
  const res = await fetch("/api/videos");
  const data = await res.json();
  videos = data.videos || [];
  document.getElementById("videoCount").textContent = videos.length;
  const list = document.getElementById("videoList");
  list.innerHTML = "";
  videos.forEach((v) => {
    const div = document.createElement("div");
    div.className = "video-item" + (currentVideo && currentVideo.name === v.name ? " active" : "");
    div.innerHTML = `<div class="name">${v.name}</div><div class="meta"><span>${v.size_mb} MB</span><span>已切 ${v.clip_count} 条</span></div>`;
    div.onclick = () => selectVideo(v);
    list.appendChild(div);
  });
  if (!currentVideo && videos.length > 0) {
    const target = videos.find(v => v.name === savedState.last_video) || videos[0];
    selectVideo(target);
  }
}

function selectVideo(v) {
  if (currentVideo && currentVideo.name !== v.name) {
    persistState(true);
  }
  currentVideo = v;
  pendingSeekTime = (savedState.positions && savedState.positions[v.name]) ? Number(savedState.positions[v.name]) : 0;
  document.getElementById("currentTitle").textContent = v.name;
  player.src = "/api/video/" + encodeURIComponent(v.name);
  markState = "start";
  updateMarkBtn();
  startInput.value = 0;
  endInput.value = 0;
  loadVideosUIActive();
  loadClips(v.stem);
  persistState(true);
  toggleSidebar(false);
}

function loadVideosUIActive() {
  document.querySelectorAll(".video-item").forEach((el, idx) => {
    el.classList.toggle("active", videos[idx] && currentVideo && videos[idx].name === currentVideo.name);
  });
}

async function loadClips(stem) {
  const res = await fetch("/api/clips/" + encodeURIComponent(stem));
  const data = await res.json();
  const clips = data.clips || [];
  currentClips = clips;
  currentMarkers = data.markers || [];
  document.getElementById("clipCount").textContent = clips.length;
  document.getElementById("clipsContainer").innerHTML = clips.map(c =>
    `<div class="clip-row"><span><b>${c.wav}</b> (${c.start}s - ${c.end}s)</span><span style="color:#8b949e;">${c.text}</span></div>`
  ).join("") || '<div class="hint">暂无切片</div>';
  renderTimeline();
}

async function scanNonMandarin() {
  if (!currentVideo) return setStatus("请先选择视频", true);
  const btn = document.getElementById("scanBtn");
  btn.disabled = true;
  btn.textContent = "🔍 扫描中...";
  setStatus("正在用 SenseVoiceSmall + Silero VAD 极速扫描整期视频中的非普通话片段（首次需下载 230M 模型，之后每期约 5~10 秒）...");
  try {
    const res = await fetch("/api/scan/" + encodeURIComponent(currentVideo.name), { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "扫描失败");
    currentMarkers = data.markers || [];
    renderTimeline();
    setStatus(`✅ 扫描完成！共检测 ${data.total_segments} 段人声，标出 ${currentMarkers.length} 处疑似非普通话（紫色块），点击紫块即可直达试听！`);
  } catch (e) {
    setStatus("❌ 扫描失败: " + e.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "🔍 扫描非普通话";
  }
}

function updateMarkBtn() {
  if (markState === "start") {
    markBtn.textContent = "标记开始 (快捷键 M)";
    markBtn.className = "mark-start";
  } else {
    markBtn.textContent = "标记结束 (快捷键 M)";
    markBtn.className = "mark-end";
  }
}

function toggleMark() {
  const t = Number(player.currentTime.toFixed(2));
  if (markState === "start") {
    startInput.value = t;
    endInput.value = t;
    markState = "end";
    setStatus(`已标记开始时间: ${t}s，继续播放并在结束处再按一次 M`);
  } else {
    endInput.value = t;
    markState = "start";
    player.pause();
    setStatus(`已标记结束时间: ${t}s（时长 ${(t - Number(startInput.value)).toFixed(2)}s），请输入文本后点击输出切片`);
    clipText.focus();
  }
  updateMarkBtn();
  renderActiveSeg();
}

function previewSegment() {
  const s = Number(startInput.value);
  const e = Number(endInput.value);
  if (e <= s) return;
  player.currentTime = s;
  player.playbackRate = 1.0;
  player.play();
  const check = setInterval(() => {
    if (player.currentTime >= e || player.paused) {
      player.pause();
      clearInterval(check);
    }
  }, 80);
}

async function exportClip() {
  if (!currentVideo) return setStatus("请先选择视频", true);
  const btn = document.getElementById("exportBtn");
  btn.disabled = true;
  setStatus("正在切分视频并转换为 16kHz WAV ...");
  try {
    const res = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video: currentVideo.name,
        start: Number(startInput.value),
        end: Number(endInput.value),
        text: clipText.value,
        also_add_to_dataset: document.getElementById("alsoDataset").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "导出失败");
    setStatus("✅ " + data.message);
    clipText.value = "";
    loadClips(currentVideo.stem);
    loadVideos(true);
  } catch (e) {
    setStatus("❌ " + e.message, true);
  } finally {
    btn.disabled = false;
  }
}

function setStatus(msg, isErr = false) {
  statusMsg.textContent = msg;
  statusMsg.className = "status" + (isErr ? " err" : "");
}

// Bilibili-style Spacebar: hold > 220ms = 2x/3x fast forward; short tap = play/pause
document.addEventListener("keydown", (e) => {
  const tag = document.activeElement.tagName;
  if (tag === "TEXTAREA" || tag === "INPUT") return;

  if (e.code === "Space") {
    e.preventDefault();
    if (e.repeat) return;
    spaceDownTime = Date.now();
    spaceTimer = setTimeout(() => {
      isFastForwarding = true;
      const spd = Number(holdSpeedSel.value);
      player.playbackRate = spd;
      if (player.paused) player.play();
      speedBadge.textContent = `⚡ ${spd}.0x 快进中`;
      speedBadge.classList.add("show");
    }, 220);
  } else if (e.code === "KeyM") {
    e.preventDefault();
    toggleMark();
  } else if (e.code === "BracketLeft") {
    e.preventDefault();
    startInput.value = player.currentTime.toFixed(2);
    renderActiveSeg();
  } else if (e.code === "BracketRight") {
    e.preventDefault();
    endInput.value = player.currentTime.toFixed(2);
    renderActiveSeg();
  } else if (e.code === "ArrowRight") {
    e.preventDefault();
    const step = e.shiftKey ? 0.05 : (e.altKey ? 2.0 : 0.2);
    player.currentTime = Math.min(player.duration || 0, player.currentTime + step);
    updatePlayhead();
    ensurePlayheadVisible(false);
  } else if (e.code === "ArrowLeft") {
    e.preventDefault();
    const step = e.shiftKey ? 0.05 : (e.altKey ? 2.0 : 0.2);
    player.currentTime = Math.max(0, player.currentTime - step);
    updatePlayhead();
    ensurePlayheadVisible(false);
  }
});

document.addEventListener("keyup", (e) => {
  const tag = document.activeElement.tagName;
  if (tag === "TEXTAREA" || tag === "INPUT") return;

  if (e.code === "Space") {
    e.preventDefault();
    clearTimeout(spaceTimer);
    if (isFastForwarding) {
      isFastForwarding = false;
      player.playbackRate = 1.0;
      speedBadge.classList.remove("show");
    } else {
      if (player.paused) player.play();
      else player.pause();
    }
  }
});

loadVideos(true);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7861)
