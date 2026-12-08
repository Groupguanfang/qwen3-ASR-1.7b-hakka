# Hakka ASR Local Test Workspace

本地梅州客家话语音识别测试与微调工作区（适配 Apple Silicon M1 Max / CPU）。

## 快速开始

### 1. 录一段梅州客家话测试音频（默认 8 秒，16kHz 单声道 WAV）
```bash
uv run record_sample.py samples/test_01.wav --seconds 8
```

### 2. 用 Qwen3-ASR 识别（默认走 ModelScope 下载 + MPS 加速）
```bash
# 使用官方 Qwen3-ASR-1.7B
uv run transcribe.py samples/test_01.wav

# 或指定你找到的 Qwen3-ASR-1.7B-hakka（填 ModelScope/HuggingFace 完整仓库名或本地路径）
uv run transcribe.py samples/test_01.wav --model <作者名>/Qwen3-ASR-1.7B-hakka

# 测试纯 CPU 推理速度
uv run transcribe.py samples/test_01.wav --device cpu
```
