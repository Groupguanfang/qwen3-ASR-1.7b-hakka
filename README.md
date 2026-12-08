# Qwen3-ASR-1.7B 梅州客家话微调工作台 (Meizhou Hakka ASR)

基于 `Qwen/Qwen3-ASR-1.7B` 打造的本地梅州客家话语音转文字（ASR）录音、微调与对比测试工具，适配 Apple Silicon（MPS）与 CPU。

## 相关仓库
* **微调模型权重（Hugging Face）**：[nailyzero/qwen3-ASR-1.7b-hakka](https://huggingface.co/nailyzero/qwen3-ASR-1.7b-hakka)
* **代码仓库（GitHub）**：[Groupguanfang/qwen3-ASR-1.7b-hakka](https://github.com/Groupguanfang/qwen3-ASR-1.7b-hakka)

## 核心功能
1. **提词器快速录音（240 句日常梅州话）**：内置 12 类梅州日常高频场景（`prompts_meizhou.json`），支持普通话意译 / 客家话常用字两种标注风格，一键保存并切换下一句。
2. **手机局域网 HTTPS 录音**：支持自动生成本地自签名证书，手机连同一 Wi-Fi 打开即可用麦克风录音。
3. **防遗忘增量 LoRA 微调**：支持全量微调与增量微调（100% 新增录音 + 随机复习旧录音 Experience Replay），带音频特征预缓存加速。
4. **微调前后 A/B 对比**：同一段录音并排对比基础模型与微调模型的识别结果与耗时（RTF）。

## 快速开始

```bash
# 安装依赖（需要 uv）
uv sync

# 启动本地 Web 工作台
uv run app.py
```

### 命令行推理（直接使用已发布的梅州话微调模型）
```bash
uv run transcribe.py samples/test_01.wav \
  --model nailyzero/qwen3-ASR-1.7b-hakka \
  --source huggingface
```

### 命令行 LoRA 微调
```bash
# 全量微调
uv run finetune_lora.py --output outputs/meizhou-v1 --epochs 4 --lr 1.5e-4

# 增量微调（基于已有输出模型继续训，防遗忘）
uv run finetune_lora.py --output outputs/meizhou-v1 --incremental --replay-ratio 0.3 --epochs 3 --lr 1e-4
```
