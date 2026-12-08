#!/usr/bin/env python3
"""
Local Gradio Web UI for Meizhou Hakka ASR testing, dataset collection, LoRA fine-tuning, and A/B comparison.

Usage:
  uv run app.py
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import soundfile as sf
import torch

ROOT_DIR = Path(__file__).parent
DATASET_DIR = ROOT_DIR / "dataset"
AUDIO_DIR = DATASET_DIR / "audio"
MANIFEST_PATH = DATASET_DIR / "manifest.jsonl"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PROMPTS_PATH = ROOT_DIR / "prompts_meizhou.json"

_MODEL_CACHE: dict[tuple[str, str, str], object] = {}


def load_prompts() -> list[dict]:
    if not PROMPTS_PATH.exists():
        return []
    return json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))


PROMPTS_ALL = load_prompts()
PROMPT_CATEGORIES = ["全部"] + list(dict.fromkeys(p["category"] for p in PROMPTS_ALL))


def filter_prompts(category: str) -> list[dict]:
    if not category or category == "全部":
        return PROMPTS_ALL
    return [p for p in PROMPTS_ALL if p["category"] == category]


def render_prompt_card(category: str, idx: int, label_style: str):
    items = filter_prompts(category)
    if not items:
        return "暂无提词文本。", "", 0
    idx = idx % len(items)
    item = items[idx]
    card = (
        f"### 第 {idx + 1} / {len(items)} 句 · 【{item['category']}】\n\n"
        f"> **普通话意思**：{item['mandarin']}\n>\n"
        f"> **梅州话参考**：{item['hakka']}"
    )
    default_label = item["mandarin"] if label_style == "普通话意译" else item["hakka"]
    return card, default_label, idx


def tp_save_and_next(audio_path: str, label_text: str, category: str, idx: int, label_style: str):
    if not audio_path:
        card, _, cur_idx = render_prompt_card(category, idx, label_style)
        return None, card, label_text, cur_idx, "请先录音再点保存。", get_dataset_summary()
    msg, summary = save_to_dataset(audio_path, label_text)
    next_card, next_label, next_idx = render_prompt_card(category, idx + 1, label_style)
    return None, next_card, next_label, next_idx, f"✅ {msg} → 已自动切到下一句", summary


def tp_step(category: str, idx: int, delta: int, label_style: str):
    card, label, new_idx = render_prompt_card(category, idx + delta, label_style)
    return None, card, label, new_idx, ""


def tp_reset_category(category: str, label_style: str):
    card, label, new_idx = render_prompt_card(category, 0, label_style)
    return None, card, label, new_idx, ""


def resolve_device(choice: str) -> str:
    if choice == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return choice


def get_model(model_id: str, source: str, device_choice: str):
    device = resolve_device(device_choice)
    key = (model_id.strip(), source, device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key], device, 0.0

    t0 = time.perf_counter()
    model_path = model_id.strip()
    if not os.path.isdir(model_path) and source == "modelscope":
        from modelscope import snapshot_download

        model_path = snapshot_download(model_path)

    from qwen_asr import Qwen3ASRModel

    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    model = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )
    _MODEL_CACHE[key] = model
    return model, device, time.perf_counter() - t0


def transcribe(audio_path: str, model_id: str, source: str, device_choice: str, language: str):
    if not audio_path:
        return "", "请先录音或上传音频文件。"

    try:
        model, device, load_sec = get_model(model_id, source, device_choice)
    except Exception as e:
        return "", f"模型加载失败：{e}"

    try:
        info = sf.info(audio_path)
        duration = info.duration
    except Exception:
        duration = 0.0

    lang_arg = None if not language or language == "Auto" else language
    t0 = time.perf_counter()
    try:
        results = model.transcribe(audio=audio_path, language=lang_arg)
    except Exception as e:
        return "", f"识别出错：{e}"
    elapsed = time.perf_counter() - t0

    texts = []
    langs = []
    for r in results:
        texts.append(getattr(r, "text", str(r)))
        langs.append(getattr(r, "language", "unknown"))

    text = "\n".join(texts).strip()
    rtf = f"{elapsed / duration:.3f}" if duration > 0 else "N/A"
    load_note = f"（首次加载模型耗时 {load_sec:.1f}s）" if load_sec > 0 else "（已命中缓存）"
    status = (
        f"设备: {device} | 识别语言: {', '.join(langs)} | "
        f"音频时长: {duration:.2f}s | 推理耗时: {elapsed:.2f}s | RTF: {rtf} {load_note}"
    )
    return text, status


def get_dataset_summary() -> str:
    if not MANIFEST_PATH.exists():
        return "当前数据集为空（0 条）。请先在「录音测试 & 攒数据」页面保存录音和校对文本。"
    lines = [l.strip() for l in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    recent = []
    for l in lines[-5:]:
        try:
            item = json.loads(l)
            recent.append(f"- {item.get('audio')}: {item.get('text')}")
        except Exception:
            pass
    return f"当前已保存 **{len(lines)}** 条标注数据。\n\n最近 5 条：\n" + ("\n".join(recent) if recent else "无")


def _sanitize_filename(text: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\r\n\t]', "", text).strip()
    s = re.sub(r"[，。！？、；：,.!?;:\s]+$", "", s)
    return (s or "untitled")[:60]


def save_to_dataset(audio_path: str, corrected_text: str):
    if not audio_path:
        return "没有可保存的音频。", get_dataset_summary()
    corrected_text = (corrected_text or "").strip()
    if not corrected_text:
        return "请先填写/校对文本后再保存。", get_dataset_summary()

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(audio_path)
    ext = src.suffix or ".wav"
    base = _sanitize_filename(corrected_text)
    dst = AUDIO_DIR / f"{base}{ext}"
    idx = 2
    while dst.exists():
        dst = AUDIO_DIR / f"{base}-{idx}{ext}"
        idx += 1
    shutil.copy2(src, dst)

    record = {
        "audio": str(dst.relative_to(DATASET_DIR)),
        "text": corrected_text,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with MANIFEST_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    count = sum(1 for _ in MANIFEST_PATH.open("r", encoding="utf-8"))
    return f"已保存到 {dst.name}（当前数据集共 {count} 条）", get_dataset_summary()


def run_finetune(
    base_model: str,
    source: str,
    output_name: str,
    epochs: int,
    lr: float,
    device_choice: str,
    incremental: bool,
    replay_ratio: float,
):
    if not MANIFEST_PATH.exists():
        yield "未找到 dataset/manifest.jsonl，请先保存至少几条录音数据。"
        return

    out_path = str(OUTPUTS_DIR / output_name.strip())
    cmd = [
        sys.executable,
        str(ROOT_DIR / "finetune_lora.py"),
        "--manifest", str(MANIFEST_PATH),
        "--model", base_model.strip(),
        "--source", source,
        "--output", out_path,
        "--epochs", str(int(epochs)),
        "--lr", str(float(lr)),
        "--device", device_choice,
        "--replay-ratio", str(float(replay_ratio)),
    ]
    if incremental:
        cmd.append("--incremental")
    logs = [f"执行命令: {' '.join(cmd)}\n"]
    yield "".join(logs)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        logs.append(line)
        yield "".join(logs)
    proc.wait()
    if proc.returncode == 0:
        _MODEL_CACHE.clear()
        logs.append(f"\n微调成功！现在可以去「微调前后对比」页，把微调模型路径填为：\n{out_path}\n")
    else:
        logs.append(f"\n微调异常退出，返回码: {proc.returncode}\n")
    yield "".join(logs)


def compare_models(audio_path: str, base_model: str, base_source: str, ft_model: str, device_choice: str, language: str):
    if not audio_path:
        return "", "", "请先录音或上传一段测试音频。"
    base_text, base_status = transcribe(audio_path, base_model, base_source, device_choice, language)
    if not ft_model or not os.path.isdir(ft_model.strip()):
        return base_text, "", f"基础模型：{base_status}\n微调模型路径不存在：{ft_model}"
    ft_text, ft_status = transcribe(audio_path, ft_model.strip(), "local", device_choice, language)
    return base_text, ft_text, f"【基础模型】{base_status}\n【微调模型】{ft_status}"


with gr.Blocks(title="梅州客家话 ASR 本地工作台") as demo:
    gr.Markdown(
        "# 梅州客家话 ASR 本地工作台\n"
        "集 **提词器批量录音 → 识别测试 → 本地 LoRA 微调 → 微调前后 A/B 对比** 于一体。"
    )

    with gr.Tab("1. 提词器快速录音（120句日常）"):
        gr.Markdown(
            "按你平时最自然的**梅州客家话**读出下面句子，点「保存并下一句」即可自动入库到 `dataset/manifest.jsonl`。\n"
            "💡 **提示**：先在右上角定好你的「目标标注风格」（普通话意译 / 客家话常用字），整批录音保持一致效果最好。"
        )
        tp_idx = gr.State(0)
        init_card, init_label, _ = render_prompt_card("全部", 0, "普通话意译")

        with gr.Row():
            tp_cat = gr.Dropdown(
                label="场景分类",
                choices=PROMPT_CATEGORIES,
                value="全部",
                scale=2,
            )
            tp_style = gr.Radio(
                label="目标标注风格（决定存入数据集的文字）",
                choices=["普通话意译", "客家话常用字"],
                value="普通话意译",
                scale=2,
            )

        tp_card = gr.Markdown(value=init_card)
        tp_label = gr.Textbox(
            label="本条保存的标注文本（可按你的习惯微调字词）",
            value=init_label,
            lines=2,
            interactive=True,
        )
        tp_audio = gr.Audio(
            label="点击麦克风录音（说完直接点下方「保存并下一句」）",
            sources=["microphone", "upload"],
            type="filepath",
        )

        with gr.Row():
            tp_prev_btn = gr.Button("← 上一句")
            tp_save_next_btn = gr.Button("保存并下一句 →", variant="primary", scale=2)
            tp_skip_btn = gr.Button("跳过 →")

        tp_status = gr.Textbox(label="操作状态", interactive=False)
        tp_dataset_md = gr.Markdown(value=get_dataset_summary)

        tp_cat.change(
            fn=tp_reset_category,
            inputs=[tp_cat, tp_style],
            outputs=[tp_audio, tp_card, tp_label, tp_idx, tp_status],
        )
        tp_style.change(
            fn=lambda cat, idx, style: render_prompt_card(cat, idx, style),
            inputs=[tp_cat, tp_idx, tp_style],
            outputs=[tp_card, tp_label, tp_idx],
        )
        tp_prev_btn.click(
            fn=lambda cat, idx, style: tp_step(cat, idx, -1, style),
            inputs=[tp_cat, tp_idx, tp_style],
            outputs=[tp_audio, tp_card, tp_label, tp_idx, tp_status],
        )
        tp_skip_btn.click(
            fn=lambda cat, idx, style: tp_step(cat, idx, 1, style),
            inputs=[tp_cat, tp_idx, tp_style],
            outputs=[tp_audio, tp_card, tp_label, tp_idx, tp_status],
        )
        tp_save_next_btn.click(
            fn=tp_save_and_next,
            inputs=[tp_audio, tp_label, tp_cat, tp_idx, tp_style],
            outputs=[tp_audio, tp_card, tp_label, tp_idx, tp_status, tp_dataset_md],
        )

    with gr.Tab("2. 自由录音测试"):
        with gr.Row():
            model_id = gr.Textbox(
                label="模型仓库 ID 或本地路径",
                value="Qwen/Qwen3-ASR-1.7B",
                scale=3,
            )
            source = gr.Dropdown(
                label="下载源",
                choices=["modelscope", "huggingface", "local"],
                value="modelscope",
                scale=1,
            )
            device_choice = gr.Dropdown(
                label="运行设备",
                choices=["auto", "mps", "cpu"],
                value="auto",
                scale=1,
            )
            language = gr.Dropdown(
                label="语言提示",
                choices=["Auto", "Hakka", "Chinese"],
                value="Auto",
                scale=1,
            )

        audio_input = gr.Audio(
            label="点击麦克风录音，或拖拽/上传音频",
            sources=["microphone", "upload"],
            type="filepath",
        )
        run_btn = gr.Button("开始识别", variant="primary")
        output_text = gr.Textbox(
            label="识别结果（可直接修改校对，用于保存到微调数据集）",
            lines=3,
            interactive=True,
        )
        status_box = gr.Textbox(label="运行状态与耗时", interactive=False)

        with gr.Row():
            save_btn = gr.Button("保存当前录音 + 校对文本到本地数据集")
            save_status = gr.Textbox(label="保存状态", interactive=False, scale=2)

        dataset_md = gr.Markdown(value=get_dataset_summary)

        run_btn.click(
            fn=transcribe,
            inputs=[audio_input, model_id, source, device_choice, language],
            outputs=[output_text, status_box],
        )
        save_btn.click(
            fn=save_to_dataset,
            inputs=[audio_input, output_text],
            outputs=[save_status, dataset_md],
        )

    with gr.Tab("2. 一键 LoRA 微调"):
        gr.Markdown("使用已保存的 `dataset/manifest.jsonl` 在本机 M1 Max 上执行 LoRA 微调，并自动合并导出新模型。")
        ft_dataset_md = gr.Markdown(value=get_dataset_summary)
        refresh_btn = gr.Button("刷新数据集统计")

        with gr.Row():
            ft_base_model = gr.Textbox(label="基础模型", value="Qwen/Qwen3-ASR-1.7B", scale=2)
            ft_source = gr.Dropdown(label="下载源", choices=["modelscope", "huggingface", "local"], value="modelscope", scale=1)
            ft_out_name = gr.Textbox(label="输出目录名（位于 outputs/ 下）", value="meizhou-v1", scale=1)

        with gr.Row():
            ft_epochs = gr.Number(label="训练轮数 (Epochs)", value=4, precision=0)
            ft_lr = gr.Number(label="学习率 (LR，增量建议 1e-4)", value=1.5e-4)
            ft_device = gr.Dropdown(label="训练设备", choices=["auto", "mps", "cpu"], value="auto")

        with gr.Row():
            ft_incremental = gr.Checkbox(
                label="开启增量微调（基于已有输出模型继续训：100% 新录音 + 随机复习旧录音，防遗忘）",
                value=True,
                scale=2,
            )
            ft_replay = gr.Slider(
                label="旧数据复习比例 (Replay Ratio)",
                minimum=0.1,
                maximum=1.0,
                step=0.1,
                value=0.3,
                scale=1,
            )

        ft_btn = gr.Button("开始本地 LoRA 微调", variant="primary")
        ft_log = gr.Textbox(label="训练日志", lines=14, interactive=False)

        refresh_btn.click(fn=get_dataset_summary, outputs=[ft_dataset_md])
        ft_btn.click(
            fn=run_finetune,
            inputs=[ft_base_model, ft_source, ft_out_name, ft_epochs, ft_lr, ft_device, ft_incremental, ft_replay],
            outputs=[ft_log],
        )

    with gr.Tab("3. 微调前后对比 (A/B)"):
        gr.Markdown("同一段梅州客家话录音，同时跑**基础模型**和**你微调后的模型**，直观对比效果变化。")
        with gr.Row():
            cmp_base_model = gr.Textbox(label="基础模型", value="Qwen/Qwen3-ASR-1.7B", scale=2)
            cmp_base_source = gr.Dropdown(label="基础模型来源", choices=["modelscope", "huggingface", "local"], value="modelscope", scale=1)
            cmp_ft_model = gr.Textbox(
                label="微调后模型本地路径",
                value=str(OUTPUTS_DIR / "meizhou-v1"),
                scale=2,
            )
        with gr.Row():
            cmp_device = gr.Dropdown(label="运行设备", choices=["auto", "mps", "cpu"], value="auto")
            cmp_lang = gr.Dropdown(label="语言提示", choices=["Auto", "Hakka", "Chinese"], value="Auto")

        cmp_audio = gr.Audio(
            label="录一段测试音频或上传音频",
            sources=["microphone", "upload"],
            type="filepath",
        )
        cmp_btn = gr.Button("同时识别并对比", variant="primary")

        with gr.Row():
            cmp_base_out = gr.Textbox(label="微调前（基础模型）", lines=4, interactive=False)
            cmp_ft_out = gr.Textbox(label="微调后（你的梅州模型）", lines=4, interactive=False)
        cmp_status = gr.Textbox(label="对比耗时详情", lines=2, interactive=False)

        cmp_btn.click(
            fn=compare_models,
            inputs=[cmp_audio, cmp_base_model, cmp_base_source, cmp_ft_model, cmp_device, cmp_lang],
            outputs=[cmp_base_out, cmp_ft_out, cmp_status],
        )


if __name__ == "__main__":
    cert_file = ROOT_DIR / "certs" / "cert.pem"
    key_file = ROOT_DIR / "certs" / "key.pem"
    if cert_file.exists() and key_file.exists():
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            ssl_certfile=str(cert_file),
            ssl_keyfile=str(key_file),
            ssl_verify=False,
        )
    else:
        demo.launch(server_name="0.0.0.0", server_port=7860)
