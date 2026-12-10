#!/usr/bin/env python3
"""
Local LoRA fine-tuning script for Qwen3-ASR on Apple Silicon (MPS) / CUDA / CPU.
Supports:
  - Feature pre-caching (faster multi-epoch training)
  - Incremental fine-tuning with Experience Replay (trains on 100% new samples + replay% old samples
    on top of the previous checkpoint, preventing catastrophic forgetting)

Usage:
  # Full training
  uv run finetune_lora.py --output outputs/meizhou-v1 --epochs 5

  # Incremental training (auto-resumes from outputs/meizhou-v1 if it exists)
  uv run finetune_lora.py --output outputs/meizhou-v1 --incremental --replay-ratio 0.3 --epochs 3 --lr 1e-4
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import librosa
import qwen_asr  # noqa: F401 - registers qwen3_asr with transformers AutoConfig/AutoModel
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoProcessor


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_manifest(manifest_path: Path) -> list[dict]:
    records = []
    if not manifest_path.exists():
        return records
    dataset_dir = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rel_audio = item["audio"]
            audio_p = Path(rel_audio)
            if not audio_p.is_absolute():
                audio_p = dataset_dir / audio_p
            if audio_p.exists() and item.get("text", "").strip():
                records.append({
                    "id": rel_audio,
                    "audio": str(audio_p),
                    "text": item["text"].strip(),
                })
    return records


def build_training_sample(processor, audio_path: str, target_text: str, language: str):
    wav, _ = librosa.load(audio_path, sr=16000, mono=True)
    msgs = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    prefix = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    lang_header = f"language {language}<asr_text>" if language else ""
    eos = processor.tokenizer.eos_token or ""
    full_text = prefix + lang_header + target_text + eos

    prefix_inputs = processor(text=[prefix], audio=[wav], return_tensors="pt", padding=True)
    full_inputs = processor(text=[full_text], audio=[wav], return_tensors="pt", padding=True)

    prefix_len = prefix_inputs["input_ids"].shape[1]
    labels = full_inputs["input_ids"].clone()
    labels[:, :prefix_len] = -100
    full_inputs["labels"] = labels
    return full_inputs


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen3-ASR locally")
    parser.add_argument("--manifest", type=str, default="dataset/manifest.jsonl")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--source", choices=["modelscope", "huggingface", "local"], default="modelscope")
    parser.add_argument("--output", type=str, default="outputs/meizhou-v1")
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--language", type=str, default="Hakka")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--incremental", action="store_true", help="Resume from output dir & train new + replay old")
    parser.add_argument("--replay-ratio", type=float, default=0.3, help="Fraction of old samples to replay (default: 0.3)")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    all_records = load_manifest(manifest_path)
    if not all_records:
        print(f"Error: no valid samples found in {manifest_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output).resolve()
    state_file = out_dir / "trained_audios.json"
    trained_ids: set[str] = set()
    if state_file.exists():
        try:
            trained_ids = set(json.loads(state_file.read_text(encoding="utf-8")))
        except Exception:
            trained_ids = set()

    use_resume = args.incremental and out_dir.exists() and (out_dir / "config.json").exists()
    if use_resume:
        new_records = [r for r in all_records if r["id"] not in trained_ids]
        old_records = [r for r in all_records if r["id"] in trained_ids]
        if not new_records:
            print("[Info] 没有检测到未训练的新录音！如需重训全部数据，请取消勾选「增量微调」。", flush=True)
            sys.exit(0)
        replay_count = min(len(old_records), max(20, int(len(old_records) * args.replay_ratio)))
        replay_records = random.sample(old_records, replay_count) if replay_count > 0 else []
        records = new_records + replay_records
        print(
            f"[Incremental] 增量模式：新增 {len(new_records)} 条 + 随机复习旧数据 {len(replay_records)}/{len(old_records)} 条 "
            f"(共 {len(records)} 条)，基于已有模型继续训练：{out_dir}",
            flush=True,
        )
        model_path = str(out_dir)
    else:
        records = list(all_records)
        print(f"[Full] 全量模式：共加载 {len(records)} 条样本", flush=True)
        model_path = args.model.strip()
        if not os.path.isdir(model_path) and args.source == "modelscope":
            cached_candidates = [
                Path.home() / ".cache/modelscope/hub/models" / model_path,
                Path.home() / ".cache/modelscope/hub" / model_path,
            ]
            local_hit = next((p for p in cached_candidates if (p / "config.json").exists()), None)
            if local_hit is not None:
                print(f"[Cache] 使用本地已缓存的 ModelScope 模型: {local_hit}", flush=True)
                model_path = str(local_hit)
            else:
                from modelscope import snapshot_download

                print(f"[ModelScope] Resolving {model_path} ...", flush=True)
                model_path = snapshot_download(model_path)

    device = resolve_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    print(f"[Load] Loading model on {device} ({dtype}) ...", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, fix_mistral_regex=True)
    base_model = AutoModel.from_pretrained(model_path, dtype=dtype, device_map=device)

    print(f"[Cache] Pre-processing {len(records)} audio samples into memory ...", flush=True)
    t_cache = time.perf_counter()
    cached_batches = [
        build_training_sample(processor, rec["audio"], rec["text"], args.language)
        for rec in records
    ]
    print(f"[Cache] Pre-processed {len(cached_batches)} samples in {time.perf_counter() - t_cache:.1f}s", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    thinker = get_peft_model(base_model.thinker, lora_cfg)
    thinker.print_trainable_parameters()

    optimizer = torch.optim.AdamW(thinker.parameters(), lr=args.lr)
    thinker.train()

    print(f"[Train] Starting LoRA fine-tuning: epochs={args.epochs}, lr={args.lr}", flush=True)
    t_start = time.perf_counter()

    indices = list(range(len(cached_batches)))
    for epoch in range(1, args.epochs + 1):
        random.shuffle(indices)
        total_loss = 0.0
        t_ep = time.perf_counter()
        for i in indices:
            raw_batch = cached_batches[i]
            batch = {
                k: v.to(device=device, dtype=dtype if v.is_floating_point() else None)
                for k, v in raw_batch.items()
            }
            optimizer.zero_grad()
            outputs = thinker(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(thinker.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        avg_loss = total_loss / len(indices)
        print(f"  Epoch {epoch}/{args.epochs} | avg_loss = {avg_loss:.4f} | {time.perf_counter() - t_ep:.1f}s", flush=True)

    elapsed = time.perf_counter() - t_start
    print(f"[Train] Finished in {elapsed:.1f}s. Merging LoRA weights ...", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    base_model.thinker = thinker.merge_and_unload()
    if getattr(base_model, "generation_config", None) is not None:
        if not getattr(base_model.generation_config, "do_sample", False):
            base_model.generation_config.temperature = None
    base_model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)

    updated_trained = trained_ids.union(r["id"] for r in all_records if r in records)
    state_file.write_text(json.dumps(sorted(updated_trained), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved fine-tuned model to: {out_dir} (累计已训 {len(updated_trained)} 条)", flush=True)


if __name__ == "__main__":
    main()
