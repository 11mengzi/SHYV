"""Nano-Anima V0.7.2 training entry point.

Supports random-init pretraining -> SFT, periodic atomic checkpoints,
optimizer/scheduler/scaler/RNG resume, validation-best restoration, and
per-invocation optimizer-step budgets.
"""
import argparse
import array
import hashlib
import json
import math
import os
import random
import shutil
import signal
import tempfile
import sqlite3
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
from torch.utils.data import DataLoader, default_collate
from tokenizers import Tokenizer

from config import ModelConfig
from model import AnimaConfig, NanoAnimaModel, native_gqa_supported
from dataset import PretrainDataset, SFTChatDataset
from train_tokenizer import train_custom_tokenizer


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Cooperative shutdown. Cloud instances are preempted with SIGTERM and users
# stop jobs with Ctrl-C; both must reach an optimizer-step boundary so the
# latest checkpoint is written instead of losing the whole save interval.
_STOP_REQUEST = {"requested": False, "reason": None}


def stop_requested():
    return bool(_STOP_REQUEST["requested"])


def stop_reason():
    return _STOP_REQUEST["reason"] or "终止请求"


def install_stop_handlers():
    """Convert SIGINT/SIGTERM into a checkpoint-then-exit request.

    A second signal restores the default behaviour so an operator can always
    hard-kill a job that is stuck inside a long kernel.
    """
    counter = {"n": 0}

    def handler(signum, frame):
        counter["n"] += 1
        if counter["n"] == 1:
            _STOP_REQUEST["requested"] = True
            try:
                name = signal.Signals(signum).name
            except ValueError:
                name = str(signum)
            _STOP_REQUEST["reason"] = name
            print(f"\n收到 {name}：将在当前 optimizer step 边界保存 checkpoint 后退出。"
                  "再次发送信号可强制中断（会丢失本次未保存进度）。", flush=True)
            return
        print(f"\n收到第 {counter['n']} 次信号：强制中断，本次未保存最新进度。", flush=True)
        signal.signal(signum, signal.SIG_DFL)
        raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            # Not in the main thread (e.g. a test harness) - skip silently.
            pass


def amp_settings(device):
    if device.type != "cuda":
        return nullcontext, None
    if torch.cuda.is_bf16_supported():
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16), None
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=True)
    return lambda: torch.autocast("cuda", dtype=torch.float16), scaler


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tokenizer_fingerprint(tokenizer):
    """Short stable hash of the tokenizer, used to detect vocabulary drift."""
    try:
        payload = tokenizer.to_str()
    except Exception:
        return "unknown"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def tokenize_corpus_to_cache(corpus_path, tokenizer, output_dir, corpus_hash, rebuild=False, cache_name="corpus"):
    """Stream UTF-8 lines into a uint32 token cache instead of holding the whole corpus in RAM."""
    os.makedirs(output_dir, exist_ok=True)
    cache_path = os.path.join(output_dir, f"{cache_name}.token_ids.u32")
    meta_path = cache_path + ".json"
    tokenizer_hash = hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()
    boundary_policy = "append-eos-per-record-v1"
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("Tokenizer 缺少 <|endoftext|> 特殊 Token；请重新训练 Tokenizer 后再开始预训练。")
    if not rebuild and os.path.isfile(cache_path) and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            expected_bytes = int(meta.get("token_count", -1)) * 4
            if (meta.get("corpus_sha256") == corpus_hash and
                    meta.get("tokenizer_sha256") == tokenizer_hash and
                    meta.get("boundary_policy") == boundary_policy and
                    os.path.getsize(cache_path) == expected_bytes and expected_bytes > 0):
                print(f"复用 Token 缓存：{cache_path}（{meta['token_count']:,} tokens）")
                return np.memmap(cache_path, dtype=np.uint32, mode="r"), int(meta["token_count"])
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass

    temp_path = cache_path + ".tmp"
    token_count = 0
    if array.array("I").itemsize != 4:
        raise RuntimeError("当前平台 unsigned int 不是 4 字节，无法创建 uint32 token cache。")
    try:
        with open(corpus_path, "r", encoding="utf-8") as source, open(temp_path, "wb") as target:
            for line in source:
                if not line:
                    continue
                ids = tokenizer.encode(line).ids
                if ids:
                    # Explicitly mark document boundaries; never silently concatenate unrelated documents.
                    ids.append(int(eos_id))
                    packed = array.array("I", ids)
                    packed.tofile(target)
                    token_count += len(ids)
        if token_count == 0:
            raise ValueError("预训练语料没有产生任何 Token，请检查语料和 Tokenizer。")
        os.replace(temp_path, cache_path)
        meta = {"corpus_sha256": corpus_hash, "tokenizer_sha256": tokenizer_hash,
                "token_count": token_count, "dtype": "uint32", "boundary_policy": boundary_policy}
        meta_temp = meta_path + ".tmp"
        with open(meta_temp, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)
        os.replace(meta_temp, meta_path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    print(f"Token 缓存已生成：{cache_path}（{token_count:,} tokens）")
    return np.memmap(cache_path, dtype=np.uint32, mode="r"), token_count


def validate_sft_json_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("SFT 文件必须是至少包含 2 条样本的 JSON 数组。")
    unique_keys = set()
    usable = 0
    for item in raw:
        if not isinstance(item, dict):
            continue
        messages = item.get("messages")
        if messages is None and "user" in item and "assistant" in item:
            messages = [{"role": "user", "content": item.get("user")},
                        {"role": "assistant", "content": item.get("assistant")}]
        if not isinstance(messages, list):
            continue
        has_assistant = any(
            isinstance(message, dict) and message.get("role") == "assistant"
            and str(message.get("content", "")).strip()
            for message in messages
        )
        has_user = any(
            isinstance(message, dict) and message.get("role") == "user"
            and str(message.get("content", "")).strip()
            for message in messages
        )
        if has_assistant and has_user:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            unique_keys.add(key)
            usable += 1
    if usable < 2 or len(unique_keys) < 2:
        raise ValueError("SFT 数据至少需要 2 条不同且包含非空 assistant 回复的有效样本。")
    print(f"SFT JSON 预检查通过：{len(raw)} 条原始记录，至少 {len(unique_keys)} 条不同有效样本。")


def split_corpus_file(corpus_path, output_dir, validation_ratio=0.05, seed=42):
    """Deterministic record holdout with disk-backed exact deduplication.

    Contract: each non-empty line is one independent document/record. Multi-line
    documents must be joined before calling this function. SQLite keeps the
    duplicate index off Python RAM for large corpora.
    """
    if not 0.0 < float(validation_ratio) < 1.0:
        raise ValueError("validation_ratio 必须在 0 和 1 之间。")
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "corpus.train.txt")
    val_path = os.path.join(output_dir, "corpus.validation.txt")
    train_temp, val_temp = train_path + ".tmp", val_path + ".tmp"
    db_path = os.path.join(output_dir, ".corpus_dedupe.tmp.sqlite3")
    threshold = int(float(validation_ratio) * 10_000)
    train_count = val_count = duplicate_count = 0
    first_record = None
    try:
        if os.path.exists(db_path):
            os.remove(db_path)
        db = sqlite3.connect(db_path)
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY)")
        with open(corpus_path, "r", encoding="utf-8") as source, \
             open(train_temp, "w", encoding="utf-8") as train_out, \
             open(val_temp, "w", encoding="utf-8") as val_out:
            for line in source:
                if not line.strip():
                    continue
                normalized = " ".join(line.split())
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                cursor = db.execute("INSERT OR IGNORE INTO seen(digest) VALUES (?)", (digest,))
                if cursor.rowcount == 0:
                    duplicate_count += 1
                    continue
                if first_record is None:
                    first_record = line if line.endswith("\n") else line + "\n"
                split_key = hashlib.sha256(f"{seed}:{digest}".encode("utf-8")).hexdigest()
                is_validation = int(split_key[:8], 16) % 10_000 < threshold
                output_line = line if line.endswith("\n") else line + "\n"
                if is_validation:
                    val_out.write(output_line); val_count += 1
                else:
                    train_out.write(output_line); train_count += 1
        db.close()
        # Ensure both partitions exist without loading a large partition into RAM.
        if train_count == 0 or val_count == 0:
            if train_count + val_count < 2:
                raise ValueError("去重后语料至少需要 2 条独立非空记录，才能建立训练/验证集。")
            if train_count == 0:
                with open(val_temp, "r+", encoding="utf-8") as source:
                    records = source.readlines()
                    moved = records.pop()
                    source.seek(0); source.writelines(records); source.truncate()
                with open(train_temp, "a", encoding="utf-8") as target: target.write(moved)
                train_count, val_count = 1, len(records)
            else:
                with open(train_temp, "r+", encoding="utf-8") as source:
                    records = source.readlines()
                    moved = records.pop()
                    source.seek(0); source.writelines(records); source.truncate()
                with open(val_temp, "a", encoding="utf-8") as target: target.write(moved)
                val_count, train_count = 1, len(records)
        os.replace(train_temp, train_path)
        os.replace(val_temp, val_path)
    finally:
        for temp_path in (train_temp, val_temp, db_path):
            if os.path.exists(temp_path):
                os.remove(temp_path)
    print(f"语料切分完成：训练 {train_count} 条，验证 {val_count} 条，跳过重复 {duplicate_count} 条。")
    return train_path, val_path, train_count, val_count


def evaluate(model, dataset, device, vocab_size, max_batches=50, ignore_index=None):
    if dataset is None or len(dataset) == 0:
        return None
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    amp, _ = amp_settings(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=ignore_index) if ignore_index is not None else torch.nn.CrossEntropyLoss()
    model.eval()
    values = []
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            x, y = (part.to(device) for part in batch)
            with amp():
                logits = model(x)
                loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            if torch.isfinite(loss):
                values.append(loss.float().item())
    model.train()
    return sum(values) / len(values) if values else None


def save_model_checkpoint(model, tokenizer, path):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path, safe_serialization=True)
    tokenizer.save(os.path.join(path, "tokenizer.json"))


def atomic_save_checkpoint(model, tokenizer, path, training_state=None):
    """Write a complete checkpoint into a temp dir, then atomically replace `path`.

    `path` is always either the previous complete directory or the new complete
    directory, never a half-written one. This matters for the validation-best
    checkpoint: it is the artifact a phase actually ships, so a crash while
    writing it must not destroy the only good copy.
    """
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    temp_dir = tempfile.mkdtemp(prefix=".nano-anima-checkpoint-", dir=parent)
    backup_dir = path + ".previous"
    try:
        save_model_checkpoint(model, tokenizer, temp_dir)
        if training_state is not None:
            torch.save(training_state, os.path.join(temp_dir, "training_state.pt"))
        if os.path.exists(backup_dir):
            shutil.rmtree(backup_dir, ignore_errors=True)
        if os.path.exists(path):
            os.replace(path, backup_dir)
        os.replace(temp_dir, path)
        if os.path.exists(backup_dir):
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
        # If the swap failed after moving the old directory aside, put it back.
        if not os.path.exists(path) and os.path.exists(backup_dir):
            os.replace(backup_dir, path)
        raise


def atomic_save_training_checkpoint(model, tokenizer, path, training_state):
    """Backwards-compatible alias: full training state, atomically."""
    atomic_save_checkpoint(model, tokenizer, path, training_state)


def capture_rng_state():
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def make_scheduler(optimizer, total_steps, warmup_steps, min_lr_ratio=0.1):
    total_steps = max(1, int(total_steps))
    warmup = min(max(0, int(warmup_steps)), max(0, total_steps - 1))
    floor = min(max(0.0, float(min_lr_ratio)), 1.0)

    def lr_lambda(step):
        if warmup and step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return max(floor, cosine) if floor > 0 else cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_sft_datasets(sft_path, tokenizer, max_length, seed):
    with open(sft_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError("SFT 文件必须是 JSON 数组。")

    # Remove exact duplicate records before splitting to reduce train/validation leakage.
    unique, seen = [], set()
    for item in raw:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    if len(unique) < 2:
        raise ValueError("去重后 SFT 数据不足 2 条，无法建立独立验证集。")

    indexed = list(enumerate(unique))
    random.Random(seed).shuffle(indexed)
    ordered = [item for _, item in indexed]
    val_count = max(1, min(len(ordered) - 1, int(round(len(ordered) * 0.05))))
    train_items, val_items = ordered[:-val_count], ordered[-val_count:]
    train_ds = SFTChatDataset(train_items, tokenizer, max_length)
    val_ds = SFTChatDataset(val_items, tokenizer, max_length)
    if not len(train_ds) or not len(val_ds):
        raise ValueError("SFT 数据经格式解析后训练集或验证集为空，请检查 messages 和 assistant 回复。")
    print(f"SFT 数据：原始 {len(raw)} 条；去重 {len(unique)} 条；训练 {len(train_ds)} 条；验证 {len(val_ds)} 条。")
    return train_ds, val_ds


def make_training_state(phase, epoch, next_batch_idx, global_step, best_val,
                        optimizer, scheduler, scaler, data_hash, run_signature):
    return {
        "format_version": 1,
        "phase": phase,
        "epoch": int(epoch),
        "next_batch_idx": int(next_batch_idx),
        "global_step": int(global_step),
        "best_val": best_val,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng_state(),
        "data_sha256": data_hash,
        "run_signature": run_signature,
    }


def run_phase(model, tokenizer, dataset, val_dataset, phase, output_dir, config,
              args, device, data_hash, resume_state=None, step_budget=None):
    if not len(dataset):
        raise ValueError(f"{phase} 数据集为空。")
    is_sft = phase == "sft"
    batch_size = 1 if is_sft else args.batch_size
    loader_batches = math.ceil(len(dataset) / batch_size)
    steps_per_epoch = math.ceil(loader_batches / args.grad_accum)
    total_steps = max(1, args.pretrain_epochs if not is_sft else args.sft_epochs) * steps_per_epoch
    lr = args.sft_learning_rate if is_sft else args.learning_rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.95))
    scheduler = make_scheduler(optimizer, total_steps,
                               args.warmup_steps if not is_sft else min(20, args.warmup_steps),
                               min_lr_ratio=args.min_lr_ratio)
    amp, scaler = amp_settings(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100) if is_sft else torch.nn.CrossEntropyLoss()

    start_epoch, start_batch, global_step, best_val = 0, 0, 0, None
    if resume_state is not None:
        if resume_state.get("phase") != phase:
            raise ValueError(f"续训 checkpoint 阶段为 {resume_state.get('phase')}，当前要求 {phase}。")
        if resume_state.get("data_sha256") != data_hash:
            raise ValueError("续训数据文件与 checkpoint 不一致。为避免错位训练，已停止。")
        if resume_state.get("run_signature") != args.run_signature:
            raise ValueError("续训关键参数与 checkpoint 不一致（上下文、batch、累积、轮数或学习率等）。")
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        if scaler is not None and resume_state.get("scaler"):
            scaler.load_state_dict(resume_state["scaler"])
        start_epoch = int(resume_state.get("epoch", 0))
        start_batch = int(resume_state.get("next_batch_idx", 0))
        global_step = int(resume_state.get("global_step", 0))
        best_val = resume_state.get("best_val")
        restore_rng_state(resume_state.get("rng"))
        print(f"[{phase}] 从 epoch={start_epoch + 1}, batch={start_batch + 1}, optimizer_step={global_step} 恢复。")

    best_path = os.path.join(output_dir, f"checkpoint-{phase}-best")
    latest_path = os.path.join(output_dir, f"checkpoint-{phase}-latest")
    last_checkpoint_time = time.monotonic()
    save_interval_seconds = max(0.0, float(args.save_minutes) * 60.0)
    last_log_time = time.monotonic()
    tokens_since_log = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    max_epochs = args.sft_epochs if is_sft else args.pretrain_epochs
    completed = True
    nonfinite_streak = 0

    def finalize_and_return(message):
        """Persist the latest checkpoint at an optimizer-step boundary, then stop."""
        state = make_training_state(phase, epoch, next_batch_idx, global_step, best_val,
                                    optimizer, scheduler, scaler, data_hash, args.run_signature)
        atomic_save_training_checkpoint(model, tokenizer, latest_path, state)
        print(message)
        return False, global_step

    def save_latest(reason=""):
        nonlocal last_checkpoint_time
        state = make_training_state(phase, epoch, next_batch_idx, global_step, best_val,
                                    optimizer, scheduler, scaler, data_hash, args.run_signature)
        atomic_save_training_checkpoint(model, tokenizer, latest_path, state)
        last_checkpoint_time = time.monotonic()
        print(f"[{phase}] checkpoint 已保存{reason}：step={global_step}")

    def time_save_due():
        """Time-based saving must also fire while optimizer updates are being skipped."""
        return save_interval_seconds > 0 and (time.monotonic() - last_checkpoint_time) >= save_interval_seconds

    for epoch in range(start_epoch, max_epochs):
        generator = torch.Generator()
        generator.manual_seed(args.seed + epoch)
        order = torch.randperm(len(dataset), generator=generator).tolist()
        num_batches = math.ceil(len(order) / batch_size)
        first_batch = start_batch if epoch == start_epoch else 0
        if first_batch > num_batches:
            raise ValueError("checkpoint 的 batch 位置超过当前数据集长度。")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss, seen_batches = 0.0, 0
        # Loss is averaged over this segment only when a run resumes mid-epoch.
        segment_note = "段内均值" if (epoch == start_epoch and first_batch > 0) else "epoch均值"

        for batch_idx in range(first_batch, num_batches):
            batch_indices = order[batch_idx * batch_size:(batch_idx + 1) * batch_size]
            batch = default_collate([dataset[index] for index in batch_indices])
            x, y = (part.to(device, non_blocking=True) for part in batch)
            group_start = (batch_idx // args.grad_accum) * args.grad_accum
            group_size = min(args.grad_accum, num_batches - group_start)
            with amp():
                logits = model(x)
                loss = criterion(logits.reshape(-1, config.vocab_size), y.reshape(-1))
                scaled_loss = loss / group_size
            if not torch.isfinite(loss):
                nonfinite_streak += 1
                print(f"[{phase}] 警告：非有限 loss（epoch={epoch + 1}, batch={batch_idx + 1}），"
                      f"第 {nonfinite_streak}/{args.max_nonfinite_skips} 次，跳过该 micro-batch。")
                optimizer.zero_grad(set_to_none=True)
                if nonfinite_streak >= args.max_nonfinite_skips:
                    raise FloatingPointError(
                        f"[{phase}] 连续 {nonfinite_streak} 次出现非有限 loss"
                        f"（epoch={epoch + 1}, batch={batch_idx + 1}），已停止训练，避免污染 checkpoint。"
                    )
                continue
            nonfinite_streak = 0
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            epoch_loss += float(loss.detach().float().item())
            seen_batches += 1
            tokens_since_log += int(x.numel())

            should_step = ((batch_idx + 1) % args.grad_accum == 0) or (batch_idx + 1 == num_batches)
            if not should_step:
                continue

            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm, error_if_nonfinite=False)
            next_batch_idx = batch_idx + 1
            if not torch.isfinite(grad_norm):
                # A single non-finite gradient used to abort the whole rental.
                nonfinite_streak += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"[{phase}] 警告：非有限梯度，第 {nonfinite_streak}/{args.max_nonfinite_skips} 次，"
                      "跳过本次 optimizer update。")
                if nonfinite_streak >= args.max_nonfinite_skips:
                    raise FloatingPointError(
                        f"[{phase}] 连续 {nonfinite_streak} 次出现非有限梯度，已停止训练，避免污染 checkpoint。"
                    )
                if time_save_due():
                    save_latest("（按时间）")
                if stop_requested():
                    return finalize_and_return(
                        f"收到 {stop_reason()}，已在 step={global_step} 保存 checkpoint 并退出。"
                        f"可用 --resume-from {latest_path} 继续。")
                continue
            nonfinite_streak = 0
            optimizer_updated = True
            if scaler is not None:
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_updated = scaler.get_scale() >= previous_scale
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if not optimizer_updated:
                print(f"[{phase}] AMP 检测到溢出，已跳过本次 optimizer update。")
                if time_save_due():
                    save_latest("（按时间）")
                if stop_requested():
                    return finalize_and_return(
                        f"收到 {stop_reason()}，已在 step={global_step} 保存 checkpoint 并退出。"
                        f"可用 --resume-from {latest_path} 继续。")
                continue
            scheduler.step()
            global_step += 1

            if global_step == 1 or global_step % args.log_interval == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                now = time.monotonic()
                elapsed = max(1e-6, now - last_log_time)
                throughput = tokens_since_log / elapsed
                memory_text = ""
                if device.type == "cuda":
                    allocated_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
                    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    peak_reserved_gib = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                    memory_text = (f" vram={allocated_gib:.2f}GiB"
                                   f" peak_alloc={peak_alloc_gib:.2f}GiB"
                                   f" peak_reserved={peak_reserved_gib:.2f}GiB")
                print(f"[{phase}] epoch={epoch+1}/{max_epochs} step={global_step} "
                      f"loss={epoch_loss/max(1,seen_batches):.4f}({segment_note}) lr={current_lr:.3e} "
                      f"tokens_per_sec={throughput:.0f}{memory_text}")
                last_log_time = now
                tokens_since_log = 0

            val_loss = None
            if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                val_loss = evaluate(model, val_dataset, device, config.vocab_size,
                                    max_batches=args.eval_batches, ignore_index=-100 if is_sft else None)
                print(f"[{phase}] step={global_step} val_loss={val_loss if val_loss is not None else 'N/A'}")
                if val_loss is not None and math.isfinite(val_loss) and (best_val is None or val_loss < best_val):
                    best_val = val_loss
                    atomic_save_checkpoint(model, tokenizer, best_path)

            saved_this_step = False
            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_latest()
                saved_this_step = True
            if not saved_this_step and time_save_due():
                save_latest("（按时间）")

            if step_budget is not None:
                step_budget["remaining"] -= 1
                if step_budget["remaining"] <= 0:
                    return finalize_and_return(
                        f"已达到本次运行 --max-steps 限额。可用 --resume-from {latest_path} 继续。")

            if stop_requested():
                return finalize_and_return(
                    f"收到 {stop_reason()}，已在 step={global_step} 保存 checkpoint 并退出。"
                    f"可用 --resume-from {latest_path} 继续。")

        # End-of-epoch validation and durable epoch-boundary resume point.
        val_loss = evaluate(model, val_dataset, device, config.vocab_size,
                            max_batches=args.eval_batches, ignore_index=-100 if is_sft else None)
        print(f"[{phase} 完成] epoch={epoch+1}/{max_epochs} "
              f"train_loss={epoch_loss/max(1,seen_batches):.4f} "
              f"val_loss={val_loss if val_loss is not None else 'N/A'} optimizer_step={global_step}")
        if val_loss is not None and math.isfinite(val_loss) and (best_val is None or val_loss < best_val):
            best_val = val_loss
            atomic_save_checkpoint(model, tokenizer, best_path)
        state = make_training_state(phase, epoch + 1, 0, global_step, best_val,
                                    optimizer, scheduler, scaler, data_hash, args.run_signature)
        atomic_save_training_checkpoint(model, tokenizer, latest_path, state)
        last_checkpoint_time = time.monotonic()
        start_batch = 0
        if stop_requested():
            print(f"收到 {stop_reason()}，已在 epoch={epoch + 1} 边界保存 checkpoint 并退出。"
                  f"可用 --resume-from {latest_path} 继续。")
            return False, global_step

    if os.path.isdir(best_path):
        best_model = NanoAnimaModel.from_pretrained(best_path).to(device)
        model.load_state_dict(best_model.state_dict())
        del best_model
        print(f"[{phase}] 已恢复验证集 Loss 最佳权重：{best_val:.4f}")
    else:
        print(f"[{phase}] 警告：未生成最佳验证 checkpoint，保留最后权重。")
    return completed, global_step


def read_version():
    """Read the VERSION file so --help never drifts from the shipped release."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERSION"), encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return "unknown"


def parse_args():
    parser = argparse.ArgumentParser(
        description=f"SHYV V{read_version()} 0.2B：从零预训练、按时间保存、断点续训"
    )
    parser.add_argument("--corpus", default="corpora.txt", help="UTF-8 中文预训练语料")
    parser.add_argument("--sft-data", default="sft_data.json", help="SFT JSON 数组")
    parser.add_argument("--output-dir", default="nano_anima_output")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--resume-from", default=None, help="包含 config.json、tokenizer.json、training_state.pt 的 latest checkpoint")
    parser.add_argument("--pretrain-epochs", type=int, default=ModelConfig.pretrain_epochs)
    parser.add_argument("--sft-epochs", type=int, default=ModelConfig.sft_epochs)
    parser.add_argument("--batch-size", type=int, default=ModelConfig.batch_size)
    parser.add_argument("--max-length", type=int, default=ModelConfig.max_length)
    parser.add_argument("--grad-accum", type=int, default=ModelConfig.gradient_accumulation_steps)
    parser.add_argument("--max-steps", type=int, default=0, help="本次启动最多执行多少个优化器更新；0 表示不限制")
    parser.add_argument("--save-steps", type=int, default=ModelConfig.save_steps)
    parser.add_argument("--eval-steps", type=int, default=ModelConfig.eval_steps)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--save-minutes", type=float, default=15.0, help="按时间间隔保存 latest checkpoint；0 表示关闭")
    parser.add_argument("--log-interval", type=int, default=10, help="每多少个 optimizer step 输出一次训练日志")
    parser.add_argument("--max-nonfinite-skips", type=int, default=3,
                        help="连续多少次非有限 loss/梯度后才终止（单次先跳过该 step）")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1,
                        help="余弦退火的最低学习率比例；0 表示退火到 0")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="显存不足时启用梯度检查点（会降低速度）")
    parser.add_argument("--rebuild-token-cache", action="store_true", help="忽略已有 Token 缓存并重新分词")
    parser.add_argument("--learning-rate", type=float, default=ModelConfig.learning_rate)
    parser.add_argument("--sft-learning-rate", type=float, default=ModelConfig.sft_learning_rate)
    parser.add_argument("--weight-decay", type=float, default=ModelConfig.weight_decay)
    parser.add_argument("--warmup-steps", type=int, default=ModelConfig.warmup_steps)
    parser.add_argument("--max-grad-norm", type=float, default=ModelConfig.max_grad_norm)
    parser.add_argument("--seed", type=int, default=ModelConfig.seed)
    parser.add_argument("--pretrain-only", action="store_true", help="只做预训练，不进入 SFT")
    parser.add_argument("--device", default=ModelConfig.device)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1 or args.max_length < 128 or args.grad_accum < 1:
        raise ValueError("batch-size/grad-accum 必须大于 0，max-length 至少为 128。")
    if args.pretrain_epochs < 1 or args.sft_epochs < 1 or args.save_steps < 0 or args.eval_steps < 0:
        raise ValueError("训练轮数必须大于 0，save/eval steps 不能为负数。")
    if args.max_steps < 0 or args.eval_batches < 1 or args.log_interval < 1 or args.save_minutes < 0:
        raise ValueError("max-steps/save-minutes 不能为负数，eval-batches/log-interval 必须大于 0。")
    if args.max_nonfinite_skips < 1:
        raise ValueError("--max-nonfinite-skips 至少为 1。")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise ValueError("--min-lr-ratio 必须在 0 和 1 之间。")
    if not os.path.isfile(args.corpus) and not args.resume_from:
        raise FileNotFoundError(f"找不到预训练语料：{args.corpus}")
    if not args.pretrain_only and not os.path.isfile(args.sft_data):
        raise FileNotFoundError(f"找不到 SFT 数据：{args.sft_data}。如需先单独预训练，请加 --pretrain-only。")
    if not args.pretrain_only:
        validate_sft_json_file(args.sft_data)

    set_seed(args.seed)
    install_stop_handlers()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 CUDA。")
    print(f"运行设备：{device}")
    print(f"PyTorch：{torch.__version__} | SDPA：PyTorch scaled_dot_product_attention（自动选择可用内核）")
    if device.type == "cuda":
        print(f"BF16 支持：{torch.cuda.is_bf16_supported()}")
    native_gqa = native_gqa_supported()
    if ModelConfig.use_native_gqa and not native_gqa:
        # Silent fallback multiplies KV memory and attention FLOPs by
        # num_attention_heads / num_key_value_heads on every layer.
        ratio = ModelConfig.num_attention_heads // ModelConfig.num_key_value_heads
        print(f"警告：当前 PyTorch 不支持 SDPA 的 enable_gqa（需要 >= 2.5）。"
              f"GQA 将回退为 repeat_interleave，KV 显存与注意力计算量约放大 {ratio} 倍。"
              "请升级 PyTorch 或改用不带 GQA 的布局。")
    else:
        print(f"原生 GQA（SDPA enable_gqa）：{'可用' if native_gqa else '已按配置关闭'}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU：{torch.cuda.get_device_name(0)} | 显存：{props.total_memory/1024**3:.1f} GB")

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    resume_state = None
    split_cache = None
    if args.resume_from:
        resume_dir = os.path.abspath(args.resume_from)
        if os.path.dirname(resume_dir) != output_dir:
            raise ValueError("为保留 best checkpoint 和 Token 缓存，--resume-from 必须位于 --output-dir 目录内。")
        state_path = os.path.join(resume_dir, "training_state.pt")
        if not os.path.isfile(state_path):
            raise FileNotFoundError(f"找不到训练状态文件：{state_path}")
        if not os.path.isfile(os.path.join(resume_dir, "tokenizer.json")):
            raise FileNotFoundError("续训 checkpoint 缺少 tokenizer.json。")
        tokenizer = Tokenizer.from_file(os.path.join(resume_dir, "tokenizer.json"))
        model = NanoAnimaModel.from_pretrained(resume_dir).to(device)
        expected_arch = (ModelConfig.hidden_size, ModelConfig.num_hidden_layers,
                         ModelConfig.num_attention_heads, ModelConfig.num_key_value_heads,
                         ModelConfig.intermediate_size)
        loaded_arch = (model.config.hidden_size, model.config.num_hidden_layers,
                       model.config.num_attention_heads, model.config.num_key_value_heads,
                       model.config.intermediate_size)
        if loaded_arch != expected_arch:
            raise ValueError(
                "该 checkpoint 与 SHYV 0.2B 架构不兼容。0.1B/53M checkpoint 不能直接续训为 0.2B；请使用全新 output-dir 从随机初始化开始训练。"
            )
        try:
            resume_state = torch.load(state_path, map_location="cpu", weights_only=False)
        except TypeError:
            resume_state = torch.load(state_path, map_location="cpu")
        print(f"从 checkpoint 恢复：phase={resume_state.get('phase')} epoch={resume_state.get('epoch')} step={resume_state.get('global_step')}")
        if args.max_length > model.config.max_position_embeddings:
            raise ValueError("max-length 超过 checkpoint 的上下文长度。")
    else:
        # Build a document-level holdout first. The validation text must never
        # participate in tokenizer vocabulary training.
        split_cache = split_corpus_file(args.corpus, output_dir, seed=args.seed)
        tokenizer_train_path, tokenizer_val_path, train_line_count, val_line_count = split_cache
        print(f"原始语料切分：训练 {train_line_count} 行；验证 {val_line_count} 行。Tokenizer 仅使用训练部分。")
        tokenizer = train_custom_tokenizer(
            tokenizer_train_path, args.tokenizer, ModelConfig.vocab_size)
        cfg = AnimaConfig(vocab_size=tokenizer.get_vocab_size(), architecture_id=ModelConfig.architecture_id, hidden_size=ModelConfig.hidden_size,
                          num_hidden_layers=ModelConfig.num_hidden_layers,
                          num_attention_heads=ModelConfig.num_attention_heads,
                          num_key_value_heads=ModelConfig.num_key_value_heads,
                          intermediate_size=ModelConfig.intermediate_size,
                          max_position_embeddings=ModelConfig.max_position_embeddings,
                          rms_norm_eps=ModelConfig.rms_norm_eps, rope_theta=ModelConfig.rope_theta,
                          use_native_gqa=ModelConfig.use_native_gqa)
        model = NanoAnimaModel(cfg).to(device)

    if tokenizer.get_vocab_size() != model.config.vocab_size:
        raise ValueError("Tokenizer 词表大小与模型配置不一致。")
    model.set_gradient_checkpointing(bool(args.gradient_checkpointing))
    params = sum(p.numel() for p in model.parameters())
    print(f"Nano-Anima 参数量：{params/1e6:.2f}M | vocab={model.config.vocab_size} | context={model.config.max_position_embeddings}")
    if model.config.vocab_size < ModelConfig.vocab_size:
        print(f"警告：实际词表 {model.config.vocab_size} 小于 BPE 目标 {ModelConfig.vocab_size}，"
              f"embedding 与 lm_head 因此更小，参数量 {params:,} 低于 0.2B 基准（198,565,248）。"
              "语料越大词表越接近目标；如需固定规模请增大语料或降低 min_frequency 之外的重建成本。")

    args.run_signature = {
        "architecture_id": ModelConfig.architecture_id,
        # The trained vocabulary is a corpus artifact, not a constant: with
        # min_frequency=2 a small corpus yields far fewer than 16000 tokens, so
        # embedding shape (and parameter count) changes with the data. Pin both
        # so a mismatched resume fails loudly instead of silently reshaping.
        "vocab_size": int(model.config.vocab_size),
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "hidden_size": ModelConfig.hidden_size,
        "num_hidden_layers": ModelConfig.num_hidden_layers,
        "num_attention_heads": ModelConfig.num_attention_heads,
        "num_key_value_heads": ModelConfig.num_key_value_heads,
        "use_native_gqa": ModelConfig.use_native_gqa,
        "intermediate_size": ModelConfig.intermediate_size,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "pretrain_epochs": args.pretrain_epochs,
        "sft_epochs": args.sft_epochs,
        "learning_rate": args.learning_rate,
        "sft_learning_rate": args.sft_learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio,
        "max_grad_norm": args.max_grad_norm,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "eval_batches": args.eval_batches,
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "split_algorithm": "sha256-record-holdout-v3-eos-nonoverlap",
        "seed": args.seed,
    }
    step_budget = {"remaining": args.max_steps} if args.max_steps > 0 else None

    phase_to_resume = resume_state.get("phase") if resume_state else None
    if args.pretrain_only and phase_to_resume == "sft":
        raise ValueError("当前 checkpoint 已进入 SFT 阶段，不能与 --pretrain-only 同时使用。")
    if phase_to_resume != "sft":
        if not os.path.isfile(args.corpus):
            raise FileNotFoundError(f"找不到预训练语料：{args.corpus}")
        corpus_hash = sha256_file(args.corpus)
        if split_cache is None:
            split_cache = split_corpus_file(args.corpus, output_dir, seed=args.seed)
        tokenizer_train_path, tokenizer_val_path, train_line_count, val_line_count = split_cache
        train_hash = sha256_file(tokenizer_train_path)
        val_hash = sha256_file(tokenizer_val_path)
        train_ids, train_count = tokenize_corpus_to_cache(
            tokenizer_train_path, tokenizer, output_dir, train_hash,
            rebuild=args.rebuild_token_cache, cache_name="corpus.train")
        val_ids, val_count = tokenize_corpus_to_cache(
            tokenizer_val_path, tokenizer, output_dir, val_hash,
            rebuild=args.rebuild_token_cache, cache_name="corpus.validation")
        train_ds = PretrainDataset(train_ids, args.max_length)
        val_ds = PretrainDataset(val_ids, args.max_length)
        if not len(train_ds) or not len(val_ds):
            raise ValueError(
                f"切分后训练/验证窗口不足（训练 {train_count} tokens，验证 {val_count} tokens）。"
                "请增加语料，或确保每行是一篇完整文档/较长段落。")
        print(f"预训练 Token 数：训练 {train_count:,}；验证 {val_count:,}；训练窗口：{len(train_ds):,}；验证窗口：{len(val_ds):,}")
        pretrain_resume = resume_state if phase_to_resume == "pretrain" else None
        complete, _ = run_phase(model, tokenizer, train_ds, val_ds, "pretrain", output_dir,
                                SimpleNamespace(vocab_size=model.config.vocab_size), args,
                                device, corpus_hash, pretrain_resume, step_budget)
        if not complete:
            return
        if args.pretrain_only:
            save_model_checkpoint(model, tokenizer, output_dir)
            print(f"预训练完成。模型保存在：{output_dir}")
            return

    if args.pretrain_only:
        print("已按 --pretrain-only 完成预训练；未执行 SFT。")
        return
    if not os.path.isfile(args.sft_data):
        raise FileNotFoundError(f"找不到 SFT 数据：{args.sft_data}")
    sft_hash = sha256_file(args.sft_data)
    sft_train, sft_val = build_sft_datasets(args.sft_data, tokenizer, args.max_length, args.seed)
    sft_resume = resume_state if phase_to_resume == "sft" else None
    complete, _ = run_phase(model, tokenizer, sft_train, sft_val, "sft", output_dir,
                            SimpleNamespace(vocab_size=model.config.vocab_size), args,
                            device, sft_hash, sft_resume, step_budget)
    if not complete:
        return
    save_model_checkpoint(model, tokenizer, output_dir)
    print(f"预训练 + SFT 全部完成。最终模型保存在：{output_dir}")
    print("请使用独立测试集评估；训练 Loss 下降不等于聊天能力必然提升。")


if __name__ == "__main__":
    main()
