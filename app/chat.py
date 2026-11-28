import argparse
import json
import re
import uuid
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import NanoAnimaModel
from memory.manager import MemoryManager
from memory.encoder import contains_sensitive_hint
from context.builder import build_messages
from reliability import validate_reply


def sample_next_token(logits, temperature=0.8, top_p=0.9, top_k=40,
                      repetition_penalty=1.08, history_ids=None, repeat_exclude_ids=None,
                      generated_ids=None, no_repeat_ngram_size=3):
    original = logits.float()
    logits = original.clone()
    if history_ids and repetition_penalty > 1.0:
        excluded = set(repeat_exclude_ids or ())
        for token_id in set(history_ids[-128:]) - excluded:
            if token_id < 0 or token_id >= logits.shape[-1]:
                continue
            if logits[0, token_id] < 0:
                logits[0, token_id] *= repetition_penalty
            else:
                logits[0, token_id] /= repetition_penalty
    # Prevent a generated n-gram from being repeated. Apply only to generated
    # text, not the prompt, so ordinary words in the conversation stay usable.
    generated_ids = list(generated_ids or [])
    n = int(no_repeat_ngram_size)
    if n >= 2 and len(generated_ids) >= n - 1:
        prefix = tuple(generated_ids[-(n - 1):])
        banned = {generated_ids[i + n - 1] for i in range(len(generated_ids) - n + 1)
                  if tuple(generated_ids[i:i + n - 1]) == prefix}
        for token_id in banned:
            if 0 <= token_id < logits.shape[-1]:
                logits[0, token_id] = float("-inf")
    logits /= max(temperature, 1e-5)
    if top_k > 0:
        k = min(top_k, logits.shape[-1])
        threshold = torch.topk(logits, k).values[:, -1, None]
        logits[logits < threshold] = float("-inf")
    if 0 < top_p < 1:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        logits.scatter_(1, sorted_indices, sorted_logits.masked_fill(remove, float("-inf")))
    probs = F.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all() or probs.sum() <= 0:
        # Every candidate can be masked out when a wide repetition penalty meets
        # top-k and the no-repeat-ngram ban. Argmax over an all -inf row would
        # return token 0, so fall back to the unmasked distribution instead.
        fallback = F.softmax(original / max(temperature, 1e-5), dim=-1)
        if not torch.isfinite(fallback).all() or fallback.sum() <= 0:
            return torch.argmax(original, dim=-1, keepdim=True)
        return torch.multinomial(fallback, 1)
    return torch.multinomial(probs, 1)


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _strip_surrogates(text):
    """去掉孤立代理字符。tokenizers 的 ByteLevel 解码遇到非法 UTF-8 字节会产出它们，
    这种字符无法转成 Rust 字符串，会让下一轮 encode 直接抛 TypeError。"""
    if not isinstance(text, str):
        return text
    return _SURROGATE_RE.sub("", text)


def _as_text(value):
    """把任意消息内容转成 tokenizer 能接受的 str。"""
    if isinstance(value, str):
        return _strip_surrogates(value)
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


@torch.inference_mode()
def generate_reply(model, tokenizer, history, max_new_tokens=192, temperature=0.72, top_p=0.9,
                   top_k=40, repetition_penalty=1.10, device="cpu"):
    model.eval()
    max_context = int(model.config.max_position_embeddings)
    max_new_tokens = max(1, min(int(max_new_tokens), max_context - 1))
    prompt_budget = max_context - max_new_tokens

    def encode_message(message):
        role = _as_text(message.get("role")) or "user"
        content = _as_text(message.get("content"))
        header = tokenizer.encode(f"<|im_start|>{role}\n").ids
        body = tokenizer.encode(content).ids
        ending = tokenizer.encode("<|im_end|>\n").ids
        return header, body, ending

    # Preserve role markers and the system message. Trim message bodies, never
    # arbitrary serialized prompt tails that could lose role boundaries.
    system_parts = (encode_message(history[0])
                    if history and isinstance(history[0], dict) and history[0].get("role") == "system"
                    else ([], [], []))
    turns = [(m["role"], *encode_message(m)) for m in history[1:]
             if isinstance(m, dict) and m.get("role") in {"user", "assistant"}]
    assistant_prefix = tokenizer.encode("<|im_start|>assistant\n").ids
    system_header, system_body, system_end = system_parts
    fixed = len(system_header) + len(system_end) + len(assistant_prefix)
    budget = max(1, prompt_budget - fixed)

    # Keep the latest user turn, then add only complete older user/assistant pairs.
    kept = []
    used = 0
    cursor = len(turns) - 1
    if cursor >= 0 and turns[cursor][0] == 'user':
        role, header, body, ending = turns[cursor]
        kept.append((header, body, ending))
        used += len(header) + len(body) + len(ending)
        cursor -= 1
    while cursor >= 1:
        if turns[cursor - 1][0] != 'user' or turns[cursor][0] != 'assistant':
            cursor -= 1
            continue
        pair = turns[cursor - 1:cursor + 1]
        pair_len = sum(len(h) + len(b) + len(e) for _, h, b, e in pair)
        if used + pair_len > budget:
            break
        kept = [(h, b, e) for _, h, b, e in pair] + kept
        used += pair_len
        cursor -= 2

    if kept and used > budget:
        # Latest user message alone is too long; preserve its header and ending.
        header, body, ending = kept[-1]
        available = max(1, budget - len(header) - len(ending))
        kept = [(header, body[-available:], ending)]
        used = sum(len(h) + len(b) + len(e) for h, b, e in kept)

    turn_ids = [token for h, b, e in kept for token in (h + b + e)]
    system_allowance = max(0, prompt_budget - len(system_header) - len(system_end) -
                           len(assistant_prefix) - len(turn_ids))
    system_body = system_body[:system_allowance]
    ids = (system_header + system_body + system_end + turn_ids + assistant_prefix)
    if len(ids) > prompt_budget:
        # This can only occur for unusually large special-token headers.
        ids = ids[:prompt_budget]

    x = torch.tensor([ids], dtype=torch.long, device=device)
    cache_capacity = min(max_context, len(ids) + max_new_tokens)
    past = model.create_kv_cache(batch_size=1, max_length=cache_capacity,
                                 device=device, dtype=model.embed_tokens.weight.dtype)
    logits, past = model(x, past_key_values=past, use_cache=True, logits_to_keep=1)
    next_logits = logits[:, -1, :]
    end_id = tokenizer.token_to_id("<|im_end|>")
    # Structural tokens must remain available to the sampler; penalizing them
    # can suppress turn endings or corrupt role/control markers.
    repeat_exclude_ids = {
        token_id for token_id in (
            tokenizer.token_to_id("<|unk|>"),
            tokenizer.token_to_id("<|endoftext|>"),
            tokenizer.token_to_id("<|im_start|>"),
            tokenizer.token_to_id("<|im_end|>"),
        ) if token_id is not None
    }
    generated = []
    for _ in range(max_new_tokens):
        token = sample_next_token(next_logits, temperature, top_p, top_k,
                                  repetition_penalty, history_ids=generated,
                                  repeat_exclude_ids=repeat_exclude_ids,
                                  generated_ids=generated, no_repeat_ngram_size=3)
        token_id = token.item()
        if end_id is not None and token_id == end_id:
            break
        generated.append(token_id)
        if len(generated) >= max_new_tokens:
            break
        logits, past = model(token, past_key_values=past, use_cache=True,
                             validate_cache=False, logits_to_keep=1)
        next_logits = logits[:, -1, :]
    return _strip_surrogates(tokenizer.decode(generated)).strip()


def main():
    parser = argparse.ArgumentParser(description="SHYV V0.17.0 0.2B Lightweight Chat Runtime")
    parser.add_argument("--model-dir", default="nano_anima_output")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--top-p", type=float, default=0.88)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.12)
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto",
                        help="推理精度；auto 在 CUDA 上优先 BF16，否则 FP16，CPU 使用 FP32")
    parser.add_argument("--system", default="你叫 SHYV。")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype == "auto":
        if device.type == "cuda":
            inference_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            inference_dtype = torch.float32
    else:
        inference_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                           "fp32": torch.float32}[args.dtype]
        if device.type == "cpu" and inference_dtype != torch.float32:
            raise ValueError("当前聊天运行时的 CPU 模式仅支持 --dtype fp32")
        if device.type == "cuda" and inference_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise ValueError("当前 CUDA 设备不支持 BF16，请使用 --dtype fp16 或 auto")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = Tokenizer.from_file(f"{args.model_dir}/tokenizer.json")
    model = NanoAnimaModel.from_pretrained(args.model_dir).to(device=device, dtype=inference_dtype)
    memory = MemoryManager(f"{args.model_dir}/memory.db")
    history = []
    conversation_id = "conv_" + uuid.uuid4().hex[:12]
    print(f"SHYV V0.17.0（0.2B 轻量运行时）已加载，设备：{device}，精度：{inference_dtype}。/reset 清空当前聊天，/memories 查看记忆，/remember 内容 保存记忆，/remember-sensitive 内容 显式保存敏感记忆，/profile 查看画像，/forget ID 归档记忆，/delete ID 永久删除，/update ID 新内容更正记忆，/why ID 查看来源，/memory-search 关键词 检索，/memory-feedback ID useful|irrelevant|wrong 反馈记忆，/memory-export 导出，/summary 内容 保存摘要，/memory-clear CONFIRM 清空记忆，/link ID 关系 ID 建立关联，/related ID 查看关联，/entity-add 类型 名称 建立人物/项目实体，/entity-link 记忆ID 实体ID 关系 建立实体关联，/entities 记忆ID 查看实体，exit 退出。")
    while True:
        try:
            text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            # Closing the SQLite handle matters: WAL files are checkpointed here.
            print("\n已退出。")
            memory.close()
            break
        if text.lower() in {"exit", "quit"}:
            memory.close()
            break
        if text == "/reset":
            history = []
            print("已清空当前对话；长期记忆保留。")
            continue
        if text == "/memories":
            items = memory.store.list_active(30)
            if not items:
                print("目前还没有保存长期记忆。")
            else:
                for item in items:
                    print(f"{item['id']} [{item['kind']}] {item['content']}")
            continue
        if text == "/profile":
            print(memory.profile_text() or "用户画像还没有足够的明确记忆。")
            continue
        if text.startswith("/remember-sensitive "):
            content = text[len("/remember-sensitive "):].strip()
            mid, created = memory.remember(content, sensitivity="sensitive")
            print(("已保存为敏感记忆（默认不会自动注入对话）：" if created else "已更新：") + str(mid))
            continue
        if text.startswith("/remember "):
            content = text[len("/remember "):].strip()
            if contains_sensitive_hint(content):
                print("检测到可能的敏感内容，请确认后使用 /remember-sensitive 内容 显式保存。")
            else:
                mid, created = memory.remember(content)
                print(("已保存：" if created else "已更新：") + str(mid))
            continue
        if text.startswith("/forget "):
            mid = text[len("/forget "):].strip()
            ok = memory.store.forget(mid)
            print("已从日常回忆中归档。" if ok else "没有找到这条活动记忆。")
            continue
        if text.startswith("/delete "):
            mid = text[len("/delete "):].strip()
            ok = memory.store.permanently_delete(mid)
            print("已永久删除记忆及其关联。" if ok else "没有找到这条记忆。")
            continue
        if text.startswith("/memory-clear"):
            if text.strip() != "/memory-clear CONFIRM":
                print("此操作会永久删除全部记忆、历史版本、人物实体、关联、手动摘要和反馈记录。确认请准确输入：/memory-clear CONFIRM")
            else:
                count = memory.store.clear_all()
                conversation_id = "conv_" + uuid.uuid4().hex[:12]
                print(f"已永久清空全部记忆、历史版本、人物实体、关联、手动摘要和反馈记录（共 {count} 条记忆记录）。")
            continue
        if text.startswith("/why "):
            mid = text[len("/why "):].strip()
            item = memory.store.get_any(mid)
            if not item:
                print("没有找到这条记忆。")
            else:
                print(f"ID：{item['id']}\n内容：{item['content']}\n类型：{item['kind']}\n来源：{item['source']}\n可信度：{item['confidence']:.2f}\n重要性：{item['importance']:.2f}\n用户确认：{'是' if item.get('user_confirmed') else '否'}\n状态：{item['status']}\n创建时间：{item['created_at']}")
            continue
        if text.startswith("/memory-feedback "):
            parts = text.split(maxsplit=2)
            if len(parts) != 3 or not memory.feedback(parts[1], parts[2]):
                print("用法：/memory-feedback 记忆ID useful|irrelevant|wrong；记忆必须处于活动状态。")
            else:
                print("反馈已记录，后续检索会参考这条反馈。")
            continue
        if text.startswith("/memory-search "):
            query = text[len("/memory-search "):].strip()
            hits = memory.retrieve(query, limit=10)
            if not hits:
                print("没有找到相关记忆。")
            else:
                for item in hits:
                    print(f"{item['id']} [{item['kind']}] {item['content']}")
            continue
        if text == "/memory-export":
            out = Path(f"nano_anima_memory_export_{conversation_id}.json")
            out.write_text(json.dumps(memory.export_data(), ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"已导出：{out.resolve()}")
            continue
        if text.startswith("/summary "):
            summary = text[len("/summary "):].strip()
            if contains_sensitive_hint(summary):
                print("摘要包含可能的敏感内容，未保存。")
            else:
                sid = memory.store.save_summary(conversation_id, summary, topics=["user_supplied"])
                print("摘要已保存：" + str(sid))
            continue
        if text.startswith("/update "):
            payload = text[len("/update "):].strip()
            mid, sep, replacement = payload.partition(" ")
            if not sep or not replacement.strip():
                print("用法：/update 记忆ID 新内容")
            else:
                new_id, ok = memory.update_memory(mid, replacement.strip())
                print(("已更正，旧记忆已保留为历史版本：" if ok else "更正失败：未找到活动记忆或新内容为空。") + (str(new_id) if ok else ""))
            continue
        if text.startswith("/link "):
            parts = text.split()
            if len(parts) != 4:
                print("用法：/link 记忆ID 关系类型 另一个记忆ID（关系：related_to/supports/about/part_of）")
            else:
                ok = memory.store.add_relation(parts[1], parts[2], parts[3])
                print("关联已建立。" if ok else "关联失败：请检查两个活动记忆ID和关系类型。")
            continue
        if text.startswith("/related "):
            mid = text[len("/related "):].strip()
            items = memory.store.related_to(mid, limit=20)
            if not items:
                print("没有找到关联记忆。")
            else:
                for item in items:
                    print(f"{item['id']} [{item['relation']}] {item['content']}")
            continue
        if text.startswith("/entity-add "):
            parts = text.split(maxsplit=2)
            if len(parts) != 3:
                print("用法：/entity-add 类型 名称（类型：person/project/organization/place/topic）")
            else:
                eid, created = memory.store.add_entity(parts[1], parts[2])
                print(("实体已创建：" if created else "实体已存在：") + str(eid))
            continue
        if text.startswith("/entity-link "):
            parts = text.split(maxsplit=3)
            if len(parts) != 4:
                print("用法：/entity-link 记忆ID 实体ID 关系（如 mentioned / friend / works_on）")
            else:
                print("实体关联已建立。" if memory.store.link_entity(parts[1], parts[2], parts[3]) else "关联失败：请检查记忆ID和实体ID。")
            continue
        if text.startswith("/entities "):
            mid = text[len("/entities "):].strip()
            entities = memory.store.entities_for_memory(mid)
            if not entities:
                print("这条记忆尚未关联实体。")
            else:
                for entity in entities:
                    print(f"{entity['id']} [{entity['entity_type']}/{entity['memory_relation']}] {entity['canonical_name']}")
            continue
        if not text:
            continue
        history.append({"role":"user", "content":text})
        # One bounded memory lookup; no personality, emotion, reflection or auto-write pass.
        memories, _memory_decision = memory.retrieve_for_context(text, limit=5)
        memory_text = memory.format_memories(memories, max_chars=1000)
        model_history = build_messages(args.system, history, memory_text,
                                       max_recent_turns=8, reliability=True)
        try:
            answer = generate_reply(model, tokenizer, model_history, args.max_new_tokens,
                                    args.temperature, args.top_p, args.top_k,
                                    args.repetition_penalty, device=device)
        except KeyboardInterrupt:
            print("\n已中断本次生成。")
            history.pop()
            continue
        valid, checked_answer = validate_reply(answer)
        answer = checked_answer
        print("SHYV：" + answer)
        history.append({"role":"assistant", "content":answer})
        history = history[-24:]


if __name__ == "__main__":
    main()
