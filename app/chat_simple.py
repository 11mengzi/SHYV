"""最小聊天脚本：不依赖 memory/ 与 context/，只做 对话→生成→打印。

chat.py 的记忆层在第二轮会崩（TypeError: TextInputSequence must be str），
这个脚本绕开它，用最少的代码把模型跑起来，便于先验收模型本身。

    python chat_simple.py --model-dir runs/shyv_pretrain --dtype auto
    python chat_simple.py --model-dir runs/shyv_pretrain --system "你是一只猫"
"""
import argparse
import re
import os
import sys

import torch
from tokenizers import Tokenizer

from chat import generate_reply
from fact_retriever import FactBase
from model import NanoAnimaModel

DEFAULT_SYSTEM = "你是 SHYV。"


# ---------- 用户画像（记住用户自报的信息） ----------
_PROFILE_PATTERNS = [
    (re.compile(r"^我(?:的名字)?叫\s*([^\s，,。！？!?]{1,12})[。！!\s]*$"), "name"),
    (re.compile(r"^我的名字是\s*([^\s，,。！？!?]{1,12})[。！!\s]*$"), "name"),
    (re.compile(r"^我是\s*([^\s，,。！？!?]{1,12})[。！!\s]*$"), "name"),
    (re.compile(r"^我(?:最)?喜欢的颜色(?:是)?\s*([^\s，,。！？!?]{1,8})"), "color"),
    (re.compile(r"^我喜欢([红黄蓝绿黑白紫橙粉灰青棕银金色]{1,3})"), "color"),
]
# 这些不是自报，是提问——必须先排除
_QUERY_HINTS = ("什么", "啥", "谁", "哪", "吗", "呢", "?", "？")


def _resolve_asset(path, as_file=True):
    """默认路径优先按当前目录找，找不到就退回仓库根目录。

    这样无论从仓库根还是从 app/ 里启动，都能找到 facts.jsonl / profile.json。
    """
    if not path or os.path.isabs(path):
        return path
    if (os.path.isfile(path) if as_file else os.path.exists(path)):
        return path
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(repo_root, path)
    if (os.path.isfile(candidate) if as_file else True):
        return candidate
    return path

def _load_profile(path):
    import json as _json
    import os as _os
    if _os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as fh:
                return _json.load(fh)
        except (ValueError, OSError):
            return {}
    return {}


def _save_profile(path, data):
    import json as _json
    try:
        with open(path, "w", encoding="utf-8") as fh:
            _json.dump(data, fh, ensure_ascii=False, indent=1)
    except OSError:
        pass


def remember_user(text, profile):
    """如果这句是自报信息，写进 profile 并返回一句确认；否则返回 None。"""
    for pattern, field in _PROFILE_PATTERNS:
        m = pattern.match(text.strip())
        if not m:
            continue
        value = m.group(1).strip()
        if any(h in value for h in _QUERY_HINTS):
            return None          # "我叫什么" 属于提问，不是自报
        if field == "name" and value in ("一个学生", "学生", "人类", "机器人"):
            return None
        profile[field] = value
        return {"name": f"好的，{value}。", "color": f"记下了，你喜欢{value}。"}[field]
    return None


def answer_about_user(text, profile):
    """如果用户在问自己的信息，直接从 profile 答；否则返回 None。"""
    t = text.strip()
    if not t:
        return None
    asking_name = ("我叫什么" in t or "我是谁" in t or "我的名字" in t
                   or ("记得" in t and "我" in t and "名字" in t))
    if asking_name:
        return f"你叫{profile['name']}。" if profile.get("name") else None
    if "我喜欢什么颜色" in t or "我最喜欢什么颜色" in t:
        return f"你喜欢{profile['color']}。" if profile.get("color") else None
    return None


def main():
    parser = argparse.ArgumentParser(description="SHYV 最小聊天")
    parser.add_argument("--model-dir", default="runs/shyv_pretrain")
    parser.add_argument("--dtype", default="auto", choices=("auto", "fp16", "bf16", "fp32"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.12)
    parser.add_argument("--max-turns", type=int, default=8, help="保留最近多少轮对话")
    parser.add_argument("--facts", default="facts.jsonl",
                        help="事实库路径；命中则直接返回答案，不经过模型")
    parser.add_argument("--no-facts", action="store_true", help="关闭事实库，全部交给模型")
    parser.add_argument("--profile", default="profile.json",
                        help="用户画像文件，记住自报的名字/偏好")
    parser.add_argument("--no-memory", action="store_true", help="不记住用户信息")
    parser.add_argument("--show-source", action="store_true",
                        help="命中事实库时标注【事实库】")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.dtype == "auto":
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    print(f"加载模型 {args.model_dir} ...", flush=True)
    model = NanoAnimaModel.from_pretrained(args.model_dir).to(device=device, dtype=dtype).eval()
    tokenizer = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    args.facts = _resolve_asset(args.facts)
    args.profile = _resolve_asset(args.profile, as_file=False)
    facts = None
    if not args.no_facts and args.facts and os.path.isfile(args.facts):
        facts = FactBase(args.facts)
        print(f"事实库已载入：{len(facts)} 条（命中即直接回答，不经过模型）")
    print(f"就绪：{device} / {dtype}。输入 exit 退出，/reset 清空对话。\n")

    profile = {} if args.no_memory else _load_profile(args.profile)
    history = []
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            break
        if text == "/reset":
            history = []
            print("（已清空对话）")
            continue

        history.append({"role": "user", "content": text})
        # 只把 system + 最近若干轮交给模型，内容全部保证是 str
        messages = [{"role": "system", "content": str(args.system)}]
        for item in history[-args.max_turns * 2:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content:
                messages.append({"role": role, "content": content})

        if not args.no_memory:
            confirm = remember_user(text, profile)
            if confirm:
                _save_profile(args.profile, profile)
                print(f"SHYV：{confirm}\n")
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": confirm})
                continue
            about = answer_about_user(text, profile)
            if about:
                print(f"SHYV：{about}\n")
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": about})
                continue

        hit = facts.lookup(text) if facts is not None else None
        if hit is not None:
            answer = hit[0]
            answer = f"【事实库】{answer}" if args.show_source else answer
            print(f"SHYV：{answer}\n")
            history.append({"role": "assistant", "content": hit[0]})
            continue

        answer = generate_reply(model, tokenizer, messages,
                                max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature,
                                top_p=args.top_p, top_k=40,
                                repetition_penalty=args.repetition_penalty,
                                device=device)
        if not answer:
            answer = "（空回复）"
        print(f"SHYV：{answer}\n")
        history.append({"role": "assistant", "content": answer})

    print("再见。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
