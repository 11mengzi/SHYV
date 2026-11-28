#!/usr/bin/env python3
"""Validate Nano-Anima chat SFT JSON before spending GPU time."""
import argparse
import json
from pathlib import Path

ALLOWED = {"system", "user", "assistant"}

def inspect(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("SFT 文件顶层必须是 JSON 数组。")
    seen, valid, warnings, assistant_chars = set(), 0, [], 0
    for index, item in enumerate(data, 1):
        messages = item.get("messages") if isinstance(item, dict) else None
        if messages is None and isinstance(item, dict) and "user" in item and "assistant" in item:
            messages = [{"role":"user", "content":item["user"]}, {"role":"assistant", "content":item["assistant"]}]
        if not isinstance(messages, list):
            warnings.append(f"第 {index} 条：缺少 messages 数组，跳过")
            continue
        roles, normalized, has_user, has_assistant = [], [], False, False
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in ALLOWED:
                warnings.append(f"第 {index} 条：存在非法消息或角色")
                continue
            role = msg["role"]
            content = str(msg.get("content", "")).strip()
            if not content:
                warnings.append(f"第 {index} 条：存在空消息")
                continue
            roles.append(role)
            normalized.append((role, content))
            has_user |= role == "user"
            has_assistant |= role == "assistant"
            if role == "assistant":
                assistant_chars += len(content)
                if len(content) < 4:
                    warnings.append(f"第 {index} 条：assistant 回复过短，检查是否为无意义样本")
            if len(content) > 6000:
                warnings.append(f"第 {index} 条：单条消息超过 6000 字符，建议拆分或检查截断")
        if not (has_user and has_assistant):
            warnings.append(f"第 {index} 条：必须同时包含 user 和 assistant 消息")
            continue
        if roles and roles[-1] != "assistant":
            warnings.append(f"第 {index} 条：最后一条消息不是 assistant，训练目标可能不完整")
        key = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
        if key in seen:
            warnings.append(f"第 {index} 条：发现完全重复对话")
            continue
        seen.add(key)
        valid += 1
    if len(data) < 100:
        warnings.append("样本少于 100 条：适合流程测试，不足以支撑可靠的聊天能力提升")
    if valid < 2:
        warnings.append("有效对话少于 2 条，无法划分训练集和验证集")
    return len(data), valid, assistant_chars, warnings


def main():
    parser = argparse.ArgumentParser(description="检查 Nano-Anima SFT 数据质量")
    parser.add_argument("path", nargs="?", default="sft_data.json")
    args = parser.parse_args()
    total, valid, chars, warnings = inspect(args.path)
    print(f"总样本：{total} | 有效样本：{valid} | assistant 字符数：{chars}")
    if warnings:
        print("\n需要检查：")
        for item in warnings[:100]:
            print("- " + item)
        if len(warnings) > 100:
            print(f"- 另有 {len(warnings)-100} 条警告未显示")
    else:
        print("未发现明显格式问题。注意：格式合格不代表回答内容正确。")
    return 1 if valid < 2 else 0

if __name__ == "__main__":
    raise SystemExit(main())
