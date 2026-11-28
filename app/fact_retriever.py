"""事实库检索：命中就直接返回答案，不经过模型。

设计要点：
- 不用向量/embedding（198M 模型做 embedding 不准，而且没必要）
- 两步匹配：① key 是问句的子串（最可靠，key 越长越具体）；② 字符二元组重叠率
- 低于阈值就放弃，交给模型或回答「我不确定」，绝不猜

用法：
    from fact_retriever import FactBase
    fb = FactBase("facts.jsonl")
    hit = fb.lookup("美国首都是什么")   # -> ("美国的首都是华盛顿。", 分数, 命中的key) 或 None
"""
from __future__ import annotations

import json
import re

# 只保留中文、字母、数字，去掉标点和空白，避免"美国首都是什么？"和"美国首都是什么"匹配不上
_NORMALIZE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
# 问句里常见的无信息量成分，匹配前剔除，提高命中率
_QUESTION_NOISE = (
    "请问", "麻烦问一下", "你知道", "你知不知道", "能告诉我", "告诉我",
    "是什么", "是多少", "是哪个", "是哪里", "在哪里", "在哪个", "有哪", "有哪些",
    "多少", "几", "吗", "呢", "啊", "呀", "吧", "的",
)


def normalize(text: str) -> str:
    text = _NORMALIZE.sub("", str(text or "")).lower()
    for noise in _QUESTION_NOISE:
        text = text.replace(noise, "")
    return text


def variants(text: str) -> list[str]:
    """两种归一化：去掉疑问词（激进）和只去标点（保守），任一命中即可。"""
    raw = _NORMALIZE.sub("", str(text or "")).lower()
    out = [normalize(text), raw]
    return [v for v in dict.fromkeys(out) if v]


def bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i + 2] for i in range(len(text) - 1)}


class FactBase:
    def __init__(self, path: str, min_overlap: float = 0.62):
        self.entries = []
        self.min_overlap = min_overlap
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                fact = str(obj.get("fact", "")).strip()
                keys = [normalize(k) for k in obj.get("keys", []) if normalize(k)]
                if fact and keys:
                    self.entries.append((keys, fact))

    def __len__(self):
        return len(self.entries)

    def lookup(self, query: str):
        """返回 (答案, 匹配分, 命中的 key)；没命中返回 None。"""
        qs = variants(query)
        if not qs:
            return None

        best = None  # (score, len(key), fact, key)
        for keys, fact in self.entries:
          for key in keys:
            key_bi = bigrams(key)
            for q in qs:
                q_bi = bigrams(q)
                overlap = len(q_bi & key_bi) / max(1, len(q_bi | key_bi))

                if key in q:
                    # 子串命中：最可靠。key 越长越具体，给高分
                    score = 10.0 + len(key) * 0.5 + overlap
                elif overlap >= self.min_overlap:
                    score = overlap * 5.0
                else:
                    continue

                cand = (score, len(key), fact, key)
                if best is None or cand[:2] > best[:2]:
                    best = cand

        if best is None:
            return None
        score, _keylen, fact, key = best
        return fact, round(score, 3), key


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "facts.jsonl"
    fb = FactBase(path)
    print(f"载入 {len(fb)} 条事实\n")
    tests = [
        "美国首都是什么？", "美国首都是哪", "美国首都在哪",
        "中国首都是哪里？", "首都是哪", "水的沸点是多少",
        "一年有几个季节", "光速是多少", "一公里多少米",
        "你叫什么名字", "今天天气怎么样", "帮我写首诗",
        "日本的首都", "世界上最高的山是哪座", "1+1等于几",
    ]
    for t in tests:
        hit = fb.lookup(t)
        if hit:
            fact, score, key = hit
            print(f"  ✓ {t:24s} -> {fact[:40]}  (score={score}, key={key})")
        else:
            print(f"  ✗ {t:24s} -> 未命中（交给模型）")
