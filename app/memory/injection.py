"""Conservative memory injection policy for small language models.

The controller is intentionally deterministic and dependency-free. It decides
whether memory is useful before retrieval, then limits the amount injected.
It does not attempt pronoun resolution: ambiguous references must abstain.
"""
from __future__ import annotations

import re


_RECALL_CUES = (
    "记得", "之前", "以前", "上次", "曾经", "我说过", "我告诉过",
    "我的", "我喜欢", "我偏好", "我生日", "我的生日", "叫什么", "是谁",
    "哪一天", "哪天", "什么时候", "多少岁", "什么名字", "哪个项目",
    "项目名称", "角色设定", "人物设定", "生日", "名字", "偏好", "设定",
)
_AMBIGUOUS_PRONOUNS = ("她", "他", "它", "他们", "她们", "那个人", "那位", "这个人")


class MemoryInjectionController:
    """Gate retrieval and bound context size to reduce memory noise."""

    def __init__(self, max_items: int = 3, max_chars: int = 900,
                 min_score: float = 0.20):
        self.max_items = max(1, int(max_items))
        self.max_chars = max(128, int(max_chars))
        self.min_score = max(0.0, float(min_score))

    @staticmethod
    def _has_explicit_entity(query: str, store) -> bool:
        try:
            return bool(store.match_entities_in_text(query, limit=5))
        except Exception:
            # A retrieval policy must fail closed if entity resolution fails.
            return False

    def decide(self, query: str, store) -> dict:
        text = str(query or "").strip()
        if not text:
            return {"retrieve": False, "reason": "empty_query", "min_score": self.min_score}

        # Pronouns without a named subject are unsafe for a tiny model: the
        # current CLI does not yet pass a resolved discourse referent here.
        has_pronoun = any(word in text for word in _AMBIGUOUS_PRONOUNS)
        has_entity = self._has_explicit_entity(text, store)
        has_recall_cue = any(cue in text for cue in _RECALL_CUES)
        if has_pronoun and not has_entity:
            return {"retrieve": False, "reason": "unresolved_pronoun", "min_score": self.min_score}
        if not (has_entity or has_recall_cue):
            return {"retrieve": False, "reason": "no_memory_intent", "min_score": self.min_score}
        return {"retrieve": True, "reason": "explicit_entity" if has_entity else "recall_intent",
                "min_score": self.min_score}

    def select(self, query: str, candidates: list[dict]) -> list[dict]:
        """Keep only sufficiently relevant, non-sensitive, compact candidates."""
        selected, seen = [], set()
        for item in candidates:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            if item.get("sensitivity", "normal") != "normal":
                continue
            mid = item["id"]
            if mid in seen:
                continue
            score = float(item.get("_retrieval_score", 0.0))
            # Entity-lane hits are assigned 0.92 by MemoryManager; lexical and
            # summary matches must clear the conservative threshold.
            if score < self.min_score:
                continue
            selected.append(item)
            seen.add(mid)
            if len(selected) >= self.max_items:
                break
        return selected

    def render(self, manager, memories: list[dict]) -> str:
        """Render a bounded memory packet; summaries cannot crowd out facts."""
        lines, used, summary_count = [], 0, 0
        for item in memories:
            is_summary = item.get("kind") == "conversation_summary"
            if is_summary and summary_count >= 1:
                continue
            label = "对话摘要" if is_summary else str(item.get("kind", "记忆"))
            content = re.sub(r"\s+", " ", str(item.get("content", ""))).strip()
            if not content:
                continue
            # Attach provenance so the model can distinguish user-confirmed facts
            # from heuristic candidates. Never inject sensitive records.
            source = str(item.get("source", "unknown"))[:32]
            confirmed = bool(item.get("user_confirmed", False))
            confidence = item.get("confidence")
            meta = "用户确认" if confirmed else "自动提取/待核实"
            if confidence is not None:
                try:
                    meta += f", 置信记录={float(confidence):.2f}"
                except (TypeError, ValueError):
                    pass
            line = f"- [{label}; {meta}; 来源={source}] {content}"
            remaining = self.max_chars - used
            if remaining <= 0:
                break
            if len(line) > remaining:
                if remaining < 24:
                    break
                line = line[:remaining - 1] + "…"
            lines.append(line)
            used += len(line) + 1
            summary_count += int(is_summary)
        return "\n".join(lines)
