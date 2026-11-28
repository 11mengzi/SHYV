"""Small, deterministic output-quality checks for SHYV."""
from __future__ import annotations
import re


def validate_reply(reply: str, max_chars: int = 1800) -> tuple[bool, str]:
    """Catch empty, oversized and obvious decoding-collapse output only."""
    text = str(reply or "").strip()
    if not text:
        return False, "我刚才没有生成有效回复。你可以换一种问法，或者把问题拆小一点。"
    if len(text) > max_chars:
        return False, "这个回答生成得有些失控了。我先不把可能不可靠的长内容发给你，我们可以把问题拆成几个小部分。"
    units = [x.strip() for x in re.split(r"[。！？!?\n]+", text) if len(x.strip()) >= 8]
    if len(units) >= 3:
        counts = {}
        for unit in units:
            counts[unit] = counts.get(unit, 0) + 1
        if max(counts.values(), default=0) >= 3:
            return False, "我刚才的回答出现了明显重复，可能没有正常组织好内容。我们换个方式继续吧。"
    compact = re.sub(r"\s+", "", text)
    for width in (8, 12, 16):
        if len(compact) >= width * 4:
            for start in range(min(20, len(compact) - width + 1)):
                phrase = compact[start:start + width]
                if compact.count(phrase) >= 4:
                    return False, "我刚才的回答似乎陷入了重复循环，先停止这段输出。你可以把问题缩小一点再问我。"
    return True, text
