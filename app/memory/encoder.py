"""Rule-based memory candidate extraction.

LEGACY, NOT WIRED: the V0.18+ runtime never calls `extract_candidates`; the only
path into long-term memory is an explicit `/remember` command. `chat.py` imports
`contains_sensitive_hint` from this module and nothing else. These rules are
retained (and still covered by `memory_test.py`) because re-enabling automatic
extraction is likely, but nothing in the default path uses them today.
"""
import re

RULES = [
    ("preference", re.compile(r"(?:我喜欢|我很喜欢|我偏好|我更喜欢|我倾向于)([^。！？\n]{2,100})"), 0.88, 0.85),
    ("dislike", re.compile(r"(?:我不喜欢|我讨厌|我不想要)([^。！？\n]{2,100})"), 0.88, 0.82),
    ("goal", re.compile(r"(?:我的目标是|我希望|我打算|我计划|我想要)([^。！？\n]{3,120})"), 0.82, 0.88),
    ("project", re.compile(r"(?:我正在开发|我在做|我正在做|我的项目是)([^。！？\n]{2,120})"), 0.86, 0.90),
    ("project_progress", re.compile(r"(?:我的项目|这个项目|SHYV)(?:现在|目前)?(?:已经|刚刚)?(?:完成了|实现了|进入了|升级到|更新到)([^。！？\n]{2,120})"), 0.82, 0.84),
    ("task", re.compile(r"(?:我接下来要|我需要|我准备先|下一步我会)([^。！？\n]{2,120})"), 0.80, 0.76),
    ("episodic", re.compile(r"(?:我今天|我昨天|刚才我)([^。！？\n]{3,120})"), 0.72, 0.58),
    ("identity", re.compile(r"(?:我叫|我的名字是|以后叫我)([^。！？\n]{1,40})"), 0.94, 0.92),
    # Only first-person formulations may be attributed to the user. Avoid the
    # broad "生日是" pattern, which incorrectly captures third-person facts.
    ("birthday", re.compile(r"(?:我的生日是|我生日是|我出生于)([^。！？\n]{2,40})"), 0.92, 0.90),
    ("work_context", re.compile(r"(?:我目前在做|我现在从事|我的工作是)([^。！？\n]{2,100})"), 0.86, 0.78),
    ("explicit", re.compile(r"(?:请记住|记住这件事|以后请记得|以后都)([^。！？\n]{2,120})"), 0.96, 0.95),
]


SENSITIVE_HINTS = ("身份证", "银行卡", "信用卡", "密码", "验证码", "住址", "家庭住址",
                   "疾病", "病史", "诊断", "用药", "抑郁症", "焦虑症", "性取向",
                   "性生活", "宗教信仰", "政治立场", "犯罪记录")


def contains_sensitive_hint(text):
    value = str(text)
    # Catch common explicit sensitive topics and card-like digit sequences,
    # including numbers separated by spaces or hyphens.
    digits = re.sub(r"[\s-]", "", value)
    return (any(term in value for term in SENSITIVE_HINTS)
            or bool(re.search(r"(?<!\d)\d{13,19}(?!\d)", digits)))


def extract_candidates(text):
    text = str(text).strip()
    # Potentially sensitive content is never auto-added to long-term memory.
    if contains_sensitive_hint(text):
        return []
    found, seen = [], set()
    for kind, pattern, confidence, importance in RULES:
        for match in pattern.finditer(text):
            value = match.group(1).strip(" ，,：:；;")
            if not value:
                continue
            content = value
            key = (kind, content)
            if key in seen:
                continue
            seen.add(key)
            found.append({"kind": kind, "content": content, "confidence": confidence,
                          "importance": importance, "source": "explicit_conversation"})
    return found
