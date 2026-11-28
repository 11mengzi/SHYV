"""Compact profile view derived from explicit memories only."""

KIND_LABELS = {
    "preference": "偏好",
    "dislike": "不喜欢",
    "goal": "长期目标/计划",
    "project": "正在进行的项目",
    "explicit": "用户明确要求记住",
    "identity": "称呼/身份信息",
    "birthday": "生日",
    "work_context": "工作/学习背景",
    "project_progress": "项目进展",
    "task": "待办/下一步",
}

def build_profile(memories, max_items=8, max_chars=900):
    groups = {}
    for item in memories:
        kind = item.get("kind", "episodic")
        if kind not in KIND_LABELS:
            continue
        content = str(item.get("content", "")).strip()
        if content:
            groups.setdefault(kind, []).append(content)
    lines, used = [], 0
    for kind in ("identity", "birthday", "work_context", "preference", "dislike", "goal", "project", "project_progress", "task", "explicit"):
        values = groups.get(kind, [])
        if not values:
            continue
        line = f"{KIND_LABELS[kind]}：" + "；".join(values[:max_items])
        if used + len(line) > max_chars:
            remain = max_chars - used
            if remain > len(KIND_LABELS[kind]) + 4:
                lines.append(line[:remain])
            break
        lines.append(line)
        used += len(line)
    return "\n".join(lines)
