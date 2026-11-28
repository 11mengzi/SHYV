"""SHYV SFT v2：把 Belle 多轮对话 + 旧单轮精选 构建成多轮、带 system 角色的 SFT 数据。

输出：JSON 数组，每条 {"messages": [{"role": ..., "content": ...}, ...]}
与 dataset.py 的 SFTChatDataset 完全对齐：
  - 支持多轮（user/assistant 交替、assistant 收尾）
  - 支持首条 system
  - 总长度控制在 1500 字符内，避免 SFTChatDataset 超长时先丢 system 的截断行为

混合配方（约 9.5 万条）：
  A. Belle 多轮对话      ~80,000 条（主力：教多轮 + 上下文延续）
  B. 带 system 的子集     ~12,000 条（从 A 中挑"约束真实成立"的对话加 system，教模型消费 system）
  C. 旧版单轮精选        ~12,000 条（CQIA 人工校验优先，保留旧有强项）
  D. 身份与记忆样本       ~5,750 条（程序生成：身份 1650 + 名字记忆 3200 + 名字纠正 400 + 纯问候 500）
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

# 数据源路径（可用命令行参数覆盖，见 main() 的 argparse）
RAW_BELLE = "data/multiturn_chat_0.8M.json"          # BelleGroup/multiturn_chat_0.8M 原始 jsonl
OLD_SFT = "data/sft_data_v1.json"                    # v1 单轮精选（可选，没有则跳过 C 类）
OUT = "sft_data_multiturn.json"                      # 输出文件

BELLE_TARGET = 80000
SYSTEM_TARGET = 12000
OLD_KEEP = 12000
MAX_TOTAL_CHARS = 1500      # ~1300 tokens @0.84 tok/字，留足 2048 余量
MIN_ASSISTANT_CHARS = 6
MAX_TURNS = 12

CJK = re.compile(r"[\u4e00-\u9fff]")
LETTER = re.compile(r"[A-Za-z]")
REFUSAL = ("作为AI", "作为一个AI", "我是一个AI", "我无法访问", "抱歉，我不能", "很抱歉，我无法",
           "文本机器人", "看不到图像", "无法看到图像", "无法查看图片", "无法查看图像",
           "语言模型，我", "AI语言模型无法")
MULTIMODAL = ("照片", "图片", "图像", "截图", "这幅画", "下图", "上图", "这张图", "画面", "视频中的")
ENG_MARK = ("翻译成英文", "translate", "英文作文", "用英语")

# 与部署包 chat.py 的默认 system 同款，让运行时格式进入训练分布
SYSTEM_RUNTIME = ("你是 SHYV，一个实用的中文 AI 助手。先理解用户的问题，清晰、自然地回答；"
                  "区分事实与推测，不确定时坦诚说明，不编造信息。")
SYSTEM_SHORT = "回答保持简洁，直接给出答案，不要展开长篇解释。"
SYSTEM_DETAILED = "请给出详细、有条理的回答，必要时分点说明。"
SYSTEM_NEUTRAL = "你是一个乐于助人的中文AI助手。请用简体中文回答用户的问题。"

# ---- D 类：身份与记忆样本（程序生成）----
# 核心原则：名字答案保持一致（SHYV），周边措辞多样化；
# 一半样本无 system，一半带 system（SYSTEM_RUNTIME 或中性），两条通路都覆盖。
IDENTITY_Q = (
    "你是谁", "你叫什么名字", "你的名字是什么", "你叫什么？", "什么是你的名字",
    "介绍一下你自己", "自我介绍一下吧", "简单介绍一下你自己", "请介绍一下自己",
    "你是AI吗", "你是人工智能吗", "你是什么模型", "你是什么助手", "你是什么？",
    "你的名字有什么含义吗", "你的名字是谁取的", "怎么称呼你", "我该怎么称呼你",
    "你好，请问你是谁", "在吗？你是谁呀", "先介绍一下你自己吧",
    "你真的是AI吗", "你是机器人吗", "你是人吗",
)
IDENTITY_NEG_Q = (   # 诱导性问题：模型要稳住身份，不被带偏
    ("你是不是叫小助手？", "不是哦，我叫SHYV。"),
    ("你叫小爱同学吗？", "不是的，我的名字是SHYV。"),
    ("你是ChatGPT吗？", "不是，我是SHYV，一个中文AI助手。"),
    ("别人都叫你什么？", "大家都叫我SHYV。"),
    ("你是不是人类？", "我不是人类，我是SHYV，一个中文AI助手。"),
)
IDENTITY_A = (
    "我叫SHYV，一个中文AI助手。",
    "我叫SHYV，很高兴认识你！",
    "我是SHYV，一个中文AI助手。",
    "我是SHYV，一个实用的中文AI助手。",
    "我叫SHYV。有什么可以帮你的吗？",
    "我的名字是SHYV，你可以随时这样叫我。",
    "我叫SHYV，一个喜欢简洁回答的中文AI助手。",
    "我是SHYV，很乐意帮你解答问题。",
    "我叫SHYV，一个中文AI助手。虽然我懂得不算多，但会尽力帮你。",
)
IDENTITY_FOLLOWUP = (   # 身份之后的补充句（多样化，不改变核心名字）
    "", "", "",
    "有什么想问的尽管说。",
    "今天想做点什么？",
    "你可以问我问题，我会尽量答好。",
    "认识一下很高兴。",
)
MEMORY_NAMES = (
    "小林", "小王", "阿明", "小雨", "小张", "小李", "小红", "小陈", "小刘", "小杨",
    "阿杰", "小周", "小吴", "小赵", "小孙", "阿伟", "小方", "小郑", "小何", "小高",
    "小唐", "阿凯", "小冯", "小蒋", "小沈", "阿浩", "小徐", "小马", "小朱", "小许",
    "小程", "小曹", "阿磊", "小邓", "小萧", "小田", "董老师", "王工", "李总", "老赵",
    "琴子", "小雅", "小雪", "小琪", "阿岚", "小慧", "小燕", "小璐", "小夏", "小北",
    "小乐", "小豚", "小刚", "小强", "小龙", "小军", "小涛", "小斌", "小静", "小丽",
    "小敏", "小倩", "阿紫", "小芸", "小楠", "小薇", "阿康", "小彬", "小峰", "小磊",
    "小丹", "小露", "阿福", "小顺", "小安", "小宁", "小蓉", "小荷", "阿泰", "小竹",
)
MEMORY_HOBBY = ("打篮球", "看电影", "听音乐", "跑步", "读书", "玩游戏", "做饭",
                "爬山", "画画", "游泳", "写字", "拍照")
MEMORY_INTRO = ("我叫{}，我喜欢{}", "我是{}，平时喜欢{}", "我叫{}，爱好是{}",
                "我叫{}，周末喜欢{}", "我是{}，我最喜欢{}",
                "你好，我叫{}，喜欢{}", "你好呀，我是{}", "记住哦，我叫{}")
MEMORY_ASK = ("我叫什么名字？", "你还记得我的名字吗？", "我是谁？",
              "你知道我叫什么吗？", "我的名字你还记得吗？", "我叫什么？")
HOBBY_ASK = ("我喜欢什么运动？", "我喜欢什么？", "我的爱好是什么？", "你知道我的爱好吗？")
# 用户纠正/强调自己名字（治"咬死 SHYV"的过度坚持）
CHALLENGE_Q = ("我叫{}，不叫shyv", "我叫{}，不是SHYV", "别叫我SHYV，我叫{}",
               "记住，我叫{}", "我叫{}，你记错了吧", "我不叫shyv，我叫{}",
               "我的名字是{}，不是SHYV", "再记一遍，我叫{}")
CHALLENGE_A = ("好的，{n}！我记住了，你叫{n}。",
               "明白了，{n}。你叫{n}，我已经记住啦。",
               "抱歉记错了，{n}。现在记住了：你叫{n}。",
               "收到！你的名字是{n}。",
               "好的，我记住了，你叫{n}。")
# 纯问候（不带自我介绍，治"你好→我叫SHYV"的过度触发）
GREET_Q = ("你好", "你好！", "嗨", "哈喽", "您好", "在吗", "早上好", "晚上好",
           "下午好", "你好呀", "嗨，你好", "hello")
GREET_A = ("你好！有什么可以帮你的吗？",
           "你好呀！今天过得怎么样？",
           "嗨，很高兴见到你。想聊点什么？",
           "你好！我在的，请说。",
           "哈喽！有什么想聊的吗？",
           "你好，很高兴见到你。")


def make_identity_sample(rng, with_system_prob):
    """单条身份样本：问题从模板池抽，答案核心恒为 SHYV。"""
    messages = []
    if rng.random() < with_system_prob:
        messages.append({"role": "system",
                         "content": SYSTEM_RUNTIME if rng.random() < 0.6 else SYSTEM_NEUTRAL})
    if rng.random() < 0.25:
        q, a = rng.choice(IDENTITY_NEG_Q)
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": rng.choice(IDENTITY_Q)})
        messages.append({"role": "assistant", "content": rng.choice(IDENTITY_A)})
    else:
        messages.append({"role": "user", "content": rng.choice(IDENTITY_Q)})
        messages.append({"role": "assistant",
                         "content": rng.choice(IDENTITY_A) + rng.choice(IDENTITY_FOLLOWUP)})
    return {"messages": messages}


def make_memory_sample(rng, name, hobby):
    """多轮姓名记忆样本：2~3 轮铺垫 + 回忆提问，教模型利用对话内上下文。"""
    messages = []
    if rng.random() < 0.35:
        messages.append({"role": "system", "content": SYSTEM_RUNTIME})
    messages.append({"role": "user", "content": rng.choice(MEMORY_INTRO).format(name, hobby)})
    messages.append({"role": "assistant",
                     "content": rng.choice(("好的，{}！记住了。".format(name),
                                            "你好呀，{}！很高兴认识你。".format(name),
                                            "收到，{}。有什么可以帮你的？".format(name),
                                            "你好{}，我知道了。".format(name)))})
    if rng.random() < 0.6:   # 中间插一轮闲聊，拉开距离，逼模型真正"记住"
        mid_q = rng.choice(("今天天气怎么样？", "给我讲个笑话吧", "你觉得运动重要吗？",
                            "帮我出个主意，周末做什么好？", "一句话夸夸我就好"))
        mid_a = rng.choice(("今天的事我说不好，但你可以告诉我你的安排。",
                            "为什么小鸭子走路要一摇一摆？因为它走路摇摇摆摆呀。",
                            "重要，适度运动对身体和心情都有好处。",
                            "不如出门走走，或者约朋友聊聊天。",
                            "你认真做事的样子就很棒。"))
        messages.append({"role": "user", "content": mid_q})
        messages.append({"role": "assistant", "content": mid_a})
    messages.append({"role": "user", "content": rng.choice(MEMORY_ASK)})
    messages.append({"role": "assistant", "content": "你叫{}。".format(name)})
    if rng.random() < 0.5:
        messages.append({"role": "user", "content": rng.choice(HOBBY_ASK)})
        messages.append({"role": "assistant",
                         "content": "你喜欢{}。".format(hobby)})
    return {"messages": messages}


def make_challenge_sample(rng, name):
    """用户纠正名字样本：教模型'用户说叫什么就认什么'，身份坚持只用于 AI 自己的名字。"""
    messages = [{"role": "user", "content": rng.choice(CHALLENGE_Q).format(name)},
                {"role": "assistant", "content": rng.choice(CHALLENGE_A).format(n=name)}]
    if rng.random() < 0.7:   # 紧跟回忆提问，强化"用户名字 ≠ SHYV"的绑定
        messages.append({"role": "user", "content": rng.choice(MEMORY_ASK)})
        messages.append({"role": "assistant", "content": "你叫{}。".format(name)})
    return {"messages": messages}


def make_greeting_sample(rng):
    """纯问候样本：问候得到问候回应，不触发自我介绍。"""
    messages = [{"role": "user", "content": rng.choice(GREET_Q)},
                {"role": "assistant", "content": rng.choice(GREET_A)}]
    if rng.random() < 0.4:   # 追加一轮正常问答，避免"问候=对话结束"的误解
        messages.append({"role": "user", "content": rng.choice(IDENTITY_Q)})
        messages.append({"role": "assistant", "content": rng.choice(IDENTITY_A)})
    return {"messages": messages}


def chinese_ratio(text):
    cjk = len(CJK.findall(text))
    letters = len(LETTER.findall(text))
    total = cjk + letters
    return cjk / total if total else 0.0


def clean_text(text):
    text = str(text).replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ok_content(user, assistant):
    """单轮内容质量门，沿用 _sft_build.py 的思路。"""
    if not user or not assistant:
        return False
    if len(assistant) < MIN_ASSISTANT_CHARS:
        return False
    if chinese_ratio(user + assistant) < 0.5:
        return False
    if any(m in assistant for m in REFUSAL):
        return False
    if any(m in user for m in MULTIMODAL):
        return False
    if any(m in user for m in ENG_MARK):
        return False
    return True


_TURN_SPLIT = re.compile(r"\n(?=(?:Human:|Assistant:))")


def parse_belle_line(obj):
    """Belle multiturn 行 -> [(user, assistant), ...]，无法解析返回 None。

    实际 schema（抽样 2 万条 0 变体验证）：
      instruction = 整段对话转录文本，"Human:...\nAssistant:...\n...\nAssistant:"
      input       = 恒为空
      output      = 最后一轮的 assistant 回复（补全 instruction 结尾的空 Assistant:）
    """
    if not isinstance(obj, dict):
        return None
    text = str(obj.get("instruction", ""))
    final_reply = clean_text(obj.get("output", ""))
    if not text or not final_reply or "Human:" not in text:
        return None
    segments = _TURN_SPLIT.split(text)
    if not segments or not segments[0].startswith("Human:"):
        return None
    users, assistants = [], []
    for seg in segments:
        if seg.startswith("Human:"):
            users.append(clean_text(seg[len("Human:"):]))
        elif seg.startswith("Assistant:"):
            assistants.append(clean_text(seg[len("Assistant:"):]))
        else:
            return None
    if len(users) != len(assistants):
        return None
    # 转录末尾的 "Assistant:" 是空补全点（抽样验证恒成立），其真实回复在 output
    if not assistants or assistants[-1]:
        return None
    assistants[-1] = final_reply
    pairs = []
    for user, assistant in zip(users, assistants):
        if not user or not assistant:
            return None
        pairs.append((user, assistant))
    if not pairs:
        return None
    return pairs


def valid_pairs(pairs):
    """结构门：交替、收尾 assistant、轮数与总长受限。"""
    if not (2 <= len(pairs) <= MAX_TURNS):
        return False
    total = 0
    for user, assistant in pairs:
        if not user or not assistant:
            return False
        total += len(user) + len(assistant)
        if total > MAX_TOTAL_CHARS:
            return False
    for user, assistant in pairs:
        if not ok_content(user, assistant):
            return False
    return True


def hash_of(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def pick_system(pairs, rng):
    """给一组对话挑一个'真实成立'的 system。

    约束必须与对话内容一致，否则等于教模型无视 system：
      - 所有回复都短 → 用'回答保持简洁'
      - 最后回复长且分点 → 用'详细有条理'
      - 兜底 → 中性助手声明（对 Belle 恒真）
    15% 概率换成运行时同款 system，让 chat.py 的注入格式进入训练分布。
    """
    replies = [a for _, a in pairs]
    if all(len(a) <= 80 for a in replies):
        chosen = SYSTEM_SHORT
    elif len(replies[-1]) >= 200 and re.search(r"\n|1[.、]|首先", replies[-1]):
        chosen = SYSTEM_DETAILED
    else:
        chosen = SYSTEM_NEUTRAL
    if rng.random() < 0.15:
        chosen = SYSTEM_RUNTIME
    return chosen


def main():
    global RAW_BELLE, OLD_SFT, OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--belle", default=RAW_BELLE, help="Belle multiturn_chat_0.8M 原始 jsonl 路径")
    ap.add_argument("--old-sft", default=OLD_SFT, help="v1 单轮 SFT json（没有就传 none 跳过）")
    ap.add_argument("--out", default=OUT, help="输出 json 路径")
    args = ap.parse_args()
    RAW_BELLE, OUT = args.belle, args.out
    OLD_SFT = None if args.old_sft.lower() == "none" else args.old_sft

    rng = random.Random(42)
    print("读取 Belle 多轮数据 ...", flush=True)
    belle_pairs, seen_conv, seen_first, stats = [], set(), set(), {}
    with open(RAW_BELLE, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                stats["bad_json"] = stats.get("bad_json", 0) + 1
                continue
            pairs = parse_belle_line(obj)
            if not pairs:
                stats["unparsed"] = stats.get("unparsed", 0) + 1
                continue
            if not valid_pairs(pairs):
                stats["filtered"] = stats.get("filtered", 0) + 1
                continue
            key = hash_of("\x00".join(u + "\x01" + a for u, a in pairs))
            first_key = hash_of(pairs[0][0] + pairs[0][1])
            if key in seen_conv or first_key in seen_first:
                stats["dup"] = stats.get("dup", 0) + 1
                continue
            seen_conv.add(key)
            seen_first.add(first_key)
            belle_pairs.append(pairs)
    print(f"Belle 解析：合格多轮 {len(belle_pairs):,} 条；过滤 {stats}", flush=True)

    rng.shuffle(belle_pairs)
    belle_kept = belle_pairs[:BELLE_TARGET]

    # 给 ~12% 合格多轮加 system 角色（分散抽取，不集中在头部）
    system_idx = set(rng.sample(range(len(belle_kept)), min(SYSTEM_TARGET, len(belle_kept))))

    merged, seen = [], set()
    for idx, pairs in enumerate(belle_kept):
        messages = []
        if idx in system_idx:
            messages.append({"role": "system", "content": pick_system(pairs, rng)})
        for user, assistant in pairs:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
        key = hash_of(json.dumps(messages, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        merged.append({"messages": messages})

    print(f"多轮样本（含 system 子集 {len(system_idx):,}）：{len(merged):,} 条", flush=True)

    # 旧版单轮精选：保留质量最好的 1.2 万条（回答长的优先，信息量高）
    if OLD_SFT and os.path.isfile(OLD_SFT):
        old = json.load(open(OLD_SFT, "r", encoding="utf-8"))
    else:
        if OLD_SFT:
            print(f"警告：找不到 {OLD_SFT}，跳过旧版单轮精选（C 类）", flush=True)
        old = []
    old.sort(key=lambda d: len(d["messages"][1]["content"]), reverse=True)
    old_added = 0
    for item in old:
        if old_added >= OLD_KEEP:
            break
        msgs = item.get("messages", [])
        if len(msgs) != 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
            continue
        key = hash_of(json.dumps(item, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        merged.append({"messages": msgs})
        old_added += 1
    print(f"旧版单轮精选：加入 {old_added:,} 条", flush=True)

    # D 类：身份与记忆样本（程序生成，名字答案严格一致）
    # v2.1 配方：记忆量 800→3200（80 名字池，每名 ~40 次）、新增纠正样本 400、纯问候 500
    mem_added = 0
    for i in range(3200):
        name = MEMORY_NAMES[i % len(MEMORY_NAMES)]
        sample = make_memory_sample(rng, name, rng.choice(MEMORY_HOBBY))
        key = hash_of(json.dumps(sample, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        merged.append(sample)
        mem_added += 1
    ch_added = 0
    for i in range(900):   # 模板组合有限，多尝试凑足每名唯一样本
        name = MEMORY_NAMES[i % len(MEMORY_NAMES)]
        sample = make_challenge_sample(rng, name)
        key = hash_of(json.dumps(sample, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        merged.append(sample)
        ch_added += 1
    gr_added = 0
    for _ in range(1400):   # 模板组合有限（~1500 种），多尝试几轮凑足唯一样本
        sample = make_greeting_sample(rng)
        key = hash_of(json.dumps(sample, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        merged.append(sample)
        gr_added += 1
    id_added = 0
    for _ in range(1650):
        sample = make_identity_sample(rng, with_system_prob=0.5)
        key = hash_of(json.dumps(sample, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        merged.append(sample)
        id_added += 1
    print(f"身份样本：加入 {id_added:,} 条", flush=True)
    print(f"姓名记忆样本：加入 {mem_added:,} 条（{len(MEMORY_NAMES)} 名字池，每名约 {mem_added//len(MEMORY_NAMES)} 次）", flush=True)
    print(f"名字纠正样本：加入 {ch_added:,} 条（治'咬死SHYV'）", flush=True)
    print(f"纯问候样本：加入 {gr_added:,} 条（治'你好→自我介绍'）", flush=True)

    rng.shuffle(merged)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, ensure_ascii=False, indent=1)

    n_system = sum(1 for d in merged if d["messages"][0]["role"] == "system")
    n_multi = sum(1 for d in merged if sum(1 for m in d["messages"] if m["role"] == "user") >= 2)
    chars = sum(len(m["content"]) for d in merged for m in d["messages"])
    answer_chars = sum(len(m["content"]) for d in merged for m in d["messages"] if m["role"] == "assistant")
    lens = sorted(sum(len(m["content"]) for m in d["messages"]) for d in merged)
    turns = sorted(sum(1 for m in d["messages"] if m["role"] == "user") for d in merged)
    print(f"""
输出 {OUT}
文件大小   : {os.path.getsize(OUT)/1048576:.1f} MB
样本数     : {len(merged):,}（多轮 {n_multi:,} · 带 system {n_system:,}）
总字符     : {chars:,}（其中回答 {answer_chars:,}）
估算 tokens : {chars/1.474/1e6:.1f}M（按 1.474 字符/token）
长度分布   : 最短 {lens[0]} / 中位 {lens[len(lens)//2]} / 最长 {lens[-1]} 字符
轮数分布   : 中位 {turns[len(turns)//2]} / 最长 {turns[-1]} 轮
SFT 预估   : 2 epoch = {len(merged)*2:,} 步（batch=1 按条）""")


if __name__ == "__main__":
    sys.exit(main())
