"""把新语料安全地并入现有的 corpora.txt（同一套清洗 + 去重规则）。

约束和 prepare_corpus.py 一致：**每个非空行 = 一篇独立文档/完整段落**。
本脚本不会把多行文章自动拼成一整篇 —— 输入里一行就是一篇文章。

用法:
    python extend_corpus.py --target corpora.txt --add extra/THUCNews.txt
    python extend_corpus.py --target corpora.txt --add new/*.jsonl
    python extend_corpus.py --target corpora.txt --add a.txt b.txt --dry-run
    python extend_corpus.py --target corpora.txt --add big/*.jsonl --sqlite   # 内存不够时

去重默认放在内存里（16 字节 blake2b 摘要，500 万篇约 1GB 内存），
比逐条写 sqlite 快一个数量级；`--sqlite` 是给超大规模（千万篇以上）的退路。

支持的输入格式（按扩展名判断）:
    .txt/.md      每行一篇
    .jsonl        每行一个 JSON，取 text / content / completion / body 字段
    .json         顶层数组，每项取同样字段（中文维基那种 {"completion": ...} 也能吃）

为什么要这么小心：train.py 用**语料内容哈希**和 **Tokenizer 指纹**双重校验续训，
语料一旦变了，旧 checkpoint 就续不上。所以扩语料必须在**第一次正式训练之前**做完。
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sqlite3
import sys

CHUNK = 8 << 20
TEXT_KEYS = ("text", "content", "completion", "body", "document", "article")
CONTROL = {c: None for c in map(chr, list(range(0, 9)) + [11, 12] + list(range(14, 32)) + [127])}


def clean(text):
    text = text.translate(CONTROL)
    text = " ".join(text.split())
    return text.replace("\u200b", "").replace("\ufeff", "").replace("\u3000", " ")


def record_text(obj):
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        for key in TEXT_KEYS:
            value = obj.get(key)
            if isinstance(value, str):
                return value
    return None


def iter_records(path):
    """逐条产出候选文本，不把整个文件读进内存。"""
    lower = path.lower()
    if lower.endswith(".json"):
        decoder = json.JSONDecoder()
        with open(path, encoding="utf-8") as handle:
            buf = handle.read(CHUNK)
            start = buf.find("[")
            pos = 0 if start < 0 else start + 1
            while True:
                while pos < len(buf) and buf[pos] in " \r\n\t,":
                    pos += 1
                if pos < len(buf) and buf[pos] == "]":
                    return
                try:
                    obj, end = decoder.raw_decode(buf, pos)
                except ValueError:
                    more = handle.read(CHUNK)
                    if not more:
                        return
                    buf = buf[pos:] + more
                    pos = 0
                    continue
                text = record_text(obj)
                if text is not None:
                    yield text
                pos = end
                if len(buf) - pos < CHUNK // 2:
                    more = handle.read(CHUNK)
                    if more:
                        buf = buf[pos:] + more
                        pos = 0
        return

    with open(path, encoding="utf-8", errors="replace") as handle:
        if lower.endswith(".jsonl"):
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = record_text(obj)
                if text is not None:
                    yield text
        else:
            for line in handle:
                yield line


def digest(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def load_seen_memory(target):
    seen = set()
    if target and os.path.isfile(target):
        with open(target, encoding="utf-8") as handle:
            for line in handle:
                text = clean(line)
                if text:
                    seen.add(digest(text))
    return seen


def load_seen_sqlite(db_path, target):
    if os.path.exists(db_path):
        os.remove(db_path)
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY)")
    if target and os.path.isfile(target):
        with open(target, encoding="utf-8") as handle:
            batch = []
            for line in handle:
                text = clean(line)
                if text:
                    batch.append((digest(text),))
                    if len(batch) >= 20000:
                        db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", batch)
                        batch.clear()
            if batch:
                db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", batch)
    return db


def main():
    parser = argparse.ArgumentParser(description="把新语料并入 corpora.txt（清洗 + 去重 + 一行一篇）")
    parser.add_argument("--target", default="corpora.txt", help="要并入的目标语料文件")
    parser.add_argument("--add", nargs="+", required=True, help="新增语料文件；支持通配符")
    parser.add_argument("--min-chars", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    parser.add_argument("--sqlite", action="store_true", help="用 sqlite 去重（内存吃紧时）")
    args = parser.parse_args()

    files = []
    for pattern in args.add:
        matched = glob.glob(pattern)
        files.extend(matched or [pattern])
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        sys.exit("没有匹配到任何输入文件：" + ", ".join(args.add))

    db = None
    if args.sqlite:
        db_path = os.path.abspath(args.target) + ".dedupe.tmp.sqlite3"
        db = load_seen_sqlite(db_path, args.target)
        existing = db.execute("SELECT COUNT(*) FROM seen").fetchone()[0]

        def remember(key):
            return db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount > 0
    else:
        seen = load_seen_memory(args.target)
        existing = len(seen)

        def remember(key):
            if key in seen:
                return False
            seen.add(key)
            return True

    print(f"目标语料已有 {existing:,} 篇；待并入 {len(files)} 个文件"
          f"（去重方式：{'sqlite' if args.sqlite else '内存'}）", flush=True)

    added = dup = short = 0
    chars = 0
    out = None
    tmp = args.target + ".tmp"
    done_chars = 0
    try:
        if not args.dry_run:
            out = open(tmp, "w", encoding="utf-8", newline="\n")
            # 必须先把原有语料整段复制进来：这个文件是要整体替换 target 的，
            # 只写新文档会把已有语料换掉（早先版本就踩过这个坑）。
            if os.path.isfile(args.target):
                with open(args.target, encoding="utf-8") as src:
                    shutil.copyfileobj(src, out, 1 << 20)
                print(f"  已复制原有语料进入新文件：{args.target}", flush=True)
        for path in files:
            file_added = 0
            for raw in iter_records(path):
                text = clean(raw)
                if len(text) < args.min_chars:
                    short += 1
                    continue
                if not remember(digest(text)):
                    dup += 1
                    continue
                if out is not None:
                    out.write(text + "\n")
                added += 1
                file_added += 1
                chars += len(text)
                if added % 200000 == 0:
                    print(f"  ...已并入 {added:,} 篇 / {chars/1e8:.2f} 亿字"
                          f"（{os.path.basename(path)}）", flush=True)
            print(f"  {path}: +{file_added:,} 篇", flush=True)
        if out is not None:
            out.close()
        if not args.dry_run:
            if os.path.exists(args.target):
                os.replace(args.target, args.target + ".bak")
            os.replace(tmp, args.target)
    finally:
        if db is not None:
            db.close()
            db_path = os.path.abspath(args.target) + ".dedupe.tmp.sqlite3"
            if os.path.exists(db_path):
                os.remove(db_path)
        if args.dry_run and os.path.exists(tmp):
            os.remove(tmp)

    approx = chars / 1.474
    print("\n=== 完成 ===", flush=True)
    print(f"新增文档   : {added:,}")
    print(f"重复丢弃   : {dup:,}")
    print(f"过短丢弃   : {short:,}")
    print(f"新增字数   : {chars:,}")
    print(f"估算 tokens: {approx/1e6:.1f}M（按实测 1.474 字符/token）")
    if args.dry_run:
        print("\n[dry-run] 未写入；去掉 --dry-run 才会真正合并。")
    else:
        print(f"\n已写入 {args.target}（{os.path.getsize(args.target)/1073741824:.2f} GB，"
              f"旧文件备份为 {args.target}.bak）")
        print("注意：语料变了，Tokenizer 和 checkpoint 都必须重建 —— 这条命令只能在**首次正式训练前**用。")


if __name__ == "__main__":
    sys.exit(main())
