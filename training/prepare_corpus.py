"""Download and build the training corpus on the GPU instance itself.

Running this on the instance is much faster than uploading 481 MiB from a home
connection: hf-mirror serves this file at ~10 MB/s, so the whole thing takes
about a minute.

    python prepare_corpus.py                 # download 500 MB + build corpora.txt
    python prepare_corpus.py --local zh.json # reuse an already downloaded file
    python prepare_corpus.py --max-records 20000   # small trial run

Output is one complete document per line, which is what train.py expects.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

URL = ("https://hf-mirror.com/datasets/0xDing/wikipedia-cn-20230720-filtered/"
       "resolve/main/wikipedia-cn-20230720-filtered.json")
SOURCE = "0xDing/wikipedia-cn-20230720-filtered (Chinese Wikipedia, 2023-07-20 snapshot, CC BY-SA 4.0)"
CHUNK = 8 << 20
CONTROL = {c: None for c in map(chr, list(range(0, 9)) + [11, 12] + list(range(14, 32)) + [127])}


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"已存在，跳过下载：{dest}（{os.path.getsize(dest)/1048576:.0f} MiB）")
        return dest
    print(f"下载中：{url}")
    started = time.time()
    resumed = 0
    part = dest + ".part"
    if os.path.exists(part):
        resumed = os.path.getsize(part)
    request = urllib.request.Request(url)
    # hf-mirror answers 403 to the default Python-urllib User-Agent.
    request.add_header("User-Agent", "Mozilla/5.0 (compatible; shyv-corpus/1.0)")
    if resumed:
        request.add_header("Range", f"bytes={resumed}-")
        print(f"  断点续传，从 {resumed/1048576:.0f} MiB 继续")
    tmp = part if resumed else part
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "ab" if resumed else "wb") as handle:
        total = response.headers.get("Content-Length")
        total = int(total) + resumed if total else None
        done = resumed
        last = 0.0
        while True:
            block = response.read(CHUNK)
            if not block:
                break
            handle.write(block)
            done += len(block)
            now = time.time()
            if now - last > 5:
                speed = done / max(1e-6, now - started) / 1048576
                pct = f"{done/total*100:5.1f}%" if total else "  ?  "
                print(f"  {pct}  {done/1048576:6.0f} MiB  {speed:5.1f} MiB/s", flush=True)
                last = now
    os.replace(tmp, dest)
    print(f"下载完成：{os.path.getsize(dest)/1048576:.0f} MiB，耗时 {time.time()-started:.0f}s")
    return dest


def clean(text):
    text = text.translate(CONTROL)
    text = " ".join(text.split())
    return text.replace("\u200b", "").replace("\ufeff", "").replace("\u3000", " ")


def iter_records(path):
    """Stream the JSON array so a 500 MB file never has to be held in memory."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as handle:
        buf = handle.read(CHUNK)
        pos = buf.find("[")
        pos = 0 if pos < 0 else pos + 1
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
            yield obj
            pos = end
            if len(buf) - pos < CHUNK // 2:
                more = handle.read(CHUNK)
                if more:
                    buf = buf[pos:] + more
                    pos = 0


def build(src, out_path, min_chars, max_records):
    total = kept = dropped_short = dropped_dup = 0
    chars = 0
    seen = set()
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for rec in iter_records(src):
            total += 1
            if max_records and kept >= max_records:
                break
            text = rec.get("completion") if isinstance(rec, dict) else None
            if not isinstance(text, str):
                continue
            text = clean(text)
            if len(text) < min_chars:
                dropped_short += 1
                continue
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            if digest in seen:
                dropped_dup += 1
                continue
            seen.add(digest)
            out.write(text + "\n")
            kept += 1
            chars += len(text)
            if kept % 50000 == 0:
                print(f"  ...{kept:,} 篇 / {chars/1e8:.2f} 亿字", flush=True)

    size = os.path.getsize(out_path)
    approx_tokens = chars / 1.474          # measured with a 16k BPE on this corpus
    chars_text = f"{chars/1e8:.2f} 亿" if chars >= 1e8 else f"{chars/1e4:.1f} 万"
    tokens_text = f"{approx_tokens/1e6:.1f}M" if approx_tokens < 1e7 else f"{approx_tokens/1e6:.0f}M"
    print("\n=== 完成 ===")
    print(f"读取记录   : {total:,}")
    print(f"保留文档   : {kept:,}")
    print(f"过短丢弃   : {dropped_short:,}")
    print(f"重复丢弃   : {dropped_dup:,}")
    print(f"总字数     : {chars:,}  ({chars_text})")
    print(f"输出文件   : {out_path}  ({size/1048576:.1f} MiB)")
    print(f"估算 tokens: {tokens_text} （按实测 1.474 字符/token）")
    print("\n下一步：")
    print(f"  python train.py --corpus {out_path} --output-dir runs/shyv_pretrain --pretrain-only \\")
    print("    --max-length 2048 --batch-size 1 --grad-accum 16 --save-minutes 15")


def main():
    parser = argparse.ArgumentParser(description="在实例上下载并构建 SHYV 中文预训练语料")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--raw", default="zhwiki_raw.json", help="原始 JSON 落盘路径")
    parser.add_argument("--local", default=None, help="跳过下载，直接使用已有的原始 JSON")
    parser.add_argument("--out", default="corpora.txt")
    parser.add_argument("--min-chars", type=int, default=50)
    parser.add_argument("--max-records", type=int, default=0, help="只取前 N 篇，用于快速验证")
    args = parser.parse_args()

    src = args.local or download(args.url, args.raw)
    if not os.path.isfile(src):
        sys.exit(f"找不到原始文件：{src}")
    print(f"数据来源：{SOURCE}\n")
    build(src, args.out, args.min_chars, args.max_records)
    print(f"\n许可提示：本语料源自中文维基百科（CC BY-SA 4.0）。分发衍生模型时需署名并以相同方式共享。")


if __name__ == "__main__":
    main()
