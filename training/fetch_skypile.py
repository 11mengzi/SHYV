"""下载 SkyPile-150B 的中文分片（可断点续传），给 0.2B 预训练扩量用。

每个分片约 1.33 GB / 约 3.4 亿 tokens，格式是 JSONL: {"text": "..."}。
下完用 extend_corpus.py 并进 corpora.txt（会自动压平换行、去重）。

    python fetch_skypile.py --shards 0-2              # 下 3 个分片，约 4 GB
    python fetch_skypile.py --shards 0-11 --out skypile   # 约 12 个分片 ≈ 40 亿 tokens
    python fetch_skypile.py --shards 0 --limit-mb 200     # 只下 200 MB，先试水

下完:
    python extend_corpus.py --target corpora.txt --add "skypile/*.jsonl"
"""
import argparse
import os
import time
import urllib.request

BASE = ("https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/data/"
        "2020-40_zh_head_{:04d}.jsonl")
CHUNK = 8 << 20
UA = {"User-Agent": "Mozilla/5.0 (compatible; shyv-corpus/1.0)"}


def parse_shards(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def download(url, dest, limit_bytes=None):
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if limit_bytes is not None and have >= limit_bytes:
        print(f"  已满足 --limit-mb：{dest}")
        return False
    headers = dict(UA)
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    started = time.time()
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "ab") as handle:
        total = response.headers.get("Content-Length")
        total = int(total) + have if total else None
        done, last = have, 0.0
        while True:
            if limit_bytes is not None and done >= limit_bytes:
                break
            block = response.read(CHUNK)
            if not block:
                break
            if limit_bytes is not None and done + len(block) > limit_bytes:
                block = block[:limit_bytes - done]
            handle.write(block)
            done += len(block)
            now = time.time()
            if now - last > 5:
                speed = (done - have) / max(1e-6, now - started) / 1048576
                pct = f"{done/total*100:5.1f}%" if total else "  ?  "
                print(f"  {pct} {done/1048576:7.0f} MiB {speed:5.1f} MiB/s", flush=True)
                last = now
    os.replace(part, dest)
    mib = os.path.getsize(dest) / 1048576
    print(f"  完成 {dest} ({mib:.0f} MiB, {time.time()-started:.0f}s)")
    return True


def main():
    parser = argparse.ArgumentParser(description="下载 SkyPile-150B 中文分片")
    parser.add_argument("--shards", default="0", help="如 0-2 或 0,3,5")
    parser.add_argument("--out", default="skypile", help="输出目录")
    parser.add_argument("--limit-mb", type=int, default=0, help="每个分片最多下多少 MB（试水用）")
    args = parser.parse_args()

    limit = args.limit_mb * 1048576 if args.limit_mb else None
    for idx in parse_shards(args.shards):
        dest = os.path.join(args.out, f"2020-40_zh_head_{idx:04d}.jsonl")
        if os.path.exists(dest) and (limit is None or os.path.getsize(dest) >= limit):
            print(f"跳过已存在：{dest}")
            continue
        url = BASE.format(idx)
        print(f"下载分片 {idx}: {url}")
        try:
            download(url, dest, limit)
        except Exception as exc:  # noqa: BLE001
            print(f"  失败（可重跑续传）：{type(exc).__name__}: {exc}")
    print("\n下一步：")
    print(f'  python extend_corpus.py --target corpora.txt --add "{args.out}/*.jsonl"')


if __name__ == "__main__":
    main()
