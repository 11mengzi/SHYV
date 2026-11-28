import os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

SPECIAL_TOKENS = [
    "<|unk|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>",
]

# 训练词表只需要"语料长什么样"，不需要整份 12GB 扫完。
# 之前直接 tokenizer.train([12GB]) 会让 tokenizers 把语料读进内存做统计，
# RSS 涨到 30GB 被 OOM 杀掉（exit 137）。16k 的 BPE 用 600MB 就足够覆盖。
TOKENIZER_SAMPLE_BYTES = 600 * 1024 * 1024


def _make_sample(corpus_path, limit_bytes=TOKENIZER_SAMPLE_BYTES):
    """按字节数截取语料开头一段，作为 BPE 训练的采样集。"""
    if os.path.getsize(corpus_path) <= limit_bytes:
        return corpus_path, None
    sample_path = corpus_path + ".toksample"
    got = 0
    with open(corpus_path, "r", encoding="utf-8", errors="replace") as src, \
            open(sample_path, "w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            dst.write(line)
            got += len(line.encode("utf-8"))
            if got >= limit_bytes:
                break
    print(f"tokenizer 只用前 {got / 1048576:.0f} MiB 语料训练（原文 {os.path.getsize(corpus_path) / 1048576:.0f} MiB）",
          flush=True)
    return sample_path, sample_path


def train_custom_tokenizer(corpus_path="corpora.txt", save_path="tokenizer.json", vocab_size=16000):
    if not os.path.isfile(corpus_path):
        raise FileNotFoundError(
            f"没有找到 {corpus_path}。请先准备真实中文预训练语料；程序不再自动生成重复的演示文本。"
        )
    if os.path.getsize(corpus_path) < 1024:
        raise ValueError("预训练语料文件小于 1KB，请检查是否放入了真实文本。")

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    sample_path, temp_path = _make_sample(corpus_path)
    try:
        tokenizer.train([sample_path], trainer)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
    parent = os.path.dirname(os.path.abspath(save_path))
    os.makedirs(parent, exist_ok=True)
    tokenizer.save(save_path)
    print(f"Tokenizer 已保存：{save_path}；实际词表大小：{tokenizer.get_vocab_size()}")
    return tokenizer


if __name__ == "__main__":
    train_custom_tokenizer()
