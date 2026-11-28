# training/ · 训练与数据管线

SHYV 的全部训练代码，单张 RTX 4090（24GB）即可复现。

## 文件说明

| 文件 | 用途 |
|---|---|
| `model.py` / `config.py` | 模型定义（Llama 风格：GQA、SwiGLU、RoPE、RMSNorm、tied embeddings、静态 KV cache） |
| `train.py` | 统一训练入口：预训练与 SFT 两个阶段，支持断点续训（`training_state.pt`） |
| `dataset.py` | `PretrainDataset` / `SFTChatDataset`（多轮 + system 角色 + assistant-only loss） |
| `train_tokenizer.py` | 从语料训练 16k 中文优化词表 |
| `fetch_skypile.py` | 下载 SkyPile 中文语料 |
| `prepare_corpus.py` / `extend_corpus.py` | 预训练语料清洗、扩充 |
| `build_sft_data.py` | 从 BelleGroup/multiturn_chat_0.8M 构建 9.4 万条多轮 SFT 数据 |
| `sft_data_check.py` | SFT 数据格式校验 |
| `reliability.py` | 训练可靠性工具 |

## 复现流程

```bash
# 1. 预训练语料（2.98B tokens）
python fetch_skypile.py           # 下载 SkyPile
python prepare_corpus.py          # 清洗合并为 corpora.txt

# 2. 分词器（如需重训）
python train_tokenizer.py

# 3. 预训练（约 20 小时 @4090；单独跑预训练阶段）
python train.py --corpus corpora.txt --pretrain-only

# 4. SFT 数据构建
#    先下载 BelleGroup/multiturn_chat_0.8M（约 990MB，国内可用 hf-mirror.com）
python build_sft_data.py --belle path/to/multiturn_chat_0.8M.json --out sft_data_multiturn.json
python sft_data_check.py sft_data_multiturn.json

# 5. SFT（从预训练 checkpoint 继续，约 2~3 小时）
python train.py --resume-from <output-dir>/latest --sft-data sft_data_multiturn.json
```

> 说明：`train.py` 默认一次运行接力完成"预训练 → SFT"；加 `--pretrain-only` 则只跑预训练。

> 注意：`train.py` 有 `run_signature` 参数校验机制——SFT 命令中除数据文件外的参数需与预训练 checkpoint 记录一致，否则拒绝加载。
