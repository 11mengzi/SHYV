<div align="center">

# SHYV

**从零训练的 198M 参数中文对话模型 · 纯 CPU 可跑 · 数据不出你的电脑**

[模型下载](#模型下载) · [快速开始](#快速开始) · [训练复现](#训练复现) · [已知局限](#已知局限)

</div>

---

![SHYV 本地对话演示](docs/demo.png)

## 这是什么

SHYV 是一个**从零预训练 + SFT** 的中文小模型（没有使用任何现成大模型的权重），定位于本地陪伴型对话 AI。配套一个 172 条的事实库和用户画像系统，构成"三层回答机制"——常识题不会编、你的名字它记得住、剩下的交给模型自由发挥。

| | |
|---|---|
| 参数量 | **198M**（GQA 16:4 · SwiGLU · RoPE · RMSNorm · tied embeddings） |
| 预训练 | **2.98B tokens**（中文维基 + SkyPile） |
| SFT | **94,453 条**多轮对话（含 system 角色 + 身份/记忆样本） |
| 词表 | 16k（中文优化） |
| 上下文 | 2048 |
| 权重大小 | 758 MB（fp32） |
| 硬件要求 | **不需要显卡**，8GB 内存即可运行 |

## 实际效果

```
你：你好
SHYV：你好，有什么我能帮助你的吗？

你：你是谁
SHYV：我叫SHYV，一个中文AI助手。

你：我叫琴子
SHYV：好的，琴子。

你：我叫什么
SHYV：你叫琴子。

你：美国首都是哪
SHYV：美国的首都是华盛顿。

你：水的沸点是多少
SHYV：标准大气压下，水的沸点是 100 摄氏度。
```

## 三层回答机制

| 顺序 | 机制 | 说明 |
|---|---|---|
| 1️⃣ | **用户画像** | 记住你自报的名字、偏好，问到就答（存 `profile.json`，跨会话保留） |
| 2️⃣ | **事实库** | 172 条常识，命中就**直接返回，模型不参与** → 0.1 秒、不会编 |
| 3️⃣ | **模型生成** | 前两层没命中，才交给 198M 模型 |

前两层是确定性的，所以问常识不会被"编"。**加事实不需要重训模型**，编辑 `facts.jsonl` 即可：

```json
{"keys": ["法国首都", "法国首都是哪"], "fact": "法国的首都是巴黎。"}
```

## 快速开始

### 1. 下载模型权重

权重托管在 Hugging Face：**[huggingface.co/11mengzi/SHYV](https://huggingface.co/11mengzi/SHYV)**（国内直连慢可用镜像 [hf-mirror.com/11mengzi/SHYV](https://hf-mirror.com/11mengzi/SHYV)）

下载 `model.safetensors`、`config.json`、`tokenizer.json` 三个文件放进 `model/` 目录，详见 [`model/README.md`](model/README.md)。

### 2. 启动

```bash
# Windows：双击 启动.bat
# Linux / macOS：
bash 启动.sh
```

首次运行自动创建虚拟环境并安装依赖（约 3~8 分钟），之后每次几秒。

### 3. 常用参数

```bash
启动.bat --temperature 0.85      # 回答更有变化（默认 0.7）
启动.bat --system "你是一只猫"    # 换人设
启动.bat --show-source           # 标注回答来源（事实库/画像/模型）
启动.bat --no-facts              # 关闭事实库
启动.bat --no-memory             # 不记住用户信息
```

命令行直接跑：

```bash
cd app
python chat_simple.py --model-dir ../model
```

## 硬件要求

| 项 | 最低 | 舒适 |
|---|---|---|
| 系统 | Windows 10/11、Linux、macOS | 同左 |
| Python | 3.10+ | 同左 |
| 内存 | 8 GB | 16 GB |
| 显卡 | 不需要 | 有 3GB 显存可提速到 20~40 字/秒 |
| 磁盘 | 约 3 GB | — |

**速度**：纯 CPU 5~15 字/秒。

## 训练复现

全部训练代码在 [`training/`](training/)，在单张 RTX 4090 上完成（预训练约 20 小时）。

| 步骤 | 脚本 | 说明 |
|---|---|---|
| 语料获取 | `fetch_skypile.py` / `prepare_corpus.py` | SkyPile 下载与清洗（中文维基 + SkyPile） |
| 分词器 | `train_tokenizer.py` | 16k 词表，中文优化 |
| 预训练 | `train.py` | 2.98B tokens，单卡 bf16/fp32 可跑 |
| SFT 数据 | `build_sft_data.py` | 从 BelleGroup/multiturn_chat_0.8M 构建多轮 SFT 数据（含 system 角色、身份与记忆样本） |
| 数据校验 | `sft_data_check.py` | 格式与长度检查 |

### SFT 数据配方

```
A. Belle 多轮对话    ~80,000 条（多轮 + 上下文延续）
B. system 角色子集   ~12,000 条（教模型消费 system，而不是复读它）
C. 旧版单轮精选      ~12,000 条
D. 身份与记忆样本    ~5,750 条（"我叫SHYV" 稳定自我认知 + 记住用户姓名）
```

小模型的一个重要经验：**system prompt 必须出现在训练数据里**，否则推理时注入的 system 会被模型原文复读而不是执行；**身份认知要用问答对训练**，而不是靠 system 硬灌。

## 已知局限

诚实地写在这里（198M + 2.98B tokens 的物理边界）：

- **知识面**：事实库外的世界知识会编造（问"泰国第三大城市"它会瞎说）——这是小参数量的固有边界，工程上用事实库兜底
- **多轮记忆**：可靠记住的是你自报的名字/偏好；三句话以上的闲聊历史会逐渐遗忘
- **推理能力**：基本没有，别问它算数或逻辑题
- **AI 腔**：偶尔说"我是一个中文 AI 助手"（训练数据残留）

## 路线图

- [x] V0.19 · 198M 预训练 + 多轮 SFT + 事实库 + 用户画像
- [ ] 0.5B 版本：30B tokens 预训练 + 大规模多轮 SFT
- [ ] 长上下文（RoPE theta 上调 + 长序列续训）
- [ ] 桌面伴侣形态

## 数据来源与许可

- **预训练语料**
  - 中文维基百科（2023-07-20 快照，经 `0xDing/wikipedia-cn-20230720-filtered` 清洗）：
    正文为 **CC BY-SA 4.0**，再分发衍生内容需署名并以相同方式共享
  - SkyPile-150B（`Skywork/SkyPile-150B`）：遵循该数据集自身条款，商用前请确认
- **SFT 数据**
  - BelleGroup/multiturn_chat_0.8M 等多轮对话数据：遵循各自许可，商用前请确认
  - 身份与记忆样本为本项目自建
- **代码与权重**：MIT（见 LICENSE）

> 模型权重由上述语料训练而来，不含原始文本的逐字副本。但维基百科 CC BY-SA 要求署名与
> 同方式共享，因此基于本模型再发布衍生模型时，建议保留本段署名。

## 许可证

代码与模型权重均以 [MIT License](LICENSE) 开源。
