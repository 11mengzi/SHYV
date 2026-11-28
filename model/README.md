# 模型权重放这里

## 只需要下载 1 个文件

`config.json` 和 `tokenizer.json` **已经在本目录里了**，你只需要下载权重：

| 文件 | 大小 | 状态 |
|---|---|---|
| `model.safetensors` | **758 MB**（794,282,080 字节） | ⬇️ 需要下载 |
| `config.json` | 475 B | ✅ 已在仓库 |
| `tokenizer.json` | 1.2 MB | ✅ 已在仓库 |

## 下载地址

- Hugging Face：<https://huggingface.co/11mengzi/SHYV>
- 国内镜像：<https://hf-mirror.com/11mengzi/SHYV>

在文件列表里点 `model.safetensors` → 右侧的下载箭头。

## 命令行下载（推荐，可断点续传）

```bash
pip install huggingface_hub

# 国内网络必须设置镜像，否则会卡在连接
export HF_ENDPOINT=https://hf-mirror.com        # Windows: set HF_ENDPOINT=https://hf-mirror.com

python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download('11mengzi/SHYV', 'model.safetensors', local_dir='.')"
```

断了就重跑同一条命令，会从断点继续。

## ⚠️ 下载后必须校验大小

权重文件是 **794,282,080 字节**，差一个字节都加载不了。

```bash
# Linux / macOS
stat -c %s model.safetensors      # 或 stat -f %z

# Windows PowerShell
(Get-Item model.safetensors).Length
```

**必须输出 `794282080`。** 如果是一串更小的数，说明下载被截断了——浏览器下载大文件经常静默中断，重下即可。

### 下载总是中断怎么办

切成 4 块分别下，本地再合并（每块约 190 MB，成功率高得多）：

```bash
# 下载完成后按顺序合并（Linux/macOS）
cat model.safetensors.part00 model.safetensors.part01 \
    model.safetensors.part02 model.safetensors.part03 > model.safetensors
```

```powershell
# Windows
cmd /c copy /b part00+part01+part02+part03 model.safetensors
```

合并后再校验一次大小。

## 目录结构

下载完成后应该是这样：

```
SHYV/
├─ app/
├─ model/
│  ├─ model.safetensors   ← 758 MB，你下载的
│  ├─ config.json         ← 仓库自带
│  ├─ tokenizer.json      ← 仓库自带
│  └─ README.md           ← 本文件
├─ facts.jsonl
├─ requirements.txt
└─ 启动.bat / 启动.sh
```

然后双击 `启动.bat`（Linux/macOS 用 `bash 启动.sh`）。

## 常见报错对照

| 报错 | 原因 |
|---|---|
| `Error while deserializing header` / `safetensors` 解析失败 | 权重下载不完整，重新下载并校验大小 |
| `找不到 config.json` | 你可能把 model 目录清空了，从仓库重新拉一下 |
| `TypeError: TextInputSequence must be str` | 用到了旧版 `app/chat.py`，拉取最新代码 |
| 事实库不生效（常识题乱答） | 确认 `facts.jsonl` 在仓库根目录，且从仓库根启动 |
