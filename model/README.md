# 模型权重放这里

从 Hugging Face 下载以下 3 个文件，放到本目录：

| 文件 | 大小 | 说明 |
|---|---|---|
| `model.safetensors` | 758 MB | 模型权重（fp32） |
| `config.json` | <1 KB | 模型结构配置 |
| `tokenizer.json` | <1 MB | 分词器 |

> 下载地址在仓库 README 的「模型下载」一节（模型体积超过 GitHub 单文件限制，权重托管在 Hugging Face）。
>
> 国内直连可用镜像：把 `huggingface.co` 换成 `hf-mirror.com` 即可。

目录结构应为：

```
SHYV/
├─ app/
├─ model/
│  ├─ model.safetensors   ← 放这里
│  ├─ config.json         ← 放这里
│  └─ tokenizer.json      ← 放这里
├─ facts.jsonl
└─ 启动.bat / 启动.sh
```
