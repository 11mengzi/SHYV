# 模型权重放这里

从 Hugging Face 下载以下 3 个文件，放到本目录：

| 文件 | 大小 | 说明 |
|---|---|---|
| `model.safetensors` | 758 MB | 模型权重（fp32） |
| `config.json` | <1 KB | 模型结构配置 |
| `tokenizer.json` | <1 MB | 分词器 |

**下载地址**：

- https://huggingface.co/11mengzi/SHYV （逐个文件点下载箭头即可）
- 国内直连缓慢时用镜像：https://hf-mirror.com/11mengzi/SHYV

或者用命令行一次性下载：

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('11mengzi/SHYV', local_dir='.', allow_patterns=['*.json','*.safetensors'])"
```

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
