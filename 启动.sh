#!/usr/bin/env bash
# SHYV 一键启动（Linux / macOS）
set -u
cd "$(dirname "$0")"

echo "============================================================"
echo "  SHYV 0.2B 本地对话 · 一键启动"
echo "============================================================"

PY=""
for c in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "[错误] 没找到 Python，请先安装 3.10 以上版本"
  exit 1
fi
echo "[1/4] 找到 Python: $($PY -V 2>&1)"

for f in model/model.safetensors model/tokenizer.json model/config.json; do
  if [ ! -f "$f" ]; then
    echo "[错误] 缺少模型文件：$f"
    echo "       把训练产出的 model.safetensors / config.json / tokenizer.json 放进 model/ 目录"
    exit 1
  fi
done
echo "[2/4] 模型文件齐全"

if [ ! -x ".venv/bin/python" ]; then
  echo "[3/4] 首次运行，创建环境并安装依赖（3~8 分钟）..."
  $PY -m venv .venv || { echo "[错误] 创建 venv 失败"; exit 1; }
  .venv/bin/python -m pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/
  .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
    || .venv/bin/python -m pip install torch -i https://mirrors.aliyun.com/pypi/simple/
  .venv/bin/python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ \
    || { echo "[错误] 依赖安装失败"; exit 1; }
else
  echo "[3/4] 环境已就绪"
fi

echo "[4/4] 开始对话，输入 exit 退出"
echo
exec .venv/bin/python app/chat.py --model-dir model --dtype auto "$@"
