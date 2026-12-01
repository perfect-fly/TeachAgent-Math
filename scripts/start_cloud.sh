#!/bin/bash
# 云端一键启动（AutoDL / Linux GPU）
# 用法：bash scripts/start_cloud.sh
set -e

cd "$(dirname "$0")/.."
echo "== working dir: $(pwd) =="

MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple

echo "[1/4] 安装依赖 ..."
pip install -q -U -r requirements.txt -i $MIRROR
pip install -q -U modelscope -i $MIRROR

echo "[2/4] 下载 BGE-M3（若无）..."
if [ ! -f models/bge-m3/config.json ]; then
  modelscope download --model BAAI/bge-m3 --local-dir models/bge-m3 \
    --exclude "*.onnx*" "*.jpg" "*.png" "*.jpeg" "*.gif" "*.DS_Store"
fi

echo "[3/4] 建索引（若无）..."
if [ ! -d data/processed/chroma ]; then
  EMBEDDING_DEVICE=cuda python scripts/build_index.py
fi

echo "[4/4] 启动 API ..."
export EMBEDDING_DEVICE=cuda
export HOST=0.0.0.0
export PORT=${PORT:-6006}
python run.py
