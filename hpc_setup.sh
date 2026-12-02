#!/bin/bash
# 西电高算登录节点执行：建 venv、装依赖、解包数据。
set -e
CODE=$HOME/qizhi_v1
cd "$CODE"
mkdir -p data logs

echo "=== [1/3] venv + deps (清华源) ==="
python3 -m venv venv
./venv/bin/pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
# Linux 的 torch wheel 自带 CUDA 运行时，驱动 595 可直接用
./venv/bin/pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
./venv/bin/pip install transformers opencv-python-headless scikit-learn scikit-image pandas numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
./venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || true

echo "=== [2/3] extract dataset (约1-2分钟) ==="
if [ ! -d data/Omni-AD-30-release/air_conditioner_filter ]; then
  ./venv/bin/python extract_data.py "$CODE/Omni-AD-30-release_20261130163602.zip" "$CODE/data"
fi
ls data/Omni-AD-30-release | head -5

echo "=== [3/3] weights sanity ==="
ls -la weights/dinov2-base/
echo "setup done"
