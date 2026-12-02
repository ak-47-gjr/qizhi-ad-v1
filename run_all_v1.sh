#!/bin/bash
# V1 基线一键跑批：建库 → 推理 → 逐类评测 → 聚合。在 GPU 计算节点上执行。
set -e
CODE=$HOME/qizhi_v1
DATA=$CODE/data/Omni-AD-30-release
W=$CODE/weights
PY=$CODE/venv/bin/python
cd "$CODE"
mkdir -p logs

echo "=== [1/4] build bank ==="
$PY build_bank.py --train-root "$DATA" --weights "$W" --out "$CODE/bank" \
    --bank-size 300000 --layers 6,12 --long-edge 518

echo "=== [2/4] inference (eval mode, all classes) ==="
$PY infer.py --bank "$CODE/bank" --weights "$W" --dataset-root "$DATA" --out "$CODE/preds"

echo "=== [3/4] per-class official eval ==="
$PY eval_all.py --dataset-root "$DATA" --pred-root "$CODE/preds" \
    --eval-dir "$CODE/offline_eval" --out "$CODE/summary"

echo "=== [4/4] done ==="
cat "$CODE/summary_summary.csv"
