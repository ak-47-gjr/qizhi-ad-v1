#!/bin/bash
# V2 本地冒烟：小规模训练 → 三种推理模式 → 官方评测
set -e
CODE=/mnt/c/Users/joker/Documents/deepseek-harness/default-workspace/qizhi_v1
EVAL=/mnt/c/Users/joker/Desktop/all/启智杯/评测脚本/offline_eval
PY=~/miniconda3/envs/openpcdet/bin/python
cd "$CODE"
rm -rf smoke_out/v2_head smoke_out/v2_preds
echo "=== train (limit 16, 2 epochs) ==="
"$PY" train_head.py --train-root "$EVAL/dataset_sample" --weights weights --bank smoke_out/bank \
    --out smoke_out/v2_head --epochs 2 --limit 16 --no-train-filter 2>&1 | grep -v -E 'Loading|it/s'
echo "=== infer 3 modes ==="
for m in v1 head blend; do
  "$PY" infer_v2.py --bank smoke_out/bank --head smoke_out/v2_head --weights weights \
      --dataset-root "$EVAL/dataset_sample" --out smoke_out/v2_preds/$m --mode $m 2>&1 | grep -v -E 'Loading|it/s'
done
echo "=== eval ==="
for m in v1 head blend; do
  echo "-- $m --"
  "$PY" eval_all.py --dataset-root "$EVAL/dataset_sample" --pred-root smoke_out/v2_preds/$m \
      --eval-dir "$EVAL" --out smoke_out/v2_preds/$m/summary 2>&1 | grep -E 'carpet |COMPOSITE'
done
echo "SMOKE_V2_OK"
