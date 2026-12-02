#!/bin/bash
# 冒烟测试：carpet 样例，验证代码链路（数据用 test 图充当 train，仅验流程不验指标）
set -e
CODE=/mnt/c/Users/joker/Documents/deepseek-harness/default-workspace/qizhi_v1
EVAL=/mnt/c/Users/joker/Desktop/all/启智杯/评测脚本/offline_eval
PY=~/miniconda3/envs/openpcdet/bin/python
cd "$CODE"

echo "=== [1/3] build bank (smoke) ==="
"$PY" build_bank.py --train-root "$EVAL/dataset_sample/carpet/test" \
    --weights "$CODE/weights" --out "$CODE/smoke_out/bank" \
    --bank-size 20000 --calib-max 3000 --layers 6,12

echo "=== [2/3] inference (smoke) ==="
"$PY" infer.py --bank "$CODE/smoke_out/bank" --weights "$CODE/weights" \
    --dataset-root "$EVAL/dataset_sample" --out "$CODE/smoke_out/preds"

echo "=== [3/3] official eval (smoke) ==="
"$PY" eval_all.py --dataset-root "$EVAL/dataset_sample" \
    --pred-root "$CODE/smoke_out/preds" --eval-dir "$EVAL" \
    --out "$CODE/smoke_out/summary"

echo "SMOKE_OK"
