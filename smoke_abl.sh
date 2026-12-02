#!/bin/bash
# 本地冒烟：raw 模式 → post 模式多种方案 → 官方评测
set -e
CODE=/mnt/c/Users/joker/Documents/deepseek-harness/default-workspace/qizhi_v1
EVAL=/mnt/c/Users/joker/Desktop/all/启智杯/评测脚本/offline_eval
PY=~/miniconda3/envs/openpcdet/bin/python
cd "$CODE"
rm -rf smoke_out/raw smoke_out/abl
echo "=== raw mode ==="
"$PY" infer.py --mode raw --bank smoke_out/bank --weights weights \
    --dataset-root "$EVAL/dataset_sample" --out smoke_out/raw 2>&1 | grep -v -E 'Loading|it/s'
ls smoke_out/raw/carpet/raw/test | head -3
echo "=== post mode: all variants ==="
for v in global_s4 global_s0 z_s2 z_s0 mm_s2 log_s2; do
  "$PY" infer.py --mode post --post $v --bank smoke_out/bank --raw-root smoke_out/raw --out smoke_out/abl/$v 2>&1 | tail -1
done
echo "=== eval one variant (z_s2) ==="
"$PY" eval_all.py --dataset-root "$EVAL/dataset_sample" --pred-root smoke_out/abl/z_s2 \
    --eval-dir "$EVAL" --out smoke_out/abl/z_s2/summary 2>&1 | grep -E 'PF1|COMPOSITE'
echo "SMOKE_RAW_POST_OK"
