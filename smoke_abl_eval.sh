#!/bin/bash
# 本地冒烟：对 abl 下所有变体跑官方评测
CODE=/mnt/c/Users/joker/Documents/deepseek-harness/default-workspace/qizhi_v1
EVAL=/mnt/c/Users/joker/Desktop/all/启智杯/评测脚本/offline_eval
PY=~/miniconda3/envs/openpcdet/bin/python
cd "$CODE"
for v in global_s4 global_s0 z_s4 z_s2 z_s0 mm_s4 mm_s2 log_s2 log_s4; do
  [ -d smoke_out/abl/$v/carpet ] || "$PY" infer.py --mode post --post $v --bank smoke_out/bank --raw-root smoke_out/raw --out smoke_out/abl/$v >/dev/null 2>&1
  echo "== $v =="
  "$PY" eval_all.py --dataset-root "$EVAL/dataset_sample" --pred-root smoke_out/abl/$v \
      --eval-dir "$EVAL" --out smoke_out/abl/$v/summary 2>&1 | grep -E 'carpet |COMPOSITE'
done
