#!/bin/bash
# 后处理消融：raw 距离图（GPU）→ 10 种后处理（CPU）→ 官方评测（GPU AUPRO）
set -e
CODE=$HOME/qizhi_v1
DATA=$CODE/data/Omni-AD-30-release
cd "$CODE"
PY=$CODE/venv/bin/python

echo "=== [1/3] raw maps (GPU) ==="
if [ ! -d raw/cloth3/raw ]; then
  $PY infer.py --mode raw --bank bank --weights weights --dataset-root "$DATA" --out raw
else
  echo "raw cached"
fi

echo "=== [2/3] post variants (CPU) ==="
for v in global_s4 global_s2 global_s0 z_s4 z_s2 z_s0 mm_s2 log_s2 log_s4; do
  if [ ! -d abl/$v/wafer2 ]; then
    $PY infer.py --mode post --post $v --bank bank --raw-root raw --out abl/$v 2>&1 | tail -1
  else
    echo "$v cached"
  fi
done

echo "=== [3/3] eval all variants ==="
for v in global_s4 global_s2 global_s0 z_s4 z_s2 z_s0 mm_s2 log_s2 log_s4; do
  echo "##### $v #####"
  $PY eval_all.py --dataset-root "$DATA" --pred-root abl/$v --eval-dir offline_eval \
      --out abl/$v/summary 2>&1 | grep -E 'COMPOSITE|pixel_|image_|FAILED'
done

echo "=== ABLATION DONE ==="
