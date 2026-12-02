#!/bin/bash
# log 参数扫描：后处理（CPU）→ 5 个变体并行评测
set -e
CODE=$HOME/qizhi_v1
DATA=$CODE/data/Omni-AD-30-release
cd "$CODE"
PY=$CODE/venv/bin/python
VARIANTS="log_k5_m4 log_k20_m4 log_k40_m4 log_k10_m2 log_k10_m8"

echo "=== [1/2] post variants (CPU) ==="
for v in $VARIANTS; do
  if [ ! -d abl/$v/wafer2 ]; then
    $PY infer.py --mode post --post $v --bank bank --raw-root raw --out abl/$v 2>&1 | tail -1
  else
    echo "$v cached"
  fi
done

echo "=== [2/2] eval 5 variants in parallel ==="
for v in $VARIANTS; do
  $PY eval_all.py --dataset-root "$DATA" --pred-root abl/$v --eval-dir offline_eval \
      --out abl/$v/summary > abl/$v/eval.log 2>&1 &
done
wait

echo "=== RESULTS ==="
for v in $VARIANTS; do
  echo "##### $v #####"
  grep -E 'pixel_f1|pixel_ap |image_f1|image_ap|pixel_aupro|COMPOSITE' abl/$v/eval.log
done
echo "=== SCAN DONE ==="
