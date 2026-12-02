#!/bin/bash
# V2 全量：训练分割头 → 三种模式推理 → 并行评测
set -e
CODE=$HOME/qizhi_v1
DATA=$CODE/data/Omni-AD-30-release
cd "$CODE"
PY=$CODE/venv/bin/python

echo "=== [1/3] train head (2252 imgs x 5 epochs) ==="
if [ ! -f v2_head/head.pt ]; then
  $PY train_head.py --train-root "$DATA" --weights weights --bank bank --out v2_head --epochs 5
else
  echo "head cached"
fi

echo "=== [2/3] infer 3 modes ==="
for m in v1 head blend; do
  if [ ! -d preds_v2/$m/wafer2 ]; then
    $PY infer_v2.py --bank bank --head v2_head --weights weights --dataset-root "$DATA" \
        --out preds_v2/$m --mode $m 2>&1 | grep -v -E 'img/s'
  else
    echo "$m cached"
  fi
done

echo "=== [3/3] eval 3 modes in parallel ==="
for m in v1 head blend; do
  $PY eval_all.py --dataset-root "$DATA" --pred-root preds_v2/$m --eval-dir offline_eval \
      --out preds_v2/$m/summary > preds_v2/$m/eval.log 2>&1 &
done
wait

echo "=== RESULTS ==="
for m in v1 head blend; do
  echo "##### $m #####"
  grep -E 'pixel_f1|pixel_ap |image_f1|image_ap|pixel_aupro|COMPOSITE' preds_v2/$m/eval.log
  echo "worst 5:"
  grep -E 'PF1=' preds_v2/$m/eval.log | head -5
done
echo "=== V2 DONE ==="
