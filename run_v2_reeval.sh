#!/bin/bash
# V2 修复 blur 顺序后：只重跑推理 + 评测（head.pt 不变）。不用 set -e，日志不过滤。
CODE=$HOME/qizhi_v1
DATA=$CODE/data/Omni-AD-30-release
cd "$CODE"
PY=$CODE/venv/bin/python
echo "cuda check: $($PY -c 'import torch; print(torch.cuda.is_available())')"
rm -rf preds_v2
echo "=== [1/2] infer 3 modes ==="
for m in v1 head blend; do
  echo "--- mode $m ---"
  $PY infer_v2.py --bank bank --head v2_head --weights weights --dataset-root "$DATA" \
      --out preds_v2/$m --mode $m 2>&1 | grep -v -E 'img/s' | tail -3
  echo "rc=${PIPESTATUS[0]}"
done
echo "=== [2/2] eval 3 modes in parallel ==="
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
