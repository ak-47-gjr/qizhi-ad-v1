#!/bin/bash
# 只重跑 V3 的融合+评测（raw_v3 已存在）。用法: STEP=3 bash run_v3_fuse_eval.sh
cd /public/home/xdu26041212877/qizhi_v1 || exit 1
echo "cuda check: $(venv/bin/python -c 'import torch;print(torch.cuda.is_available())')"
ls raw_v3 | wc -l
echo "=== [3/4] fuse variants (CPU) === $(date +%H:%M:%S)"
rm -rf preds_v3; mkdir -p preds_v3
VARS="knn_only a_only b_only dis_only fuse_ka fuse_kd fuse_kad fuse_all"
for v in $VARS; do
  venv/bin/python fuse_v3.py --raw-root raw_v3 --out preds_v3 --variant $v > logs/fuse_$v.log 2>&1
  echo "  $v rc=$?"
done
echo "scales: $(cat preds_v3/scales.json | tr -d '\n ')"
echo "=== [4/4] eval $VARS in parallel === $(date +%H:%M:%S)"
for v in $VARS; do
  ( venv/bin/python eval_all.py --dataset-root data/Omni-AD-30-release --pred-root preds_v3/$v \
      --eval-dir offline_eval --out preds_v3/$v/summary > preds_v3/$v/eval.log 2>&1; echo "$v done rc=$?" ) &
done
wait
echo "=== RESULTS ==="
for v in $VARS; do
  echo "##### $v #####"
  grep -E '^(MEAN|COMPOSITE),' preds_v3/$v/summary_summary.csv 2>/dev/null \
    || { echo "  (no summary; eval.log tail:)"; tail -3 preds_v3/$v/eval.log; }
done
echo "=== V3 DONE ==="
