#!/bin/bash
# V3 全量：训练 RD 双解码器 → 推理四线索 → 融合 8 变体 → 并行评测
cd ~/qizhi_v1
echo "cuda check: $(venv/bin/python -c 'import torch;print(torch.cuda.is_available())')"
mkdir -p logs
EPOCHS=${EPOCHS:-3}
OUT=v3_rd_e${EPOCHS}

echo "=== [1/4] train rd (epochs=$EPOCHS) === $(date +%H:%M:%S)"
# python -u 无缓冲 + 不用 grep 管道（grep 块缓冲会让日志延迟十几分钟，无法诊断）
venv/bin/python -u train_rd.py --train-root data/Omni-AD-30-release --weights weights --out $OUT \
    --epochs $EPOCHS --bottleneck 256 --margin 0.5 --lam 1.0 --mu 0.1 > logs/train_rd_e${EPOCHS}.log 2>&1
rc=$?; grep -v -E 'Loading|it/s' logs/train_rd_e${EPOCHS}.log | tail -40
if [ $rc -ne 0 ]; then echo "TRAIN FAILED rc=$rc"; exit 1; fi

echo "=== [2/4] infer cues === $(date +%H:%M:%S)"
rm -rf raw_v3
venv/bin/python -u infer_v3.py --bank bank --decoders $OUT --weights weights \
    --dataset-root data/Omni-AD-30-release --out raw_v3 > logs/infer_v3.log 2>&1
rc=$?; tail -5 logs/infer_v3.log
if [ $rc -ne 0 ]; then echo "INFER FAILED rc=$rc"; exit 1; fi

echo "=== [3/4] fuse variants (CPU) ==="
rm -rf preds_v3; mkdir -p preds_v3
VARS="knn_only a_only b_only dis_only fuse_ka fuse_kd fuse_kad fuse_all"
for v in $VARS; do
  venv/bin/python fuse_v3.py --raw-root raw_v3 --out preds_v3 --variant $v > logs/fuse_$v.log 2>&1
  echo "  $v rc=$?"
done
echo "scales: $(cat preds_v3/scales.json | tr -d '\n ')"
echo "=== [4/4] eval $VARS in parallel ==="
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
