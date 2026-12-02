#!/bin/bash
# V3 本地冒烟：小规模训练 → 推理四线索 → 融合变体 → 评测
set -e
CODE=/mnt/c/Users/joker/Documents/deepseek-harness/default-workspace/qizhi_v1
EVAL=/mnt/c/Users/joker/Desktop/all/启智杯/评测脚本/offline_eval
PY=~/miniconda3/envs/openpcdet/bin/python
cd "$CODE"
rm -rf smoke_out/v3_rd smoke_out/raw_v3 smoke_out/preds_v3
echo "=== train rd (limit 16, 2 epochs) ==="
"$PY" train_rd.py --train-root "$EVAL/dataset_sample" --weights weights --out smoke_out/v3_rd \
    --epochs 2 --limit 16 --no-train-filter 2>&1 | grep -v -E 'Loading|it/s'
echo "=== infer cues ==="
"$PY" infer_v3.py --bank smoke_out/bank --decoders smoke_out/v3_rd --weights weights \
    --dataset-root "$EVAL/dataset_sample" --out smoke_out/raw_v3 2>&1 | grep -v -E 'Loading|it/s'
"$PY" -c "
import numpy as np; z=np.load('smoke_out/raw_v3/carpet/raw/test/000.npz')
for k in z.files: print(f'  {k}: shape={z[k].shape} min={z[k].min():.3f} p99={np.percentile(z[k],99):.3f} max={z[k].max():.3f}')
"
echo "=== fuse + eval 3 variants ==="
for v in knn_only a_only fuse_kad; do
  "$PY" fuse_v3.py --raw-root smoke_out/raw_v3 --out smoke_out/preds_v3 --variant $v 2>&1 | tail -1
  echo "-- $v --"
  "$PY" eval_all.py --dataset-root "$EVAL/dataset_sample" --pred-root smoke_out/preds_v3/$v \
      --eval-dir "$EVAL" --out smoke_out/preds_v3/$v/summary 2>&1 | grep -E 'carpet |COMPOSITE'
done
echo "SMOKE_V3_OK"
