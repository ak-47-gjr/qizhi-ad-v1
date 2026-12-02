#!/bin/bash
# 只验证 fuse 修复后的输出格式（本地 smoke 数据）
CODE=/mnt/c/Users/joker/Documents/deepseek-harness/default-workspace/qizhi_v1
EVAL=/mnt/c/Users/joker/Desktop/all/启智杯/评测脚本/offline_eval
PY=~/miniconda3/envs/openpcdet/bin/python
cd "$CODE"
rm -rf smoke_out/preds_v3
for v in knn_only fuse_kad; do
  "$PY" fuse_v3.py --raw-root smoke_out/raw_v3 --out smoke_out/preds_v3 --variant $v 2>&1 | tail -1
  echo "  files: $(ls smoke_out/preds_v3/$v/carpet/pred_maps/test/ | head -2 | tr '\n' ' ')"
  "$PY" -c "import json; d=json.load(open('smoke_out/preds_v3/$v/carpet/pred.json')); k=list(d)[0]; print('  ', k, '->', d[k])"
  "$PY" eval_all.py --dataset-root "$EVAL/dataset_sample" --pred-root smoke_out/preds_v3/$v \
      --eval-dir "$EVAL" --out smoke_out/preds_v3/$v/summary 2>&1 | grep -E 'ok|FAILED|COMPOSITE|saved'
done
echo "FUSE_FMT_OK"
