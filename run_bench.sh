#!/bin/bash
cd ~/qizhi_v1
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv,noheader 2>/dev/null
venv/bin/python bench_latency.py --bank bank --weights weights \
  --dataset-root data/Omni-AD-30-release --out bench_latency.json 2>&1 | grep -v -E 'Loading|it/s'
echo "=== DONE ==="
