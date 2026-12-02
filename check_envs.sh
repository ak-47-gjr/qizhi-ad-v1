#!/bin/bash
for e in etc openpcdet xml2kitti base; do
  if [ "$e" = "base" ]; then p=~/miniconda3/bin/python; else p=~/miniconda3/envs/$e/bin/python; fi
  if [ -x "$p" ]; then
    echo "=== $e ==="
    "$p" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())' 2>&1 | tail -1
    "$p" -c 'import transformers; print("transformers", transformers.__version__)' 2>&1 | tail -1
  fi
done
