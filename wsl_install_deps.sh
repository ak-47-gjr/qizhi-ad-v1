#!/bin/bash
P=~/miniconda3/envs/openpcdet/bin/python
PKGS="transformers scikit-learn scikit-image pandas"
for IDX in https://mirrors.aliyun.com/pypi/simple/ https://pypi.org/simple https://pypi.tuna.tsinghua.edu.cn/simple; do
  echo "=== trying $IDX ==="
  "$P" -m pip install --timeout 60 -i "$IDX" $PKGS 2>&1 | tail -2
  if "$P" -c 'import transformers, sklearn, skimage, pandas' 2>/dev/null; then
    echo "ALL_DEPS_OK via $IDX"
    "$P" -c 'import transformers, sklearn, skimage, pandas, numpy, cv2; print("versions:", transformers.__version__, sklearn.__version__, skimage.__version__, pandas.__version__, numpy.__version__, cv2.__version__)'
    exit 0
  fi
done
echo "ALL_MIRRORS_FAILED"
exit 1
