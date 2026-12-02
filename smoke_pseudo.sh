#!/bin/bash
cd /mnt/c/Users/joker/Documents/deepseek-harness/default-workspace/qizhi_v1
~/miniconda3/envs/openpcdet/bin/python - <<'EOF'
import numpy as np, sys
sys.path.insert(0, ".")
from pseudo import synthesize, cutpaste, perlin, superpixel
rng = np.random.default_rng(0)
img = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
for dh, dw in [(100, 100), (2000, 1500), (480, 640), (50, 2000)]:
    donor = (rng.random((dh, dw, 3)) * 255).astype(np.uint8)
    for _ in range(30):
        out, m = cutpaste(img, rng, donor)
        assert out.shape == img.shape, out.shape
        assert m.sum() > 0
    print(f"donor {dh}x{dw}: ok")
for kind in range(3):
    for _ in range(20):
        out, m = synthesize(img, rng, donor)
        assert out.shape == img.shape
    print(f"kind {kind}: ok")
print("PSEUDO_OK")
EOF
