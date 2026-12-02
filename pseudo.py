# -*- coding: utf-8 -*-
"""伪异常合成（类无关，只用训练图）。

所有函数输入/输出都是 BGR uint8 HxWx3，返回 (合成图, 掩膜 uint8 HxW)。
几何：cutpaste（借块）、perlin（连续噪声掩膜）、superpixel（SLIC 区域）。
"""
import cv2
import numpy as np


def _rand_bbox(rng, h, w, scale_lo=0.03, scale_hi=0.25):
    """随机矩形，面积占比在 [scale_lo, scale_hi]。"""
    frac = rng.uniform(scale_lo, scale_hi)
    ar = np.exp(rng.uniform(np.log(0.3), np.log(3.0)))
    hh = int(np.sqrt(frac * h * w * ar))
    ww = int(np.sqrt(frac * h * w / ar))
    hh, ww = max(4, min(hh, h - 1)), max(4, min(ww, w - 1))
    y0 = int(rng.integers(0, h - hh + 1))
    x0 = int(rng.integers(0, w - ww + 1))
    return y0, x0, hh, ww


def cutpaste(img, rng, donor=None):
    """把 donor（或自身）的一块贴到随机位置。没 donor 时用自身平移块（更保守）。"""
    h, w = img.shape[:2]
    y0, x0, hh, ww = _rand_bbox(rng, h, w)
    src = donor if donor is not None else img
    if donor is not None and (src.shape[0] != h or src.shape[1] != w):
        src = cv2.resize(src, (w, h))
    sh, sw = src.shape[:2]
    if donor is not None:
        sy = int(rng.integers(0, max(1, sh - hh + 1)))
        sx = int(rng.integers(0, max(1, sw - ww + 1)))
    else:
        sy, sx = max(0, y0 - hh), max(0, x0 - ww)
    sy, sx = min(sy, sh - hh), min(sx, sw - ww)  # 保险：绝不越界
    patch = src[sy:sy + hh, sx:sx + ww].copy()
    out = img.copy()
    out[y0:y0 + hh, x0:x0 + ww] = patch
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y0 + hh, x0:x0 + ww] = 1
    return out, mask


def perlin(img, rng, scale_lo=0.03, scale_hi=0.25):
    """Perlin 噪声阈值化得到不规则连通区域，区域内外做颜色/纹理扰动。"""
    h, w = img.shape[:2]
    # 低分辨率噪声 + 上采样 ≈ Perlin
    gh, gw = max(2, int(rng.integers(2, 6))), max(2, int(rng.integers(2, 6)))
    noise = cv2.resize(rng.random((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    frac = rng.uniform(scale_lo, scale_hi)
    thr = np.quantile(noise, 1.0 - frac)
    mask = (noise >= thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if mask.sum() < 16:
        return cutpaste(img, rng)
    out = img.copy()
    mode = rng.integers(0, 3)
    if mode == 0:  # 颜色偏移
        delta = rng.integers(-60, 60, 3).astype(np.int16)
        region = out[mask == 1].astype(np.int16) + delta
        out[mask == 1] = np.clip(region, 0, 255).astype(np.uint8)
    elif mode == 1:  # 亮度/对比度拉伸
        alpha, beta = rng.uniform(0.4, 0.7), rng.uniform(30, 90)
        out[mask == 1] = np.clip(img[mask == 1].astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    else:  # 纹理：高频噪声
        out[mask == 1] = np.clip(img[mask == 1].astype(np.float32) + rng.normal(0, 35, (mask.sum(), 3)), 0, 255).astype(np.uint8)
    return out, mask


def superpixel(img, rng):
    """SLIC 超像素，随机选 1~3 个超像素作为异常区域（贴合物体自然边界）。"""
    from skimage.segmentation import slic
    h, w = img.shape[:2]
    n_segments = int(rng.integers(50, 200))
    lab = slic(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), n_segments=n_segments,
               compactness=10, start_label=0, channel_axis=-1)
    n_lab = int(lab.max()) + 1
    if n_lab < 4:
        return cutpaste(img, rng)
    ids = rng.choice(n_lab, size=int(rng.integers(1, 4)), replace=False)
    mask = np.isin(lab, ids).astype(np.uint8)
    if mask.mean() > 0.3 or mask.sum() < 16:
        return cutpaste(img, rng)
    out = img.copy()
    mode = rng.integers(0, 3)
    if mode == 0:
        delta = rng.integers(-70, 70, 3).astype(np.int16)
        out[mask == 1] = np.clip(out[mask == 1].astype(np.int16) + delta, 0, 255).astype(np.uint8)
    elif mode == 1:
        out[mask == 1] = cv2.GaussianBlur(img, (0, 0), 5)[mask == 1]  # 局部模糊
    else:
        out[mask == 1] = (img[mask == 1].astype(np.float32) * rng.uniform(0.3, 0.6)).astype(np.uint8)
    return out, mask


def synthesize(img, rng, donor=None):
    """随机选一种几何。"""
    kind = rng.integers(0, 3)
    if kind == 0:
        return cutpaste(img, rng, donor)
    if kind == 1:
        return perlin(img, rng)
    return superpixel(img, rng)


def mask_to_patch_labels(mask, gh, gw, pos_thr=0.25):
    """像素掩膜 → patch 级标签 (gh*gw,) ∈ {0,1}：patch 内异常像素占比 > pos_thr 记为正。
    占比在 (0, pos_thr] 的边界 patch 标为 -1（训练时忽略，避免边界模糊）。"""
    h, w = mask.shape
    m = cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    lab = np.full(m.shape, -1, np.int8)
    lab[m == 0] = 0
    lab[m >= pos_thr] = 1
    return lab.reshape(-1)
