# -*- coding: utf-8 -*-
"""DINOv2 冻结特征提取器（V1 基线共用）。

- 输入任意尺寸 RGB/BGR 图，长边缩到 long_edge（默认 518=37*14），短边取 14 的倍数；
- 取多层 patch token，逐层 L2 归一化后拼接（RAD 风格）；
- 输出 (B, N, D*k) 特征与网格形状 (gh, gw)。
"""
import os

import cv2
import numpy as np
import torch

IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_model_dir(path):
    """允许传模型目录本身，或其父目录（下含唯一带 config.json 的子目录）。"""
    path = os.path.normpath(path)
    if os.path.isfile(os.path.join(path, "config.json")):
        return path
    subs = [d for d in sorted(os.listdir(path))
            if os.path.isfile(os.path.join(path, d, "config.json"))]
    if len(subs) == 1:
        return os.path.join(path, subs[0])
    if len(subs) > 1:
        return os.path.join(path, subs[0])
    raise FileNotFoundError(f"no HF model dir (config.json) under {path}")


class DinoExtractor:
    def __init__(self, model_path, layers=(6, 12), long_edge=518, device=None, dtype=None):
        from transformers import Dinov2Model
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.float16 if device == "cuda" else torch.float32
        model_path = resolve_model_dir(model_path)
        try:
            self.model = Dinov2Model.from_pretrained(model_path, dtype=dtype)
        except TypeError:  # 旧版 transformers 只有 torch_dtype
            self.model = Dinov2Model.from_pretrained(model_path, torch_dtype=dtype)
        self.model.to(device).eval()
        self.layers = sorted(set(int(l) for l in layers))
        self.long_edge = int(long_edge)
        self.patch = int(self.model.config.patch_size)
        self.base_dim = int(self.model.config.hidden_size)
        self.dim = self.base_dim * len(self.layers)
        self.device, self.dtype = device, dtype

    def preprocess(self, img_bgr):
        """BGR uint8 HxWxW → (1,3,H,W) tensor + 网格 (gh, gw)。"""
        h, w = img_bgr.shape[:2]
        scale = self.long_edge / max(h, w)
        nh = max(self.patch, int(round(h * scale / self.patch)) * self.patch)
        nw = max(self.patch, int(round(w * scale / self.patch)) * self.patch)
        img = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = (x - IMNET_MEAN) / IMNET_STD
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        return t.to(self.device, self.dtype), (nh // self.patch, nw // self.patch)

    @torch.no_grad()
    def tokens(self, batch):
        """batch: (B,3,H,W) 已预处理 → (B, N, dim) 多层拼接 token。"""
        out = self.model(pixel_values=batch, interpolate_pos_encoding=True,
                         output_hidden_states=True)
        hs = out.hidden_states  # [embedding] + L blocks
        feats = []
        for l in self.layers:
            t = hs[l][:, 1:, :]  # 去 cls
            t = torch.nn.functional.normalize(t.float(), dim=-1)
            feats.append(t)
        v = torch.cat(feats, dim=-1)
        # 拼接后整体归一化，保证点积=余弦相似度 ∈ [-1,1]（距离 ∈ [0,2]）
        v = torch.nn.functional.normalize(v, dim=-1)
        return v.to(self.dtype)


def list_images(root):
    """递归列出图像文件（相对路径）。"""
    import os
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() in exts:
                out.append(os.path.relpath(os.path.join(dp, fn), root).replace("\\", "/"))
    return sorted(out)
