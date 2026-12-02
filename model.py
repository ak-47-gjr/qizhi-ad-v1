# -*- coding: utf-8 -*-
"""特征提取器（两种骨干，供不同版本共用）。

- DinoV3Extractor : DINOv3 ViT-B/16，timm 直连 + 本地 safetensors（绕过 hub gated）。
                    供 baseline.py / v2.py / v3.py / tune.py / full_eval.py 使用。
- DinoExtractor   : DINOv2 ViT-B/14（HF transformers），多层 patch token 拼接 + L2 归一化。
                    供 qizhi_v1/ 下的统一库方案使用。
"""
import os

import cv2
import numpy as np
import torch


# ────────────────────────── DINOv3 (timm) ──────────────────────────
# 注意：timm / torchvision 按需导入。只用 DINOv2/HF 路径（build_bank.py / infer*.py）
# 时无需安装这两个包。

def build_dinov3_vitb16(weights_path, device="cuda"):
    from timm.models.eva import vit_base_patch16_dinov3
    m = vit_base_patch16_dinov3(pretrained=False, num_classes=0)
    from safetensors.torch import load_file
    sd = load_file(weights_path)
    r = m.load_state_dict(sd, strict=False)
    assert len(r.missing_keys) == 0 and len(r.unexpected_keys) == 0
    return m.to(device).eval()


class DinoV3Extractor:
    PATCH = 16

    def __init__(self, weights_path, device="cuda", img_size=512):
        from torchvision import transforms
        self.device = device
        self.img_size = img_size
        self.model = build_dinov3_vitb16(weights_path, device)
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract(self, batch):
        """batch: (B,3,H,W) normalized. Returns (B,N,D) patch tokens without cls/reg."""
        feats = self.model.forward_features(batch.to(self.device, non_blocking=True))
        return feats[:, 5:, :]


# ────────────────────────── DINOv2 (HF) ──────────────────────────

IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_model_dir(path):
    """允许传模型目录本身，或其父目录（下含唯一带 config.json 的子目录）。"""
    path = os.path.normpath(path)
    if os.path.isfile(os.path.join(path, "config.json")):
        return path
    subs = [d for d in sorted(os.listdir(path))
            if os.path.isfile(os.path.join(path, d, "config.json"))]
    if len(subs) >= 1:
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
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() in exts:
                out.append(os.path.relpath(os.path.join(dp, fn), root).replace("\\", "/"))
    return sorted(out)
