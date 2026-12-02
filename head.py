# -*- coding: utf-8 -*-
"""V2 分割头：类无关 MLP，输入 = PCA(token) ⊕ kNN 距离的局部统计。

所有组件都可打包进 meta.json / npz，推理时纯前向。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def local_stats(d_grid):
    """d_grid: (B,1,gh,gw) 张量 → (B,5,gh,gw)：d 本身 + 3x3 邻域 max/mean + 5x5 max + 梯度幅值。"""
    k3 = torch.ones(1, 1, 3, 3, device=d_grid.device, dtype=d_grid.dtype) / 9.0
    mean3 = F.conv2d(d_grid, k3, padding=1)
    max3 = F.max_pool2d(d_grid, 3, stride=1, padding=1)
    max5 = F.max_pool2d(d_grid, 5, stride=1, padding=2)
    gx = d_grid[:, :, :, 1:] - d_grid[:, :, :, :-1]
    gy = d_grid[:, :, 1:, :] - d_grid[:, :, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    grad = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return torch.cat([d_grid, mean3, max3, max5, grad], dim=1)


class Head(nn.Module):
    def __init__(self, n_pca=64, n_stat=5, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(n_pca + n_stat),
            nn.Linear(n_pca + n_stat, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feats):  # (B, N, C) → logits (B, N)
        return self.net(feats).squeeze(-1)


class PCA:
    """用库 token 拟合的 PCA（均值 + 主成分），fp32。"""

    def __init__(self, mean, components):
        self.mean = mean          # (D,)
        self.components = components  # (n_pca, D)

    @classmethod
    def fit(cls, bank, n_pca, seed=0):
        rng = np.random.default_rng(seed)
        X = bank[rng.choice(len(bank), min(len(bank), 50000), replace=False)].astype(np.float32)
        mu = X.mean(0)
        Xc = X - mu
        # SVD on covariance (D x D) — D=1536 可接受
        cov = Xc.T @ Xc / len(Xc)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1][:n_pca]
        return cls(mu.astype(np.float32), evecs[:, order].T.astype(np.float32))

    def to_tensors(self, device):
        return (torch.from_numpy(self.mean).to(device),
                torch.from_numpy(self.components).to(device))

    @staticmethod
    def apply(tok, mean, comps):  # tok (B,N,D) fp16/fp32 → (B,N,n_pca) fp32
        return (tok.float() - mean) @ comps.T

    def dump(self):
        return {"pca_mean": self.mean, "pca_components": self.components}


def focal_bce(logits, targets, gamma=2.0, pos_weight=4.0):
    """targets ∈ {0,1,-1}，-1 忽略。正样本按 pos_weight 加权。"""
    valid = targets >= 0
    if valid.sum() == 0:
        return logits.sum() * 0.0
    lg = logits[valid].float()
    tg = targets[valid].float()
    bce = F.binary_cross_entropy_with_logits(lg, tg, reduction="none", pos_weight=torch.tensor(pos_weight, device=lg.device))
    p = torch.sigmoid(lg)
    pt = p * tg + (1 - p) * (1 - tg)
    return (bce * (1 - pt) ** gamma).mean()
