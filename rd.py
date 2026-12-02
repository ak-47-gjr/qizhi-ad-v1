# -*- coding: utf-8 -*-
"""反蒸馏 + 双解码器分歧：两个结构不同的轻量学生解码器重建冻结 teacher token。

设计要点
- 反蒸馏（RD）：学生是窄瓶颈解码器，只能还原正常模式；异常 patch 还原不好 → 残差大
- 双解码器分歧：两个结构不同的学生，正常区域两者一致，异常区域分歧大。
  这个信号完全不依赖伪异常的质量
- 抗恒等映射：瓶颈结构 + hinge loss（伪异常区域残差 ≥ margin）+ 掩膜外一致性锚点
- 类无关：不含任何类别输入
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Bottleneck:
    """把 (B, N, D) token 重排成 (B, D, gh, gw) 供卷积处理。"""


def to_grid(x, gh, gw):
    B, N, D = x.shape
    return x.transpose(1, 2).reshape(B, D, gh, gw)


def from_grid(x):
    return x.flatten(2).transpose(1, 2)  # (B, D, gh, gw) → (B, N, D)


class ConvDecoder(nn.Module):
    """学生 A：倒置瓶颈卷积解码器。D → 256 → 256 → D，带 3x3 空间感受野。"""

    def __init__(self, dim, bottleneck=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, bottleneck, 1),
            nn.GELU(),
            nn.Conv2d(bottleneck, bottleneck, 3, padding=1, groups=1),
            nn.GELU(),
            nn.Conv2d(bottleneck, dim, 1),
        )

    def forward(self, x, gh, gw):
        return from_grid(self.net(to_grid(x, gh, gw)))


class MLPDecoder(nn.Module):
    """学生 B：逐 patch MLP + 可学习位置编码。与 A 结构不同（无空间卷积），产生分歧。"""

    def __init__(self, dim, bottleneck=256, max_grid=64):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, max_grid * max_grid, dim) * 0.02)
        self.net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, x, gh, gw):
        N = x.shape[1]
        return self.net(x + self.pos[:, :N])


def cos_residual(t, t_hat):
    """逐 patch 余弦残差 1 - cos ∈ [0, 2]。t/t_hat (B,N,D) → (B,N)。"""
    return 1.0 - F.cosine_similarity(t.float(), t_hat.float(), dim=-1)


def rd_loss(t_hat, t, labels, margin=0.5, lam=1.0, mu=0.1):
    """labels (B,N) ∈ {0 正常, 1 伪异常, -1 忽略}。
    L = MSE(t_hat, t)[正常] + λ·hinge(margin - r)[伪异常] + μ·r[正常]
    抗恒等映射：伪异常区域残差不得低于 margin；正常区域残差压到 0。
    """
    normal = labels == 0
    pseudo = labels == 1
    loss = t_hat.sum() * 0.0
    if normal.any():
        loss = loss + F.mse_loss(t_hat[normal].float(), t[normal].float())
    r = cos_residual(t, t_hat)
    if pseudo.any():
        loss = loss + lam * F.relu(margin - r[pseudo]).mean()
    if normal.any():
        loss = loss + mu * r[normal].mean()
    return loss, r
