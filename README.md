# 启智杯 视觉算法创新赛道 — V1 基线

**训练无关的统一库 kNN 工业异常检测**（Unsupervised Industrial Anomaly Detection, Omni-AD-30）。

当前最优：**综合分 0.640**（30 类等权），Pixel-F1 0.429 / Pixel-AP 0.382 / Image-F1 0.906 / Image-AP 0.925 / AUPRO 0.831。

## 方法

### 一句话
把所有类的正常图切成 patch，用冻结的 DINOv2 提特征塞进**一个统一库**；测试时每个 patch 去库里找最近邻，距离大就是异常。**零训练参数**，整个"训练"只是特征提取 + 随机采样。

### 流水线

```
┌─ 构建库 (build_bank.py, ~3 min on RTX 4090) ─────────────────────────┐
│  2252 张正常图 (30 类, 仅 train/good)                                │
│    → resize 长边 518 (=37×14), ImageNet 归一化                        │
│    → DINOv2 ViT-B/14 (冻结), 取第 6 层 + 第 12 层 patch token          │
│      每层 L2 归一化 → 拼接 1536 维 → 再整体 L2 归一化                  │
│    → 每图 1369 token, 随机均匀采样 7%  → 库 213,871 × 1536 (fp16)      │
│  预留 5% 训练图作标定集 → 对库 kNN → 距离 p99.9 = scale (0.2637)       │
└──────────────────────────────────────────────────────────────────────┘

┌─ 推理 (infer.py, ~20 ms/img 计入口径) ───────────────────────────────┐
│  测试图 → 同样预处理 → 1369 token                                     │
│    → 与库做 fp16 矩阵乘 (1369 × 213,871) → 每行 max → 余弦距离 d       │
│    → d_grid 37×37 (原始异常图)                                        │
│    → 图级分数 = d_grid 最大 1% 的均值                                  │
└──────────────────────────────────────────────────────────────────────┘

┌─ 后处理 (log 变换, 消融最优) ────────────────────────────────────────┐
│  d_grid → 双线性上采样到长边 512 (对齐评测 GT)                         │
│        → GaussianBlur σ=4 (抑制 kNN 噪声)                              │
│        → log(1 + d/scale × 10) / log(41) → clip [0,1] → fp16 npy      │
└──────────────────────────────────────────────────────────────────────┘
```

### 关键设计决策与证据

| 决策 | 依据 |
|---|---|
| **log 变换代替线性 d/scale** | 原版 scale 是 p99.9，整类 10%+ 像素被 clip 到 ≥0.94 饱和；log 去饱和，五项指标全涨，**29/29 类提升**，+13.9 分 |
| log 参数 k=10, m=4 | k 从 5 扫到 40、m 从 2 到 8，综合分波动 ±0.0003——任何不饱和的单调变换效果相同 |
| **保留 σ=4 平滑** | 消融 σ=4 > σ=2 > σ=0（global/z/log 三族一致），平滑抑制 kNN 噪声而非抹掉缺陷 |
| per-image 标准化 **不用** | z-score 只提像素指标（PF1 +0.07）但损害图间可比性（IF1 −0.05）；min-max 更差（0.476） |
| 两次 L2 归一化 | 不做第二次归一化时点积≠余弦，出现负距离 |
| 只允许 `/train/` 路径进库 | `list_images` 递归扫描，不过滤会把 test/GT 漏进库 |

### 赛规合规

- **类无关**：一个库、一个尺度，推理时不知道类别（赛规禁止推理时用类别信息）
- **白名单权重**：仅 DINOv2 ViT-B/14（ImageNet 预训练），无外部 IAD 数据
- **输出格式**：`pred.json` 键 `test/<file>.png` → `{"anomaly_score", "anomaly_map"}`；npy 长边 512，[0,1]
- **时延**：RTX 4090 实测 计入口径 **中位 19.8 ms / p95 27.0 ms / 最大 37.3 ms**（上限 100 ms）

## 结果

### 改进前后（30 类等权）

| 指标 | 权重 | 原始 V1 | **V1 + log** |
|---|---|---|---|
| Pixel-F1 | 13 | 0.282 | **0.429** |
| Pixel-AP | 13 | 0.178 | **0.382** |
| Image-F1 | 9 | 0.845 | **0.906** |
| Image-AP | 9 | 0.784 | **0.925** |
| AUPRO | 6 | 0.734 | **0.831** |
| **综合** | | 0.501 | **0.640** |

逐类对比见 [`results/compare.md`](results/compare.md)，原始数据见 `results/*.csv`。

### 后处理消融全表

| 方案 | PF1 | PAP | IF1 | IAP | AUPRO | 综合 |
|---|---|---|---|---|---|---|
| global_s4（原始） | 0.282 | 0.178 | 0.845 | 0.784 | 0.734 | 0.501 |
| global_s2 | 0.277 | 0.172 | 0.845 | 0.784 | 0.727 | 0.497 |
| global_s0 | — | — | — | — | — | 0.495 |
| z_s4 (per-image z-score) | 0.349 | 0.260 | 0.796 | 0.796 | 0.778 | 0.538 |
| z_s2 / z_s0 | — | — | — | — | — | 0.536 / 0.534 |
| mm_s2 (per-image min-max) | 0.305 | 0.214 | 0.764 | 0.619 | 0.764 | 0.476 |
| log_s2 | 0.429 | 0.373 | 0.906 | 0.925 | 0.831 | 0.638 |
| **log_s4（采用）** | 0.429 | 0.382 | 0.906 | 0.925 | 0.831 | **0.640** |

### V2 尝试：伪异常训练分割头（负结果）

类无关 MLP（PCA-64 ⊕ 5 个 kNN 距离局部统计 → 128 → 1，25.7k 参数），用 cut-paste / Perlin / SLIC 三种伪异常在线合成训练。**综合 0.596 < V1 的 0.637**，五项指标全面略低。诊断：伪异常是"纹理突变"，真实细微缺陷（划痕、浅污渍）在 DINOv2 语义空间位移很小，头学不到。blend 模式 Pixel-AP 0.398 略高于 V1（0.380），说明有互补信息但不足以替代。代码保留在 `head.py / pseudo.py / train_head.py / infer_v2.py`。

## 时延实测（RTX 4090, `bench_latency.py`）

赛制只计"预处理 + 前向 + 后处理"，读图/写盘不计。

| 阶段 | 小图 324×432 | 中位 1131×1103 | 大图 2900×1230 | 最大 3170×2725 |
|---|---|---|---|---|
| 预处理 | 3.5 | 7.9 | 8.8 | 20.9 |
| DINOv2 前向 | 8.4 | 8.9 | 5.4 | 10.2 |
| kNN 打分 | 6.0 | 7.4 | 3.6 | 7.1 |
| 后处理 | 1.8 | 2.3 | 1.1 | 2.1 |
| **合计（计入）** | **19.7** | **26.5** | **18.9** | **40.4** |
| 读图（不计） | 1.8 | 43.8 | 133.0 | 274.8 |

成本取决于 **patch 数**而非像素数：接近正方形的图（37×37）最慢，长条图 resize 后 patch 少。

## 复现

### 环境
```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision transformers opencv-python-headless scikit-learn scikit-image pandas -i https://pypi.tuna.tsinghua.edu.cn/simple
```
已验证版本：torch 2.8.0+cu128, transformers 4.57.6, opencv 5.1.0, numpy 2.0.2。

### 权重
从 hf-mirror.com 下载 `facebook/dinov2-base` 到 `weights/dinov2-base/`（config.json, model.safetensors, preprocessor_config.json）。

### 运行
```bash
# 1. 构建库（输出 bank/bank.npy + bank/meta.json）
python build_bank.py --train-root <Omni-AD-30-release> --weights weights --out bank \
    --bank-size 300000 --layers 6,12 --long-edge 518

# 2. 推理（输出 preds/<class>/pred.json + pred_maps/test/*.npy）
python infer.py --mode post --post log_s4 --bank bank --raw-root raw --out preds
#   或一步到位（先算 raw 距离图再后处理，便于离线消融）
python infer.py --mode raw  --bank bank --weights weights --dataset-root <root> --out raw

# 3. 评测（需要官方 offline_eval/）
python eval_all.py --dataset-root <root> --pred-root preds --eval-dir offline_eval --out preds/summary
```

HPC（西电超算 Unischeduler）作业脚本见 `run_all_v1.sh`、`run_ablation.sh`，环境搭建见 `hpc_setup.sh`，操作手册见 `README_HPC.md`。

## 文件说明

| 文件 | 作用 |
|---|---|
| `model.py` | DINOv2 特征提取（`DinoExtractor`）：预处理、多层 token、归一化 |
| `build_bank.py` | 构建统一库 + 标定全局尺度 |
| `infer.py` | 推理：`raw` 模式存原始距离图 / `post` 模式离线后处理消融 / `eval` 模式一步到位 |
| `eval_all.py` | 逐类调用官方评测脚本并聚合；GPU AUPRO 失败自动回退 CPU（cloth3 边界 bug） |
| `bench_latency.py` | 按赛制口径分阶段实测时延 |
| `head.py` / `pseudo.py` / `train_head.py` / `infer_v2.py` | V2 分割头（负结果，保留） |
| `extract_data.py` | 分块 zip 的流式解包（ZIP64） |
| `results/` | 各版本评测 csv 与对比表 |

## 已知局限（下一步方向）

- **Pixel-F1 0.43 是最大短板**（权重 13）：kNN 距离是无学习标量，不同缺陷类型最佳阈值差异大
- **细微缺陷不敏感**：划痕、浅污渍在 DINOv2 语义空间位移很小
- 单一线索（库距离），无空间上下文、无重建残差
- 下一步：引入重建残差 / 双解码器分歧等与 kNN 独立的异常信号（参考 A multi-signal dual-decoder framework, Sci. Rep. 2026）
