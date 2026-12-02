# Omni-AD 无监督异常检测

第五届"启智杯"机器智能大赛视觉算法创新赛道参赛方案。基于 Omni-AD-30 子集的无监督异常检测与定位。

## 两套方案对比

| | **统一库方案**（`build_bank.py` / `infer*.py`） | 逐类别库方案（`baseline.py` / `v2.py` / `v3.py`） |
|---|---|---|
| 骨干 | DINOv2 ViT-B/14（HF transformers） | DINOv3 ViT-B/16（timm，本地 safetensors） |
| 记忆库 | **全 30 类一个库**（213,871 token） | 每类别单独建库 |
| 推理时用类别信息 | **否** | **是**（按类别选库） |
| 赛规合规 | ✅ | ⚠️ 赛规要求"训练与推理均不得使用类别信息"，**逐类别库/按类别调权提交前需确认** |
| 综合分（比赛 5 指标） | **0.647**（V3 融合）/ 0.640（V1+log） | 未按比赛指标评测；P-AP 0.22 |
| Pixel-AP | **0.401** | 0.220 |

> 统一库方案的结果全部按官方 `eval_offline.py` 在 30 类上等权评测，逐类 csv 在 `results/`。

---

## 方案 A：统一库 kNN + 重建残差（合规，当前最优）

### 方法

```
构建库 (build_bank.py, ~3 min on RTX 4090)
  2252 张正常图 (30 类, 仅 train/good)
    → resize 长边 518 (=37×14), ImageNet 归一化
    → DINOv2 ViT-B/14 (冻结), 取第 6 层 + 第 12 层 patch token
      每层 L2 归一化 → 拼接 1536 维 → 再整体 L2 归一化
    → 每图 1369 token, 随机均匀采样 7%  → 库 213,871 × 1536 (fp16)
  预留 5% 训练图作标定集 → 对库 kNN → 距离 p99.9 = scale (0.2637)

推理 (infer.py, ~20 ms/img 计入口径)
  测试图 → 同样预处理 → 1369 token
    → 与库做 fp16 矩阵乘 → 每行 max → 余弦距离 d  → d_grid 37×37
    → 图级分数 = d_grid 最大 1% 的均值

后处理 (log 变换, 消融最优)
  d_grid → 双线性上采样到长边 512 → GaussianBlur σ=4
        → log(1 + d/scale × 10) / log(41) → clip [0,1] → fp16 npy

V3 融合 (train_rd.py → infer_v3.py → fuse_v3.py)
  冻结 DINOv2 teacher + 轻量卷积学生解码器重建 token
    → 残差 r = 1 − cos(t, t̂)，伪异常训练 + hinge 抗恒等 loss
    → knn 图 + 0.5 × 残差图（各自 log 变换后加权）
```

### 版本演进（30 类等权，官方评测）

| 版本 | 方法 | PF1 | PAP | IF1 | IAP | AUPRO | **综合** |
|---|---|---|---|---|---|---|---|
| V1 原始 | kNN + 线性 d/scale | 0.282 | 0.178 | 0.845 | 0.784 | 0.734 | 0.501 |
| **V1 + log** | kNN + log 变换 | 0.424 | 0.380 | 0.906 | 0.925 | 0.821 | **0.640** |
| V2 | 伪异常分割头（单独） | 0.376 | 0.342 | 0.884 | 0.889 | 0.753 | 0.596 ❌ |
| V3-a | 重建残差 A（单独） | 0.227 | 0.181 | 0.813 | 0.755 | 0.535 | 0.453 |
| **V3 fuse** | **kNN + 0.5×残差 A** | **0.437** | **0.401** | 0.905 | **0.926** | **0.833** | **0.647** ✅ |
| V3 fuse_all | kNN + A + B + 分歧 | 0.362 | 0.320 | 0.895 | 0.917 | 0.800 | 0.599 ❌ |

- log 变换：29/29 类提升，+13.9 分。原版线性映射让 10%+ 像素饱和在 ≥0.94，log 去饱和。
- V2 分割头：伪异常（纹理突变）与真实细微缺陷分布差距大，负结果，代码保留。
- V3：重建残差单独弱（0.453）但与 kNN **互补**，融合 +0.7~1.0 分；双解码器分歧是噪声，已砍。

### 关键设计证据

| 决策 | 依据 |
|---|---|
| log 变换 k=10, m=4 | k∈[5,40]、m∈[2,8] 波动 ±0.0003，任何不饱和单调变换等效 |
| 保留 σ=4 平滑 | 三族消融 σ=4 > σ=2 > σ=0，平滑抑制 kNN 噪声而非抹缺陷 |
| 不用 per-image 标准化 | z-score 只提像素指标但损害图间可比性；min-max 更差（0.476） |
| 只允许 `/train/` 进库 | `list_images` 递归扫描，不过滤会把 test/GT 漏进库 |

### 时延（RTX 4090, `bench_latency.py`，赛制口径）

| 阶段 | 小图 | 中位 | 大图 | 最大 3170×2725 |
|---|---|---|---|---|
| 预处理 | 3.5 | 7.9 | 8.8 | 20.9 |
| DINOv2 前向 | 8.4 | 8.9 | 5.4 | 10.2 |
| kNN 打分 | 6.0 | 7.4 | 3.6 | 7.1 |
| 后处理 | 1.8 | 2.3 | 1.1 | 2.1 |
| **合计（计入）** | **19.7** | **26.5** | **18.9** | **40.4** |

全量 91 张：中位 19.8 ms / p95 27.0 ms / 最大 37.3 ms（上限 100 ms）。成本取决于 patch 数而非像素数。

### 复现

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision transformers timm safetensors opencv-python-headless scikit-learn scikit-image pandas

# 权重：hf-mirror.com 下载 facebook/dinov2-base 到 weights/dinov2-base/

# 1. 构建库
python build_bank.py --train-root <Omni-AD-30-release> --weights weights --out bank

# 2. V1 推理（raw → post 两步，便于离线消融）
python infer.py --mode raw  --bank bank --weights weights --dataset-root <root> --out raw
python infer.py --mode post --post log_s4 --raw-root raw --out preds

# 3. V3：训练反蒸馏 → 推理四线索 → CPU 融合
python train_rd.py --train-root <root> --weights weights --out v3_rd_e3 --epochs 3
python infer_v3.py --bank bank --decoders v3_rd_e3 --weights weights --dataset-root <root> --out raw_v3
python fuse_v3.py --raw-root raw_v3 --out preds_v3 --variant fuse_ka

# 4. 评测（需官方 offline_eval/）
python eval_all.py --dataset-root <root> --pred-root preds_v3/fuse_ka --eval-dir offline_eval --out preds_v3/fuse_ka/summary
```

HPC 作业脚本：`run_all_v1.sh`（V1）、`run_v3.sh`（V3 全流程）、`run_v3_fuse_eval.sh`（只重跑融合评测）。操作手册和踩坑记录见 `README_HPC.md`。

---

## 方案 B：逐类别 kNN + 伪异常分割头（DINOv3）

冻结的 DINOv3 ViT-B/16 主干提取 patch 特征，两路信号融合：

1. **kNN 记忆库**：每类别用正常样本特征建库，推理时取 patch 到记忆库的最近邻距离作为异常分（PatchCore 风格）
2. **伪异常分割头**：在冻结特征上训练轻量 MLP，用四种掩码几何（条纹/椭圆/多边形/块状）合成伪异常，BCE 监督
3. **融合**：两路信号归一化后加权求和，权重可在开发集上按类别网格搜索

| 版本 | 方法 | I-AUROC | P-AUROC | P-AP |
|------|------|---------|---------|------|
| v1 | 纯 kNN | 0.884 | 0.898 | 0.189 |
| v2c | kNN + 分割头（权重 0.25） | 0.870 | 0.880 | 0.220 |
| v3 | 改进伪异常 + 自动调权 | 0.872 | 0.884 | 0.115 |

```bash
python baseline.py --data-root <dataset> --weights <dinov3.safetensors> --out-dir banks --mode all
python v2.py       --data-root <dataset> --weights <dinov3.safetensors> --out-dir banks_v2 --mode all
python tune.py     --data-root <dataset> --weights <dinov3.safetensors> --bank-dir banks_v2 --out-dir tuned
python full_eval.py --data-root <dataset> --weights <dinov3.safetensors> --bank-dir banks_v2 --out-dir full_eval
```

DINOv3 权重：`timm/vit_base_patch16_dinov3.lvd1689m`（safetensors，无需 HF gated 授权）。

---

## 文件结构

```
model.py            DinoV3Extractor (timm) + DinoExtractor (HF) + list_images
── 方案 A：统一库 ──
build_bank.py       构建统一库 + 标定全局尺度
infer.py            V1 推理：raw / post / eval 三种模式
train_head.py       V2 伪异常分割头训练（负结果）
infer_v2.py         V2 推理
head.py pseudo.py   V2 组件：MLP 头、PCA、伪异常合成（cutpaste/perlin/超像素）
rd.py train_rd.py   V3 反蒸馏双解码器训练
infer_v3.py         V3 推理：输出 knn / res_a / res_b / dis 四线索 raw 图
fuse_v3.py          V3 融合消融（CPU，8 变体）
eval_all.py         逐类调官方评测并聚合；GPU AUPRO 失败自动回退 CPU
bench_latency.py    按赛制口径分阶段实测时延
extract_data.py     分块 zip 流式解包
results/            各版本评测 csv 与对比表
── 方案 B：逐类别 ──
baseline.py v2.py v3.py tune.py full_eval.py
scripts/            超算 jsub 提交脚本
── 运维 ──
hpc_setup.sh README_HPC.md run_*.sh
```

## 超算部署（西电，JHinno 调度器，`gpu_4090` 队列）

```bash
Q=/public/home/<user>/qizhi_v1
jsub -q gpu_4090 -n 4 -gpgpu 1 -J <name> -o "$Q/logs/%J.out" -e "$Q/logs/%J.err" "cd $Q && bash $Q/<script>.sh"
```

⚠ `-o/-e` 必须用**绝对路径**（相对路径曾导致日志静默丢失）。杀作业用 `jctrl kill <jobid>`（不是 `bkill`/`jkill`/`jdel`）。
