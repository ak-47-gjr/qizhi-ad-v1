# 西电高算 V1 基线操作手册

## 环境事实（已探测）
- 登录节点 `10.150.2.4`（校园网内），家目录 `/public/home/xdu26041212877`（/public 2.9P，空间充足）
- 调度器 Unischeduler：`jsub` 提交、`jjobs` 查询、`jhist -l <id>` 历史
- GPU 队列 `gpu_4090`（RTX 4090 24G，驱动 595.104.02 / CUDA 13.2，1TB 内存）
- 登录节点可访问清华 pip 源；**无外网**（HF 不通）→ 权重与数据从本机上传
- 系统 Python 3.9.16（venv 装 torch 即可，wheel 自带 CUDA 运行时）

## 目录布局（~/qizhi_v1/）
```
qizhi_v1/
├── venv/                  # hpc_setup.sh 创建
├── Omni-AD-30-release_20261130163602.zip   # 6.2GB 原始包（scp 上传）
├── data/Omni-AD-30-release/                # extract_data.py 解包产物（30 类）
├── weights/dinov2-base/                    # DINOv2 ViT-B/14 权重（本机上传）
├── offline_eval/                           # 官方评测脚本（本机上传）
├── build_bank.py  infer.py  eval_all.py  extract_data.py
├── hpc_setup.sh   run_all_v1.sh
├── bank/  preds/  logs/  summary_summary.{json,csv}
```

## 操作序列
```bash
# 1) 登录节点：环境 + 解数据（约 5-10 分钟，一次性）
cd ~/qizhi_v1 && bash hpc_setup.sh

# 2) 提交 GPU 作业（建库+推理+评测，预计 15-30 分钟）
cd ~/qizhi_v1
jsub -q gpu_4090 -n 1 -gpgpu 1 -J v1_baseline \
     -o 'logs/v1_%J.out' -e 'logs/v1_%J.err' \
     'bash run_all_v1.sh'

# 3) 查进度
jjobs
tail -f ~/qizhi_v1/logs/v1_<jobid>.out
```

## 说明
- V1 = 无训练基线：DINOv2 冻结特征（block 6+12 拼接、归一化）→ 全 30 类统一 coreset 库（30 万 token）→ kNN 余弦距离 → 全局标定（训练集留出 5% 图像、p99.9 分位尺度）→ 异常图长边 512 + σ=4 高斯平滑 + 全局映射 [0,1]。
- 评测：官方 eval_offline.py 逐类跑，等权平均 5 指标，综合分 = (13·PF1+13·PAP+9·IF1+9·IAP+6·PRO)/50。
- 本地 WSL（openpcdet env, torch 2.9.1+cu128, RTX 5060）已完成同代码冒烟验证。
