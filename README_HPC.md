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
#    ⚠ -o/-e 必须用绝对路径！相对路径的 cwd 取决于 jsub 执行时的位置，
#      曾出现作业 RUN 但日志写到不存在目录 → 静默丢失，且无法诊断。
Q=/public/home/xdu26041212877/qizhi_v1
jsub -q gpu_4090 -n 4 -gpgpu 1 -J v1_baseline \
     -o "$Q/logs/v1_%J.out" -e "$Q/logs/v1_%J.err" \
     "cd $Q && bash $Q/run_all_v1.sh"

# 3) 查进度 / 终止
jjobs
tail -f ~/qizhi_v1/logs/v1_<jobid>.out
jctrl kill <jobid>      # 不是 jkill / jdel（都不存在）
```

## 从 Windows 提交的注意事项（踩坑记录）
- PowerShell 的 `ssh "..."` 字符串里 `$m:`、`\$`、`\"` 都会被搅乱 → **一律把远端命令写成 .sh 文件，用 `Get-Content x.sh -Raw | ssh host "tr -d '\r' | bash"` 管道执行**
- 管道 bash 里 `cd ~/qizhi_v1` 可能因 `~` 展开问题失败 → 用**绝对路径** `/public/home/xdu26041212877/qizhi_v1`
- scp 后统一 `sed -i 's/\r$//' *.sh *.py`（仓库已加 `.gitattributes` 强制 LF，从 git clone 的文件不会有此问题）
- 计算节点不能从登录节点直接 ssh（`Connection closed`），看进程用 `jjobs -l` 或查日志
- GitHub 推送在校园网下常被 reset，本机 7897 端口有代理：`git config http.proxy http://127.0.0.1:7897`（已设为仓库级）

## 说明
- V1 = 无训练基线：DINOv2 冻结特征（block 6+12 拼接、归一化）→ 全 30 类统一 coreset 库（30 万 token）→ kNN 余弦距离 → 全局标定（训练集留出 5% 图像、p99.9 分位尺度）→ 异常图长边 512 + σ=4 高斯平滑 + **log 变换** `log1p(d/scale·10)/log1p(40)` 映射 [0,1]。综合 0.640（30 类）。
- V2 = 伪异常训练的分割头，综合 0.596 < V1，负结果。
- V3 = 反蒸馏双解码器（`run_v3.sh`）：四线索 kNN / 重建残差 A / 重建残差 B / 分歧，CPU 端融合消融。
- 评测：官方 eval_offline.py 逐类跑，等权平均 5 指标，综合分 = (13·PF1+13·PAP+9·IF1+9·IAP+6·PRO)/50。cloth3 等 GPU AUPRO 边界 bug 由 eval_all.py 自动回退 CPU。
- 本地 WSL（openpcdet env, torch 2.9.1+cu128, RTX 5060）已完成同代码冒烟验证。
