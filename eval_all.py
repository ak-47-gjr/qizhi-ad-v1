# -*- coding: utf-8 -*-
"""30 类逐类评测 + 等权聚合（复用官方 eval_offline.py）。

用法:
  python eval_all.py --dataset-root <数据根> --pred-root <pred根> \
      --eval-dir <官方offline_eval目录> --out <summary路径前缀>
逐类跑: eval_offline.py --data-path <root>/<cls> --pred-path <pred-root>/<cls> --out <cls>_eval.json
聚合: 每类等权平均五项指标 → 赛制综合分 (13*PF1+13*PAP+9*IF1+9*IAP+6*PRO)/50
"""
import argparse, glob, json, os, subprocess, sys, time

import numpy as np

METRICS = ["pixel_f1", "pixel_ap", "image_f1", "image_ap", "pixel_aupro"]
WEIGHTS = {"pixel_f1": 13, "pixel_ap": 13, "image_f1": 9, "image_ap": 9, "pixel_aupro": 6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--eval-dir", required=True, help="官方 offline_eval 目录（含 eval_offline.py）")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--only", default="", help="只跑指定类，逗号分隔")
    ap.add_argument("--skip-run", action="store_true", help="不重跑单类评测，直接聚合已有 json")
    ap.add_argument("--out", default="summary")
    args = ap.parse_args()
    # 子进程以 --eval-dir 为 cwd，所有路径转绝对
    args.dataset_root = os.path.abspath(args.dataset_root)
    args.pred_root = os.path.abspath(args.pred_root)
    args.eval_dir = os.path.abspath(args.eval_dir)
    args.out = os.path.abspath(args.out)

    classes = sorted(d for d in os.listdir(args.dataset_root)
                     if os.path.isdir(os.path.join(args.dataset_root, d, "test")))
    if args.only:
        keep = set(args.only.split(","))
        classes = [c for c in classes if c in keep]
    print(f"classes: {len(classes)}")

    def run_one(cls, outf, device):
        cmd = [args.python, "eval_offline.py",
               "--data-path", os.path.join(args.dataset_root, cls),
               "--pred-path", os.path.join(args.pred_root, cls),
               "--out", outf, "--device", device]
        t0 = time.time()
        r = subprocess.run(cmd, cwd=args.eval_dir, capture_output=True, text=True)
        ok = r.returncode == 0 and os.path.exists(outf)
        return ok, time.time() - t0, r

    if not args.skip_run:
        for i, cls in enumerate(classes):
            outf = os.path.join(args.pred_root, cls + "_eval.json")
            if os.path.exists(outf):
                print(f"[{i+1}/{len(classes)}] {cls} cached")
                continue
            print(f"[{i+1}/{len(classes)}] {cls} ...", flush=True)
            ok, dt, r = run_one(cls, outf, "auto")
            if not ok:
                # GPU 版 compute_pro 在极小 GT / 极少图 的边界情况会崩，回退 CPU
                print(f"  gpu/auto failed ({r.stderr.strip().splitlines()[-1][:80] if r.stderr.strip() else 'no output'}), retry on cpu ...", flush=True)
                ok, dt, r = run_one(cls, outf, "cpu")
            print(f"  {'ok' if ok else 'FAILED'} {dt:.0f}s" if ok
                  else f"  FAILED rc={r.returncode}\n  {r.stdout[-500:]}\n  {r.stderr[-500:]}")

    # 聚合
    rows, nan_classes = [], []
    for cls in classes:
        outf = os.path.join(args.pred_root, cls + "_eval.json")
        if not os.path.exists(outf):
            nan_classes.append(cls)
            continue
        m = json.load(open(outf, encoding="utf-8"))
        r = m.get("result", m)  # 官方输出把指标放在 result 子对象
        rows.append({"class": cls, **{k: float(r.get(k, np.nan)) for k in METRICS}})

    if not rows:
        print("no results to aggregate")
        sys.exit(1)

    vals = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in METRICS}
    means = {k: float(np.nanmean(v)) for k, v in vals.items()}
    composite = sum(WEIGHTS[k] * means[k] for k in METRICS) / 50.0
    worst = sorted(rows, key=lambda r: sum(WEIGHTS[k] * (r[k] if not np.isnan(r[k]) else 0) for k in METRICS))

    print("\n===== per-class (worst first) =====")
    for r in worst[:10]:
        print("  {class:24s} PF1={pixel_f1:.3f} PAP={pixel_ap:.3f} IF1={image_f1:.3f} "
              "IAP={image_ap:.3f} PRO={pixel_aupro:.3f}".format(**r))
    print("\n===== equal-weight means over {} classes =====".format(len(rows)))
    for k in METRICS:
        print(f"  {k:12s} {means[k]:.4f}")
    print(f"  COMPOSITE   {composite:.4f}  (公式=(13*PF1+13*PAP+9*IF1+9*IAP+6*PRO)/50)")
    if nan_classes:
        print("  missing/failed classes:", nan_classes)

    with open(args.out + "_summary.json", "w", encoding="utf-8") as f:
        json.dump({"per_class": rows, "means": means, "composite": composite,
                   "nan_classes": nan_classes}, f, indent=2, ensure_ascii=False)
    with open(args.out + "_summary.csv", "w", encoding="utf-8") as f:
        f.write("class," + ",".join(METRICS) + "\n")
        for r in rows:
            f.write(r["class"] + "," + ",".join(f"{r[k]:.6f}" for k in METRICS) + "\n")
        f.write("MEAN," + ",".join(f"{means[k]:.6f}" for k in METRICS) + "\n")
        f.write(f"COMPOSITE,{composite:.6f}\n")
    print("saved:", args.out + "_summary.json / .csv")


if __name__ == "__main__":
    main()
