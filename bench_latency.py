# -*- coding: utf-8 -*-
"""V1 推理延迟实测：按赛制口径拆分阶段。

计入 100ms：预处理(resize/归一化/送显存) + 模型前向 + kNN打分 + 后处理(上采样/平滑/映射)
不计入   ：读图解码、写 npy/pred.json、日志

输出：按图片尺寸分组的 median / p95（ms）。
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DinoExtractor, list_images  # noqa: E402
from infer import load_bank  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--per-group", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank_np, meta = load_bank(args.bank)
    bank = torch.from_numpy(bank_np).to(device)
    ext = DinoExtractor(args.weights, layers=meta["layers"], long_edge=meta["long_edge"], device=device)
    scale = float(meta["scale"])
    sigma = float(meta.get("blur_sigma", 4.0))
    topk_frac = float(meta.get("topk_frac", 0.01))
    print(f"device={device} bank={tuple(bank.shape)} long_edge={meta['long_edge']} scale={scale:.4f}")

    # 收集所有测试图，按长边分组
    files = [f for f in list_images(args.dataset_root) if "/test/" in f.replace("\\", "/")]
    print(f"candidate test images: {len(files)}")
    sized = []
    for f in files:
        im = cv2.imread(os.path.join(args.dataset_root, f), cv2.IMREAD_REDUCED_COLOR_8)  # 只取尺寸，快速
        if im is None:
            continue
        h, w = im.shape[:2]
        sized.append((max(h, w) * 8, f))
    sized.sort()
    if not sized:
        print("no images found")
        sys.exit(1)
    groups = {
        "small(p10)": [sized[int(len(sized) * 0.10)][1]],
        "median(p50)": [sized[int(len(sized) * 0.50)][1]],
        "large(p90)": [sized[int(len(sized) * 0.90)][1]],
        "max": [sized[-1][1]],
    }
    # 每组补足 per-group 张（同组附近取）
    for name, idx in [("small(p10)", int(len(sized) * 0.10)), ("median(p50)", int(len(sized) * 0.50)),
                      ("large(p90)", int(len(sized) * 0.90))]:
        lo = max(0, idx - args.per_group // 2)
        groups[name] = [sized[i][1] for i in range(lo, min(len(sized), lo + args.per_group))]

    def run_one(rel):
        """返回各阶段 ms。"""
        t = {}
        t0 = time.perf_counter()
        img = cv2.imread(os.path.join(args.dataset_root, rel), cv2.IMREAD_COLOR)
        t["decode"] = (time.perf_counter() - t0) * 1000
        if img is None:
            return None
        h, w = img.shape[:2]

        sync(); t0 = time.perf_counter()
        x, (gh, gw) = ext.preprocess(img)
        sync()
        t["pre"] = (time.perf_counter() - t0) * 1000

        sync(); t0 = time.perf_counter()
        tok = ext.tokens(x)[0]
        sync()
        t["fwd"] = (time.perf_counter() - t0) * 1000

        sync(); t0 = time.perf_counter()
        mx = None
        for s in range(0, len(tok), 4096):
            sim = tok[s:s + 4096].half() @ bank.T
            m = sim.max(dim=1).values.float()
            mx = m if mx is None else torch.maximum(mx, m)
        d_grid = (1.0 - mx).reshape(gh, gw).float().cpu().numpy()
        sync()
        t["knn"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        k = max(1, int(round(gh * gw * topk_frac)))
        top = float(np.sort(d_grid.ravel())[::-1][:k].mean())
        amap = np.log1p(d_grid / scale * 10.0) / np.log1p(40.0)
        s512 = 512.0 / max(h, w)
        th, tw = max(1, int(round(h * s512))), max(1, int(round(w * s512)))
        amap = cv2.resize(amap.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        amap = cv2.GaussianBlur(amap, (0, 0), sigma)
        amap = np.clip(amap, 0, 1).astype(np.float16)
        _ = float(np.clip(np.log1p(top / scale * 10.0) / np.log1p(40.0), 0, 1))
        t["post"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        np.save("/tmp/_bench.npy", amap)
        json.dump({"test/x.png": {"anomaly_score": 0.5, "anomaly_map": "pred_maps/test/x.npy"}}, open("/tmp/_bench.json", "w"))
        t["save"] = (time.perf_counter() - t0) * 1000

        t["COUNTED"] = t["pre"] + t["fwd"] + t["knn"] + t["post"]
        t["wh"] = f"{w}x{h}"
        return t

    # 预热
    warm_files = groups["median(p50)"][: args.warmup]
    for rel in warm_files:
        run_one(rel)
    print("warmup done")

    keys = ["pre", "fwd", "knn", "post", "COUNTED", "decode", "save"]
    lines = []
    lines.append(f"\n{'group':12s} {'n':>3s} {'size':>12s} " + " ".join(f"{k:>8s}" for k in keys))
    summary = {}
    for name, rels in groups.items():
        recs = [r for r in (run_one(rel) for rel in rels) if r]
        if not recs:
            continue
        med = {k: float(np.median([r[k] for r in recs])) for k in keys}
        p95 = {k: float(np.percentile([r[k] for r in recs], 95)) for k in keys}
        size = recs[0]["wh"]
        lines.append(f"{name:12s} {len(recs):3d} {size:>12s} " + " ".join(f"{med[k]:8.1f}" for k in keys))
        summary[name] = {"n": len(recs), "size": size, "median": med, "p95": p95}

    # 全量（所有组混在一起）的 COUNTED 分布
    allc = []
    for name, rels in groups.items():
        for rel in rels:
            r = run_one(rel)
            if r:
                allc.append(r["COUNTED"])
    lines.append(f"\nALL images: n={len(allc)} COUNTED median={np.median(allc):.1f}ms "
                 f"p95={np.percentile(allc,95):.1f}ms max={max(allc):.1f}ms")
    lines.append("\n(COUNTED = pre + fwd + knn + post = 赛制计入 100ms 的部分)")
    txt = "\n".join(lines)
    print(txt)
    json.dump({"summary": summary, "all_counted": allc}, open(args.out, "w"), indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
