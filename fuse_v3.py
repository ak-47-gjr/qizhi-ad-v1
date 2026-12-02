# -*- coding: utf-8 -*-
"""V3 线索融合消融（纯 CPU，读 raw_v3/*.npz）。

每条线索用自己的全局尺度做 log 变换（尺度 = 全类 raw 值的 p99.9，类无关），
再按权重融合。输出 preds_v3/<variant>/<cls>/ 供 eval_all.py 评测。

用法:
  python fuse_v3.py --raw-root raw_v3 --out preds_v3 --variant knn_only
  python fuse_v3.py --raw-root raw_v3 --out preds_v3 --variant fuse_kad --w-knn 1 --w-a 0.5 --w-dis 0.5
"""
import argparse, json, os, sys, time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer import POST  # noqa: E402  复用 V1 的 log 后处理

CUES = ["knn", "res_a", "res_b", "dis"]


def list_raw(root):
    out = {}
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls, "raw", "test")
        if os.path.isdir(d):
            out[cls] = (d, json.load(open(os.path.join(root, cls, "raw", "meta.json"))))
    return out


def global_scale(raw, cue, n_sample=20000, q=0.999, seed=0, eps=1e-6):
    """跨所有类采样 patch 值 → p99.9 作为该线索的全局尺度（类无关）。"""
    rng = np.random.default_rng(seed)
    vals = []
    for cls, (d, _) in raw.items():
        for fn in sorted(os.listdir(d))[:: max(1, len(os.listdir(d)) // 5)]:
            vals.append(np.load(os.path.join(d, fn))[cue].ravel()[::7])
    vals = np.concatenate(vals)
    vals = vals[rng.choice(len(vals), min(len(vals), n_sample * 7), replace=False)]
    return max(float(np.quantile(vals, q)), eps)  # eps 防止退化数据下 scale=0 → nan


def log_map(a, scale, k=10.0, m=4.0):
    return np.log1p(np.clip(a, 0, None) / scale * k) / np.log1p(k * m)


# 预定义变体：名 → 权重 dict
VARIANTS = {
    "knn_only": {"knn": 1.0},
    "a_only": {"res_a": 1.0},
    "b_only": {"res_b": 1.0},
    "dis_only": {"dis": 1.0},
    "fuse_ka": {"knn": 1.0, "res_a": 0.5},
    "fuse_kd": {"knn": 1.0, "dis": 0.5},
    "fuse_kad": {"knn": 1.0, "res_a": 0.5, "dis": 0.5},
    "fuse_all": {"knn": 1.0, "res_a": 0.5, "res_b": 0.5, "dis": 0.5},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--scales", default="", help="json；空则自动标定并写 <out>/scales.json")
    ap.add_argument("--sigma", type=float, default=4.0)
    args = ap.parse_args()
    raw = list_raw(args.raw_root)
    sp = args.scales or os.path.join(args.out, "scales.json")
    if os.path.exists(sp):
        scales = json.load(open(sp))
    else:
        print("[calib] computing global scales ...")
        scales = {c: global_scale(raw, c) for c in CUES}
        os.makedirs(args.out, exist_ok=True)
        json.dump(scales, open(sp, "w"), indent=2)
        print("[calib]", {k: round(v, 4) for k, v in scales.items()})
    weights = VARIANTS.get(args.variant)
    if weights is None:
        raise SystemExit(f"unknown variant {args.variant}; choose from {list(VARIANTS)}")
    # 需要原图尺寸来 resize 到 512：读 dataset 中的 test 图尺寸
    build_with_sizes(raw, weights, scales, os.path.join(args.out, args.variant), args.sigma)


def build_with_sizes(raw, weights, scales, out, sigma):
    """生成 512 长边图：用 meta 里的原图 (h,w) 精确 resize 到评测 GT 的目标尺寸。"""
    for cls, (d, meta) in raw.items():
        odir = os.path.join(out, cls)
        mdir = os.path.join(odir, "pred_maps", "test")
        os.makedirs(mdir, exist_ok=True)
        predj = {}
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(d, fn))
            stem = fn[:-4]
            # 从 meta 中按 stem 找真实 key（测试图扩展名可能不是 .png）
            cands = [k for k in meta if k.startswith("test/") and k.rsplit(".", 1)[0] == "test/" + stem]
            if not cands:
                continue
            key = cands[0]
            h, w = meta[key]["hw"]
            s512 = 512.0 / max(h, w)
            th, tw = max(1, int(round(h * s512))), max(1, int(round(w * s512)))
            maps, score = None, 0.0
            for cue, w in weights.items():
                lm = log_map(z[cue], scales[cue])
                lm = cv2.resize(lm.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
                lm = cv2.GaussianBlur(lm, (0, 0), sigma)
                top_key = {"knn": "top_knn", "res_a": "top_a", "res_b": "top_b", "dis": "top_dis"}[cue]
                s = log_map(np.array([meta[key][top_key]]), scales[cue])[0]
                maps = w * lm if maps is None else maps + w * lm
                score += w * s
            tot = sum(weights.values())
            maps = np.clip(np.nan_to_num(maps / tot, nan=0.0, posinf=1.0, neginf=0.0), 0, 1).astype(np.float16)
            np.save(os.path.join(mdir, stem + ".npy"), maps)
            sc = float(np.clip(np.nan_to_num(score / tot, nan=0.0), 0, 1))
            predj[key] = {"anomaly_score": sc, "anomaly_map": f"pred_maps/test/{stem}.npy"}
        json.dump(predj, open(os.path.join(odir, "pred.json"), "w"))
        print(f"[{cls}] {os.path.basename(out)} done", flush=True)


if __name__ == "__main__":
    main()
