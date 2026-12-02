# -*- coding: utf-8 -*-
"""V1 基线推理：统一库 kNN → 异常图 + 图级分数。

eval 模式:    --dataset-root（含 <class>/test/*.png）→ <out>/<class>/{pred.json, pred_maps/test/*.npy}
platform 模式: --images <flat_dir> → <out>/{pred.json, pred_maps/test/*.npy}
库: --bank 指向目录（bank.npy+meta.json）或打包的 output.bin。
"""
import argparse, json, os, sys, time, tarfile

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DinoExtractor  # noqa: E402


def load_bank(path):
    if os.path.isfile(path):  # 打包的 output.bin
        with tarfile.open(path) as tf:
            meta = json.load(tf.extractfile("meta.json"))
            buf = tf.extractfile("bank.npy").read()
            from io import BytesIO
            bank = np.load(BytesIO(buf))
    else:
        meta = json.load(open(os.path.join(path, "meta.json"), encoding="utf-8"))
        bank = np.load(os.path.join(path, "bank.npy"))
    return bank, meta


class Predictor:
    def __init__(self, bank_path, weights_root, device=None):
        bank, meta = load_bank(bank_path)
        self.meta = meta
        self.bank = torch.from_numpy(bank).to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ext = DinoExtractor(weights_root or ".", layers=meta["layers"],
                                 long_edge=meta["long_edge"], device=device)
        self.scale = float(meta["scale"])
        self.blur_sigma = float(meta.get("blur_sigma", 4.0))
        self.topk_frac = float(meta.get("topk_frac", 0.01))

    @torch.no_grad()
    def raw_map(self, img_bgr, chunk=4096):
        """→ (raw fp32 HxW 长边512 的纯双线性 kNN 距离图, 未平滑未归一化), top1% 距离均值, (gh,gw))"""
        x, (gh, gw) = self.ext.preprocess(img_bgr)
        tok = self.ext.tokens(x)[0]  # (N, D)
        mx = None
        for s in range(0, len(tok), chunk):
            sim = tok[s:s + chunk].half() @ self.bank.T
            m = sim.max(dim=1).values.float()
            mx = m if mx is None else torch.maximum(mx, m)
        d_grid = (1.0 - mx).reshape(gh, gw).float().cpu().numpy()  # 原始余弦距离
        k = max(1, int(round(gh * gw * self.topk_frac)))
        top = float(np.sort(d_grid.ravel())[::-1][:k].mean())
        h, w = img_bgr.shape[:2]
        s512 = 512.0 / max(h, w)
        th = max(1, int(round(h * s512)))
        tw = max(1, int(round(w * s512)))
        amap = cv2.resize(d_grid.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        return amap, top, (gh, gw)

    def predict(self, img_bgr):
        """V1 原版后处理：σ=4 平滑 + 全局尺度映射。"""
        amap, top, grid = self.raw_map(img_bgr)
        amap = cv2.GaussianBlur(amap, (0, 0), self.blur_sigma)
        amap = np.clip(amap / self.scale, 0.0, 1.0).astype(np.float16)
        return amap, float(np.clip(top / self.scale, 0.0, 1.0)), grid


# ---------------- 后处理方案（离线消融用，全部只吃 raw 图 + top） ----------------

def post_global(amap, top, scale, sigma):
    """V1 原版：全局尺度。"""
    if sigma > 0:
        amap = cv2.GaussianBlur(amap, (0, 0), sigma)
    return np.clip(amap / scale, 0.0, 1.0), float(np.clip(top / scale, 0.0, 1.0))


def post_perimage_z(amap, top, scale, sigma):
    """per-image 标准化：(d - mean) / std → 再经 sigmoid 压到 [0,1]（避免负值/裁剪）。
    图级分数：用 top 与该图分布的关系 (top - mean)/std，经同一 sigmoid。"""
    if sigma > 0:
        amap = cv2.GaussianBlur(amap, (0, 0), sigma)
    mu, sd = float(amap.mean()), float(amap.std() + 1e-6)
    z = (amap - mu) / sd
    out = 1.0 / (1.0 + np.exp(-z))
    ztop = (top - mu) / sd
    return out.astype(np.float16), float(1.0 / (1.0 + np.exp(-ztop)))


def post_perimage_mm(amap, top, scale, sigma):
    """per-image min-max（评测脚本内部也会这么做，但我们提前做并保留图级 top 的信息）。"""
    if sigma > 0:
        amap = cv2.GaussianBlur(amap, (0, 0), sigma)
    lo, hi = float(amap.min()), float(amap.max())
    out = (amap - lo) / (hi - lo + 1e-6)
    return out.astype(np.float16), float((top - lo) / (hi - lo + 1e-6))


def post_log_global(amap, top, scale, sigma, k=10.0, m=4.0):
    """全局尺度 + log 变换压缩长尾：log(1 + d/scale·k) / log(1 + k·m)，d = m·scale 处饱和到 1。
    k 控制压缩强度（越大越接近线性），m 为饱和点（scale 的倍数）。"""
    if sigma > 0:
        amap = cv2.GaussianBlur(amap, (0, 0), sigma)
    denom = np.log1p(k * m)
    out = np.log1p(amap / scale * k) / denom
    return np.clip(out, 0.0, 1.0).astype(np.float16), float(np.clip(np.log1p(top / scale * k) / denom, 0, 1))


POST = {
    "global_s4": lambda a, t, s: post_global(a, t, s, 4.0),
    "global_s0": lambda a, t, s: post_global(a, t, s, 0.0),
    "global_s2": lambda a, t, s: post_global(a, t, s, 2.0),
    "z_s4": lambda a, t, s: post_perimage_z(a, t, s, 4.0),
    "z_s2": lambda a, t, s: post_perimage_z(a, t, s, 2.0),
    "z_s0": lambda a, t, s: post_perimage_z(a, t, s, 0.0),
    "mm_s4": lambda a, t, s: post_perimage_mm(a, t, s, 4.0),
    "mm_s2": lambda a, t, s: post_perimage_mm(a, t, s, 2.0),
    "log_s2": lambda a, t, s: post_log_global(a, t, s, 2.0),
    "log_s4": lambda a, t, s: post_log_global(a, t, s, 4.0),
    # 参数扫描：k = 压缩强度，m = 饱和点（scale 倍数）
    "log_k5_m4": lambda a, t, s: post_log_global(a, t, s, 4.0, k=5.0, m=4.0),
    "log_k20_m4": lambda a, t, s: post_log_global(a, t, s, 4.0, k=20.0, m=4.0),
    "log_k40_m4": lambda a, t, s: post_log_global(a, t, s, 4.0, k=40.0, m=4.0),
    "log_k10_m2": lambda a, t, s: post_log_global(a, t, s, 4.0, k=10.0, m=2.0),
    "log_k10_m8": lambda a, t, s: post_log_global(a, t, s, 4.0, k=10.0, m=8.0),
}


def run_raw_mode(args):
    """只算 raw 距离图，保存 raw/*.npy + raw/meta.json（top, grid），供离线后处理消融。"""
    import json
    pred = Predictor(args.bank, args.weights, device=args.device)
    root = args.dataset_root
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d, "test")))
    for cls in classes:
        tdir = os.path.join(root, cls, "test")
        names = sorted(f for f in os.listdir(tdir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        mdir = os.path.join(args.out, cls, "raw", "test")
        os.makedirs(mdir, exist_ok=True)
        meta = {}
        t0 = time.time()
        for i, fn in enumerate(names):
            img = cv2.imread(os.path.join(tdir, fn), cv2.IMREAD_COLOR)
            amap, top, grid = pred.raw_map(img)
            np.save(os.path.join(mdir, fn.rsplit(".", 1)[0] + ".npy"), amap.astype(np.float32))
            meta[f"test/{fn}"] = {"top": top, "grid": list(grid)}
        with open(os.path.join(args.out, cls, "raw", "meta.json"), "w") as f:
            json.dump(meta, f)
        print(f"[{cls}] raw {len(names)} imgs in {time.time()-t0:.0f}s", flush=True)


def run_post_mode(args):
    """离线后处理消融：读 raw/ → 按 --post 方案生成 preds/<variant>/<class>/ → 官方评测。"""
    import json
    scale = float(json.load(open(os.path.join(args.bank, "meta.json")))["scale"]) \
        if os.path.isdir(args.bank) else float(args.scale)
    fn_post = POST[args.post]
    root = args.raw_root
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d, "raw", "test")))
    for cls in classes:
        rdir = os.path.join(root, cls, "raw", "test")
        meta = json.load(open(os.path.join(root, cls, "raw", "meta.json")))
        odir = os.path.join(args.out, cls)
        mdir = os.path.join(odir, "pred_maps", "test")
        os.makedirs(mdir, exist_ok=True)
        predj = {}
        for fn in sorted(os.listdir(rdir)):
            amap = np.load(os.path.join(rdir, fn))
            key = "test/" + fn.replace(".npy", ".png")
            top = meta[key]["top"]
            out, score = fn_post(amap, top, scale)
            np.save(os.path.join(mdir, fn), out)
            predj[key] = {"anomaly_score": score, "anomaly_map": f"pred_maps/test/{fn}"}
        with open(os.path.join(odir, "pred.json"), "w") as f:
            json.dump(predj, f)
        print(f"[{cls}] {args.post} done", flush=True)


def run_eval_mode(args):
    pred = Predictor(args.bank, args.weights, device=args.device)
    root = args.dataset_root
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d, "test")))
    for cls in classes:
        tdir = os.path.join(root, cls, "test")
        names = sorted(f for f in os.listdir(tdir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        odir = os.path.join(args.out, cls)
        mdir = os.path.join(odir, "pred_maps", "test")
        os.makedirs(mdir, exist_ok=True)
        predj = {}
        t0 = time.time()
        for i, fn in enumerate(names):
            img = cv2.imread(os.path.join(tdir, fn), cv2.IMREAD_COLOR)
            amap, score, _ = pred.predict(img)
            key = f"test/{fn}"
            np.save(os.path.join(mdir, fn.rsplit(".", 1)[0] + ".npy"), amap)
            predj[key] = {"anomaly_score": float(score),
                          "anomaly_map": f"pred_maps/test/{fn.rsplit('.', 1)[0]}.npy"}
            if (i + 1) % 100 == 0:
                print(f"  [{cls}] {i+1}/{len(names)} {(i+1)/(time.time()-t0):.1f} img/s", flush=True)
        with open(os.path.join(odir, "pred.json"), "w") as f:
            json.dump(predj, f)
        print(f"[{cls}] done {len(names)} imgs in {time.time()-t0:.0f}s", flush=True)


def run_platform_mode(args):
    pred = Predictor(args.bank, args.weights, device=args.device)
    mdir = os.path.join(args.out, "pred_maps", "test")
    os.makedirs(mdir, exist_ok=True)
    names = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    predj = {}
    for fn in names:
        img = cv2.imread(os.path.join(args.images, fn), cv2.IMREAD_COLOR)
        amap, score, _ = pred.predict(img)
        np.save(os.path.join(mdir, fn.rsplit(".", 1)[0] + ".npy"), amap)
        predj[f"test/{fn}"] = {"anomaly_score": float(score),
                               "anomaly_map": f"pred_maps/test/{fn.rsplit('.', 1)[0]}.npy"}
    with open(os.path.join(args.out, "pred.json"), "w") as f:
        json.dump(predj, f)
    print(f"platform-mode: {len(names)} imgs -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="", help="库目录或 output.bin")
    ap.add_argument("--weights", default="", help="包含 <model> 子目录的根；空则按 meta.model 原样加载")
    ap.add_argument("--dataset-root", default="", help="eval 模式：含 <class>/test 的根")
    ap.add_argument("--images", default="", help="platform 模式：平铺图像目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--mode", default="eval", choices=["eval", "platform", "raw", "post"],
                    help="raw=只算距离图存盘; post=离线后处理消融")
    ap.add_argument("--raw-root", default="", help="post 模式：raw/ 所在根")
    ap.add_argument("--post", default="global_s4", help="post 模式：后处理方案名")
    ap.add_argument("--scale", type=float, default=0.2637, help="post 模式 bank 不可读时的全局尺度")
    args = ap.parse_args()
    if args.mode == "raw":
        run_raw_mode(args)
    elif args.mode == "post":
        run_post_mode(args)
    elif args.dataset_root:
        run_eval_mode(args)
    elif args.images:
        run_platform_mode(args)
    else:
        print("need --dataset-root / --images / --mode raw|post")
        sys.exit(1)


if __name__ == "__main__":
    main()
