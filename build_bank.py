# -*- coding: utf-8 -*-
"""V1 基线：统一 coreset 特征库构建（训练阶段）。

无监督、无训练参数——只做特征提取 + 库采样 + 全局标定。
输出: <out>/bank.npy (fp16) + <out>/meta.json；可选 --pack 打包为单文件 output.bin。
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DinoExtractor, list_images  # noqa: E402


def knn_dist(queries, bank, device, chunk=2048):
    """queries (Nq,D) fp32 np, bank (Nb,D) fp16 torch-on-device → (Nq,) 余弦距离=1-maxsim."""
    import torch
    bt = bank  # torch fp16 on device
    out = np.empty(len(queries), dtype=np.float32)
    q = torch.from_numpy(queries).to(device)
    for s in range(0, len(queries), chunk):
        qc = q[s:s + chunk]
        sim = qc.half() @ bt.T  # (chunk, Nb) fp16
        mx = sim.max(dim=1).values.float()
        out[s:s + chunk] = (1.0 - mx).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", required=True,
                    help="训练图根目录：<root>/<class>/train/good/** 或任意含图目录")
    ap.add_argument("--weights", required=True, help="DINOv2 HF 模型目录")
    ap.add_argument("--out", required=True, help="输出目录（bank.npy/meta.json）")
    ap.add_argument("--layers", default="6,12", help="取哪些 block 的 token（默认 6,12）")
    ap.add_argument("--long-edge", type=int, default=518)
    ap.add_argument("--bank-size", type=int, default=300000, help="coreset 目标 token 数")
    ap.add_argument("--calib-max", type=int, default=30000, help="标定 token 上限")
    ap.add_argument("--calib-frac", type=float, default=0.05,
                    help="预留多少比例的图做标定（不进库）")
    ap.add_argument("--quantile", type=float, default=0.999,
                    help="全局尺度=标定距离分位数")
    ap.add_argument("--blur-sigma", type=float, default=4.0)
    ap.add_argument("--topk-frac", type=float, default=0.01)
    ap.add_argument("--pack", default="", help="另存为单文件 output.bin 的路径")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",")]
    rng = np.random.default_rng(args.seed)

    files = list_images(args.train_root)
    # 只允许 train 目录下的图进库（防止递归扫到 test/gt 造成泄露）
    files = [f for f in files if "/train/" in f or f.startswith("train/")]
    if not files:
        print("ERROR: no train images under", args.train_root)
        sys.exit(1)
    # 标定集：排序后最后 calib_frac 比例的图（不进库）
    n_calib_img = max(1, int(round(len(files) * args.calib_frac)))
    calib_files = set(files[-n_calib_img:])
    bank_files = [f for f in files if f not in calib_files]
    print(f"images: total={len(files)} bank={len(bank_files)} calib_imgs={n_calib_img}")

    ext = DinoExtractor(args.weights, layers=layers, long_edge=args.long_edge)
    model_name = os.path.basename(os.path.normpath(
        __import__("model").resolve_model_dir(args.weights)))
    print(f"model loaded dim={ext.dim} layers={layers} device={ext.device} ({model_name})")

    # 预估 token 总量 → 每 token 保留概率
    first_img_tokens = None
    est_tokens = len(bank_files) * 1369
    keep_p = min(1.0, args.bank_size / max(1, est_tokens))

    bank_chunks, calib_chunks = [], []
    n_bank_tok = 0
    t0 = time.time()
    for i, rel in enumerate(files):
        import cv2
        img = cv2.imread(os.path.join(args.train_root, rel), cv2.IMREAD_COLOR)
        if img is None:
            print("WARN: unreadable", rel)
            continue
        x, (gh, gw) = ext.preprocess(img)
        tok = ext.tokens(x)  # (1, N, D) fp16/fp32 on device
        tok = tok[0].cpu().numpy()
        if first_img_tokens is None:
            first_img_tokens = len(tok)
            est_tokens = len(bank_files) * first_img_tokens
            keep_p = min(1.0, args.bank_size / max(1, est_tokens))
            print(f"tokens/img={first_img_tokens} keep_p={keep_p:.4f} est_total={est_tokens}")
        if rel in calib_files:
            if sum(len(c) for c in calib_chunks) < args.calib_max:
                calib_chunks.append(tok.astype(np.float16))
        else:
            mask = rng.random(len(tok)) < keep_p
            sel = tok[mask]
            if len(sel):
                bank_chunks.append(sel)
                n_bank_tok += len(sel)
        if (i + 1) % 200 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"  [{i+1}/{len(files)}] {rate:.1f} img/s bank_tok={n_bank_tok}", flush=True)

    bank = np.concatenate(bank_chunks, axis=0).astype(np.float16)
    del bank_chunks
    rng.shuffle(bank)
    print(f"bank: {bank.shape} ({bank.nbytes/1e6:.0f} MB)")

    # 标定：预留图 token 对库的 kNN 距离 → 全局尺度
    calib = np.concatenate(calib_chunks, axis=0).astype(np.float32)[: args.calib_max]
    del calib_chunks
    import torch
    bt = torch.from_numpy(bank).to(ext.device)
    d = knn_dist(calib, bt, ext.device)
    scale = float(np.quantile(d, args.quantile))
    print(f"calib n={len(d)} dist mean={d.mean():.4f} p99={np.quantile(d,0.99):.4f} "
          f"p999={scale:.4f} max={d.max():.4f}")

    meta = {
        "version": "v1-baseline",
        "model": model_name,
        "layers": layers,
        "long_edge": args.long_edge,
        "patch": ext.patch,
        "dim": ext.dim,
        "scale": scale,
        "quantile": args.quantile,
        "blur_sigma": args.blur_sigma,
        "topk_frac": args.topk_frac,
        "n_bank": int(len(bank)),
        "n_calib": int(len(calib)),
        "n_train_images": len(files),
        "seed": args.seed,
    }
    np.save(os.path.join(args.out, "bank.npy"), bank)
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("saved to", args.out)

    if args.pack:
        import tarfile
        with tarfile.open(args.pack, "w") as tf:
            tf.add(os.path.join(args.out, "bank.npy"), arcname="bank.npy")
            tf.add(os.path.join(args.out, "meta.json"), arcname="meta.json")
        print("packed ->", args.pack)


if __name__ == "__main__":
    main()
