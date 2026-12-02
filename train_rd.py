# -*- coding: utf-8 -*-
"""训练反蒸馏双解码器：冻结 DINOv2 teacher → 学生 A (Conv) / B (MLP) 重建 token。

用法:
  python train_rd.py --train-root <数据根> --weights <模型根> --out <输出目录> [--epochs 3]
输出: <out>/decoders.pt + meta.json

每个 step：原图 (标签全 0) 与 合成异常图 (标签 = 伪异常掩膜) 各过一次 teacher，
学生重建；loss = MSE(正常) + hinge(伪异常残差 ≥ margin) + 一致性锚点(正常残差 → 0)。
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DinoExtractor, list_images  # noqa: E402
from pseudo import synthesize, mask_to_patch_labels  # noqa: E402
from rd import ConvDecoder, MLPDecoder, rd_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="6,12")
    ap.add_argument("--long-edge", type=int, default=518)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bottleneck", type=int, default=256)
    ap.add_argument("--margin", type=float, default=0.5, help="伪异常区域残差下界")
    ap.add_argument("--lam", type=float, default=1.0, help="hinge 权重")
    ap.add_argument("--mu", type=float, default=0.1, help="一致性锚点权重")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-train-filter", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    layers = [int(x) for x in args.layers.split(",")]
    ext = DinoExtractor(args.weights, layers=layers, long_edge=args.long_edge, device=device)
    print(f"[init] dim={ext.dim} layers={layers} long_edge={args.long_edge} device={device}")

    files = list_images(args.train_root)
    if not args.no_train_filter:
        files = [f for f in files if "/train/" in f.replace("\\", "/")]
    files = [f.replace("\\", "/") for f in files]
    if args.limit:
        files = files[: args.limit]
    if not files:
        print("ERROR: no train images (use --no-train-filter for flat dirs)")
        sys.exit(1)

    print(f"[data] loading {len(files)} images ...")
    imgs = []
    for f in files:
        im = cv2.imread(os.path.join(args.train_root, f), cv2.IMREAD_COLOR)
        if im is not None:
            imgs.append(im)
    print(f"[data] {len(imgs)} resident")

    dec_a = ConvDecoder(ext.dim, args.bottleneck).to(device)
    dec_b = MLPDecoder(ext.dim, args.bottleneck).to(device)
    n_par = sum(p.numel() for p in list(dec_a.parameters()) + list(dec_b.parameters()))
    print(f"[decoders] A={sum(p.numel() for p in dec_a.parameters()):,} B={sum(p.numel() for p in dec_b.parameters()):,} total={n_par:,}")
    opt = torch.optim.AdamW(list(dec_a.parameters()) + list(dec_b.parameters()), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(imgs))

    t0, step = time.time(), 0
    stats = {"mse": [], "hinge": [], "r_normal": [], "r_pseudo": []}
    for ep in range(args.epochs):
        perm = rng.permutation(len(imgs))
        for i in perm:
            img = imgs[i]
            donor = imgs[rng.integers(0, len(imgs))]
            aug, mask = synthesize(img, rng, donor=donor)

            # 合成异常图过 teacher；标签 = 伪异常 patch 掩膜
            x, (gh, gw) = ext.preprocess(aug)
            with torch.no_grad():
                t = ext.tokens(x).float()  # (1,N,D) 已 L2 归一化；训练用 fp32
            lab_np = mask_to_patch_labels(mask, gh, gw, 0.25)
            labels = torch.from_numpy(lab_np.astype(np.float32)).to(device).unsqueeze(0)

            out_a, out_b = dec_a(t, gh, gw), dec_b(t, gh, gw)
            l_a, r_a = rd_loss(out_a, t, labels, args.margin, args.lam, args.mu)
            l_b, r_b = rd_loss(out_b, t, labels, args.margin, args.lam, args.mu)
            # 双解码器分歧正则：正常区域两者残差应一致（分歧只在异常处出现）
            dis = (r_a - r_b).abs()
            normal = labels == 0
            l_dis = dis[normal].mean() if normal.any() else out_a.sum() * 0.0
            loss = l_a + l_b + 0.5 * l_dis
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1

            with torch.no_grad():
                nrm, pse = labels == 0, labels == 1
                stats["mse"].append(((out_a[nrm].float() - t[nrm].float()) ** 2).mean().item())
                if pse.any():
                    stats["r_pseudo"].append(r_a[pse].mean().item())
                if nrm.any():
                    stats["r_normal"].append(r_a[nrm].mean().item())
            if step % 200 == 0:
                m = {k: (np.mean(v[-200:]) if v else float("nan")) for k, v in stats.items()}
                print(f"  ep{ep} step{step} mse={m['mse']:.4f} r_normal={m['r_normal']:.3f} "
                      f"r_pseudo={m['r_pseudo']:.3f} gap={m['r_pseudo']-m['r_normal']:+.3f} "
                      f"{step/(time.time()-t0):.1f} it/s", flush=True)
        print(f"[epoch {ep}] elapsed={time.time()-t0:.0f}s")

    torch.save({"dec_a": dec_a.state_dict(), "dec_b": dec_b.state_dict()}, os.path.join(args.out, "decoders.pt"))
    json.dump({
        "version": "v3-rd", "layers": layers, "long_edge": args.long_edge, "dim": ext.dim,
        "bottleneck": args.bottleneck, "margin": args.margin, "lam": args.lam, "mu": args.mu,
        "epochs": args.epochs, "params": n_par,
        "final": {k: float(np.mean(v[-500:])) for k, v in stats.items() if v},
    }, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"[done] saved to {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
