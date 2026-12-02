# -*- coding: utf-8 -*-
"""V2 训练：冻结 DINOv2 + V1 库 → 伪异常 → 类无关分割头。

用法:
  python train_head.py --train-root <数据根> --weights <模型根> --bank <V1库目录> \
      --out <输出目录> [--epochs 5] [--pos-thr 0.25]
输出: <out>/head.pt + <out>/meta.json（含 PCA、归一化统计），可被 infer_v2.py 加载。
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DinoExtractor, list_images  # noqa: E402
from pseudo import synthesize, mask_to_patch_labels  # noqa: E402
from head import Head, PCA, local_stats, focal_bce  # noqa: E402


def knn_dist_grid(tok, bank_t, gh, gw):
    """tok (N,D) on device → d_grid (1,1,gh,gw)。"""
    sim = tok.half() @ bank_t.T
    d = (1.0 - sim.max(dim=1).values.float()).reshape(1, 1, gh, gw)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--bank", required=True, help="V1 库目录（bank.npy + meta.json）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--n-pca", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--pos-thr", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张图（调试）")
    ap.add_argument("--no-train-filter", action="store_true",
                    help="不做 '/train/' 路径过滤（smoke 样例目录没有 train/ 子目录时用）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta_v1 = json.load(open(os.path.join(args.bank, "meta.json")))
    bank = np.load(os.path.join(args.bank, "bank.npy"))
    bank_t = torch.from_numpy(bank).to(device)
    scale = float(meta_v1["scale"])

    ext = DinoExtractor(args.weights, layers=meta_v1["layers"], long_edge=meta_v1["long_edge"], device=device)
    print(f"[init] dim={ext.dim} patch={ext.patch} long_edge={ext.long_edge} bank={bank.shape} scale={scale:.4f}")

    print("[pca] fitting on bank ...")
    pca = PCA.fit(bank, args.n_pca)
    pca_mean, pca_comps = pca.to_tensors(device)

    files = list_images(args.train_root)
    if not args.no_train_filter:
        files = [f for f in files if "/train/" in f.replace("\\", "/")]
    files = [f.replace("\\", "/") for f in files]
    if args.limit:
        files = files[: args.limit]
    print(f"[data] {len(files)} train images")
    if not files:
        print("ERROR: no train images found (use --no-train-filter for flat dirs)")
        sys.exit(1)

    head = Head(args.n_pca, 5, args.hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    total_params = sum(p.numel() for p in head.parameters())
    print(f"[head] params={total_params:,}")

    # 距离统计的归一化常数：用 scale 把 d 拉到 O(1)，让 LayerNorm 之前量级合理
    d_norm = scale * 4.0

    def build_feats(tok, d_grid):
        """tok (N,D) → (1,N,n_pca) ; d_grid (1,1,gh,gw) → (1,N,5)。全部除以尺度。"""
        gh, gw = d_grid.shape[-2:]
        p = PCA.apply(tok.unsqueeze(0), pca_mean, pca_comps)  # (1,N,n_pca)
        s = local_stats(d_grid / d_norm)  # (1,5,gh,gw)
        s = s.flatten(2).transpose(1, 2)   # (1,N,5)
        return torch.cat([p, s], dim=-1)

    # 预读所有图（BGR），合成时需要 donor
    print("[data] loading images into memory ...")
    imgs = []
    for f in files:
        im = cv2.imread(os.path.join(args.train_root, f), cv2.IMREAD_COLOR)
        if im is not None:
            imgs.append(im)
    print(f"[data] {len(imgs)} images resident")

    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        perm = rng.permutation(len(imgs))
        ep_loss, ep_n = 0.0, 0
        for i in perm:
            img = imgs[i]
            donor = imgs[rng.integers(0, len(imgs))]
            aug, mask = synthesize(img, rng, donor=donor)
            x, (gh, gw) = ext.preprocess(aug)
            with torch.no_grad():
                tok = ext.tokens(x)[0]
                d_grid = knn_dist_grid(tok, bank_t, gh, gw)
            labels = torch.from_numpy(mask_to_patch_labels(mask, gh, gw, args.pos_thr).astype(np.float32)).to(device)
            feats = build_feats(tok, d_grid)
            logits = head(feats)[0]
            loss = focal_bce(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            ep_n += 1
            step += 1
            if step % 200 == 0:
                pos = (labels == 1).sum().item()
                print(f"  ep{ep} step{step} loss={ep_loss/ep_n:.4f} last={loss.item():.4f} pos_patches={pos}/{gh*gw} {(step/(time.time()-t0)):.1f} it/s", flush=True)
        print(f"[epoch {ep}] loss={ep_loss/ep_n:.4f}  elapsed={time.time()-t0:.0f}s")

    # 保存
    torch.save(head.state_dict(), os.path.join(args.out, "head.pt"))
    meta = {
        "version": "v2-head",
        "base": meta_v1,
        "n_pca": args.n_pca, "hidden": args.hidden, "n_stat": 5,
        "d_norm": d_norm, "pos_thr": args.pos_thr,
        "epochs": args.epochs, "params": total_params,
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    np.savez(os.path.join(args.out, "pca.npz"), **pca.dump())
    print(f"[done] saved to {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
