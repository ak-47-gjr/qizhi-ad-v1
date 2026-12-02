# -*- coding: utf-8 -*-
"""V2 推理：V1 库 kNN + 分割头 → 概率图。输出格式与 V1 完全一致（pred.json + pred_maps）。

用法:
  python infer_v2.py --bank <V1库目录> --head <V2头目录> --weights <模型根> \
      --dataset-root <数据根> --out <输出根>
  python infer_v2.py ... --images <平铺目录> --out <输出根>   # 平台模式
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DinoExtractor  # noqa: E402
from infer import load_bank  # noqa: E402
from head import Head, local_stats  # noqa: E402


class V2Predictor:
    def __init__(self, bank_path, head_path, weights_root="", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bank_np, self.meta = load_bank(bank_path)
        self.bank = torch.from_numpy(bank_np).to(self.device)
        hm = json.load(open(os.path.join(head_path, "meta.json")))
        self.hm = hm
        self.ext = DinoExtractor(weights_root or os.path.dirname(self.meta.get("model", "")),
                                 layers=self.meta["layers"], long_edge=self.meta["long_edge"], device=self.device)
        self.head = Head(hm["n_pca"], hm["n_stat"], hm["hidden"]).to(self.device)
        self.head.load_state_dict(torch.load(os.path.join(head_path, "head.pt"), map_location=self.device))
        self.head.eval()
        pz = np.load(os.path.join(head_path, "pca.npz"))
        self.pca_mean = torch.from_numpy(pz["pca_mean"]).to(self.device)
        self.pca_comps = torch.from_numpy(pz["pca_components"]).to(self.device)
        self.d_norm = float(hm["d_norm"])
        self.scale = float(self.meta["scale"])
        self.blur_sigma = float(self.meta.get("blur_sigma", 4.0))
        self.topk_frac = float(self.meta.get("topk_frac", 0.01))

    @torch.no_grad()
    def raw_map(self, img_bgr):
        """→ (prob_grid gh×gw fp32, d_grid gh×gw, (gh,gw))，均为 patch 分辩率。"""
        x, (gh, gw) = self.ext.preprocess(img_bgr)
        tok = self.ext.tokens(x)[0]
        sim = tok.half() @ self.bank.T
        d = (1.0 - sim.max(dim=1).values.float()).reshape(1, 1, gh, gw)
        p = (tok.unsqueeze(0).float() - self.pca_mean) @ self.pca_comps.T
        s = local_stats(d / self.d_norm).flatten(2).transpose(1, 2)
        logits = self.head(torch.cat([p, s], dim=-1))[0]
        return torch.sigmoid(logits).reshape(gh, gw).cpu().numpy(), d[0, 0].cpu().numpy(), (gh, gw)

    def predict(self, img_bgr, mode="head", blend=0.5):
        """→ (amap fp16 长边512, image_score, (gh,gw))。
        mode=head: 分割头概率图；mode=blend: 概率图与 V1 log 距离图加权；mode=v1: 纯 V1（对照）。"""
        h, w = img_bgr.shape[:2]
        s512 = 512.0 / max(h, w)
        th, tw = max(1, int(round(h * s512))), max(1, int(round(w * s512)))
        prob, d, (gh, gw) = self.raw_map(img_bgr)
        # V1 分支（log 后处理，当前最优）：先 log，再 resize 到 512，再 blur —— 与 infer.py 的 post 模式一致
        k = max(1, int(round(gh * gw * self.topk_frac)))
        top = float(np.sort(d.ravel())[::-1][:k].mean())
        denom = np.log1p(40.0)
        logd = np.log1p(d / self.scale * 10.0) / denom
        logd = cv2.resize(logd.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        logd = cv2.GaussianBlur(logd, (0, 0), self.blur_sigma)
        # 头分支：同样先 resize 再 blur
        probs = cv2.resize(prob.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        probs = cv2.GaussianBlur(probs, (0, 0), self.blur_sigma)
        if mode == "v1":
            amap, score = logd, np.clip(np.log1p(top / self.scale * 10.0) / denom, 0, 1)
        elif mode == "head":
            amap, score = probs, float(np.sort(prob.ravel())[::-1][:k].mean())
        else:  # blend
            amap = blend * probs + (1 - blend) * logd
            score = blend * float(np.sort(prob.ravel())[::-1][:k].mean()) + \
                (1 - blend) * float(np.clip(np.log1p(top / self.scale * 10.0) / denom, 0, 1))
        amap = np.clip(amap, 0.0, 1.0).astype(np.float16)
        return amap, float(np.clip(score, 0.0, 1.0)), (gh, gw)


def run_eval_mode(args, pred):
    root = args.dataset_root
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "test")))
    for cls in classes:
        tdir = os.path.join(root, cls, "test")
        names = sorted(f for f in os.listdir(tdir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        odir = os.path.join(args.out, cls)
        mdir = os.path.join(odir, "pred_maps", "test")
        os.makedirs(mdir, exist_ok=True)
        predj = {}
        t0 = time.time()
        for i, fn in enumerate(names):
            img = cv2.imread(os.path.join(tdir, fn), cv2.IMREAD_COLOR)
            amap, score, _ = pred.predict(img, args.mode, args.blend)
            np.save(os.path.join(mdir, fn.rsplit(".", 1)[0] + ".npy"), amap)
            predj[f"test/{fn}"] = {"anomaly_score": score, "anomaly_map": f"pred_maps/test/{fn.rsplit('.', 1)[0]}.npy"}
        with open(os.path.join(odir, "pred.json"), "w") as f:
            json.dump(predj, f)
        print(f"[{cls}] done {len(names)} imgs in {time.time()-t0:.0f}s", flush=True)


def run_platform_mode(args, pred):
    mdir = os.path.join(args.out, "pred_maps", "test")
    os.makedirs(mdir, exist_ok=True)
    names = sorted(f for f in os.listdir(args.images) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    predj = {}
    for fn in names:
        img = cv2.imread(os.path.join(args.images, fn), cv2.IMREAD_COLOR)
        amap, score, _ = pred.predict(img, args.mode, args.blend)
        np.save(os.path.join(mdir, fn.rsplit(".", 1)[0] + ".npy"), amap)
        predj[f"test/{fn}"] = {"anomaly_score": score, "anomaly_map": f"pred_maps/test/{fn.rsplit('.', 1)[0]}.npy"}
    with open(os.path.join(args.out, "pred.json"), "w") as f:
        json.dump(predj, f)
    print(f"platform-mode: {len(names)} imgs -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--dataset-root", default="")
    ap.add_argument("--images", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="head", choices=["head", "blend", "v1"])
    ap.add_argument("--blend", type=float, default=0.5)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    pred = V2Predictor(args.bank, args.head, args.weights, args.device)
    if args.dataset_root:
        run_eval_mode(args, pred)
    elif args.images:
        run_platform_mode(args, pred)
    else:
        print("need --dataset-root or --images")
        sys.exit(1)


if __name__ == "__main__":
    main()
