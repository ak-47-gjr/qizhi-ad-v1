# -*- coding: utf-8 -*-
"""V3 推理：kNN 距离 + 重建残差 A/B + 双解码器分歧 → 四条线索的 raw 图。

用法:
  python infer_v3.py --bank <V1库> --decoders <RD目录> --weights <模型根> --dataset-root <根> --out raw_v3
输出: <out>/<cls>/raw/test/*.npz，每个文件含 knn / res_a / res_b / dis 四张 gh×gw fp32 图 + top 分数。
之后用 fuse_v3.py 在 CPU 上做融合消融（不用再过模型）。
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DinoExtractor  # noqa: E402
from infer import load_bank  # noqa: E402
from rd import ConvDecoder, MLPDecoder, cos_residual  # noqa: E402


class V3Predictor:
    def __init__(self, bank_path, dec_path, weights_root="", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bank_np, self.meta = load_bank(bank_path)
        self.bank = torch.from_numpy(bank_np).to(self.device)
        dm = json.load(open(os.path.join(dec_path, "meta.json")))
        self.dm = dm
        model_root = weights_root or os.path.dirname(self.meta.get("model", ""))
        self.ext = DinoExtractor(model_root, layers=self.meta["layers"], long_edge=self.meta["long_edge"], device=self.device)
        self.dec_a = ConvDecoder(dm["dim"], dm["bottleneck"]).to(self.device).eval()
        self.dec_b = MLPDecoder(dm["dim"], dm["bottleneck"]).to(self.device).eval()
        sd = torch.load(os.path.join(dec_path, "decoders.pt"), map_location=self.device)
        self.dec_a.load_state_dict(sd["dec_a"])
        self.dec_b.load_state_dict(sd["dec_b"])
        self.scale = float(self.meta["scale"])
        self.topk_frac = float(self.meta.get("topk_frac", 0.01))

    @torch.no_grad()
    def cues(self, img_bgr):
        """→ dict(knn, res_a, res_b, dis: gh×gw fp32 numpy; top_knn, top_a, top_b: float)。"""
        x, (gh, gw) = self.ext.preprocess(img_bgr)
        tok = self.ext.tokens(x)  # (1,N,D)
        sim = tok.half() @ self.bank.T  # (1, N, Nb)
        knn = (1.0 - sim.max(dim=-1).values.float())[0].reshape(gh, gw).cpu().numpy()
        out_a, out_b = self.dec_a(tok.float(), gh, gw), self.dec_b(tok.float(), gh, gw)
        r_a = cos_residual(tok, out_a)[0].reshape(gh, gw).cpu().numpy()
        r_b = cos_residual(tok, out_b)[0].reshape(gh, gw).cpu().numpy()
        dis = np.abs(r_a - r_b)
        k = max(1, int(round(gh * gw * self.topk_frac)))
        tops = {n: float(np.sort(v.ravel())[::-1][:k].mean()) for n, v in
                [("knn", knn), ("a", r_a), ("b", r_b), ("dis", dis)]}
        return {"knn": knn, "res_a": r_a, "res_b": r_b, "dis": dis,
                "top_knn": tops["knn"], "top_a": tops["a"], "top_b": tops["b"], "top_dis": tops["dis"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--decoders", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    pred = V3Predictor(args.bank, args.decoders, args.weights, args.device)
    root = args.dataset_root
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "test")))
    for cls in classes:
        tdir = os.path.join(root, cls, "test")
        names = sorted(f for f in os.listdir(tdir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        odir = os.path.join(args.out, cls, "raw", "test")
        os.makedirs(odir, exist_ok=True)
        meta, t0 = {}, time.time()
        for fn in names:
            img = cv2.imread(os.path.join(tdir, fn), cv2.IMREAD_COLOR)
            c = pred.cues(img)
            np.savez(os.path.join(odir, fn.rsplit(".", 1)[0] + ".npz"),
                     **{k: v for k, v in c.items() if np.ndim(v) == 2})
            meta[f"test/{fn}"] = {k: v for k, v in c.items() if np.isscalar(v)}
            meta[f"test/{fn}"]["hw"] = [int(img.shape[0]), int(img.shape[1])]
        json.dump(meta, open(os.path.join(args.out, cls, "raw", "meta.json"), "w"))
        print(f"[{cls}] {len(names)} imgs in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
