# -*- coding: utf-8 -*-
"""生成 results/compare.md：原始 V1 vs V1+log 逐类对比。"""
import csv, os, sys
sys.stdout.reconfigure(encoding="utf-8")
R = os.path.dirname(os.path.abspath(__file__))
M = ["pixel_f1", "pixel_ap", "image_f1", "image_ap", "pixel_aupro"]
W = {"pixel_f1": 13, "pixel_ap": 13, "image_f1": 9, "image_ap": 9, "pixel_aupro": 6}
comp = lambda d: sum(W[k] * d[k] for k in M) / 50


def load(n):
    return {r["class"]: {k: float(r[k]) for k in M}
            for r in csv.DictReader(open(f"{R}/{n}.csv", encoding="utf-8"))
            if all(r.get(k) for k in M) and r["class"] not in ("MEAN", "COMPOSITE")}


a, b = load("v1_original"), load("log_s4_30")
out = ["# 逐类对比：原始 V1 vs V1 + log", "",
       "综合分 = (13·PF1 + 13·PAP + 9·IF1 + 9·IAP + 6·AUPRO) / 50", "",
       "| 类 | 原始 V1 | V1 + log | Δ | PF1 Δ |", "|---|---|---|---|---|"]
rows = sorted(a, key=lambda c: comp(b[c]) - comp(a[c]), reverse=True)
for c in rows:
    pf = b[c]["pixel_f1"] - a[c]["pixel_f1"]
    out.append(f"| {c} | {comp(a[c]):.3f} | {comp(b[c]):.3f} | {comp(b[c]) - comp(a[c]):+.3f} | {pf:+.3f} |")
ups = sum(1 for c in rows if comp(b[c]) > comp(a[c]))
out.append(f"\n**{ups}/{len(rows)} 类提升**。cloth3 在原始 V1 中因官方 GPU AUPRO 边界 bug 未计入（29 类），log 版本已修复为 30 类。")
open(f"{R}/compare.md", "w", encoding="utf-8").write("\n".join(out))
print("written", len(rows), "rows")
