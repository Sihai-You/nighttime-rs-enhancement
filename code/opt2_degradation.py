#!/usr/bin/env python3
"""优化实验②：退化鲁棒性 —— 在 DARK×NOISE 多组退化强度下重评增强收益。

对已训练好的 FC-EF 变化检测器 + 增强器（Q/T），在 LEVIR-CD 与 S2Looking 两域上，
扫描 DARK∈{0.2,0.3,0.5} × NOISE∈{0.03,0.06,0.12}，输出 low / enhanced(Q) / enhanced(T) F1。

用法：
  python opt2_degradation.py --device 0 --out results/opt2
"""
import os, sys, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import levir_change_baseline as LCB
from levir_change_baseline import UNet_EF, LEVIRCD, evaluate
from levir_enhance_change import Enhancer, evaluate_enhanced, CKPT as LEVIR_CKPT
from s2looking_baseline import S2LookingCD
from s2looking_enhance import CKPT as S2_CKPT

DARK_GRID = [0.2, 0.3, 0.5]
NOISE_GRID = [0.03, 0.06, 0.12]


def set_degrade(dark, noise):
    LCB.DARK = dark
    LCB.NOISE = noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, default="results/opt2")
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    allres = {}
    for domain in ["levir", "s2looking"]:
        fc_ckpt = LEVIR_CKPT if domain == "levir" else S2_CKPT
        enh_dir = ("results/levir_change" if domain == "levir" else "results/s2looking")
        CleanDS = LEVIRCD if domain == "levir" else S2LookingCD
        fc = UNet_EF().to(device)
        fc.load_state_dict(torch.load(fc_ckpt, map_location=device, weights_only=True))
        fc.eval()

        enhancers = {}
        for par in ["q", "t"]:
            en = Enhancer().to(device)
            en.load_state_dict(torch.load(os.path.join(enh_dir, f"enh_{par}", "best.pth"),
                                          map_location=device, weights_only=True))
            en.eval()
            enhancers[par] = en

        domain_res = {}
        for dark in DARK_GRID:
            for noise in NOISE_GRID:
                set_degrade(dark, noise)
                dl_clean = DataLoader(CleanDS("test", mode="clean"),
                                      batch_size=args.batch, num_workers=4)
                dl_low = DataLoader(CleanDS("test", mode="low"),
                                    batch_size=args.batch, num_workers=4)
                r = {
                    "clean": evaluate(fc, dl_clean, device),
                    "low": evaluate(fc, dl_low, device),
                    "enhanced_q": evaluate_enhanced(fc, enhancers["q"], dl_low, device),
                    "enhanced_t": evaluate_enhanced(fc, enhancers["t"], dl_low, device),
                }
                key = f"d{dark}_n{noise}"
                domain_res[key] = r
                print(f"[{domain}] {key}: low={r['low']['f1']} "
                      f"Q={r['enhanced_q']['f1']} T={r['enhanced_t']['f1']}", flush=True)
        allres[domain] = domain_res

    with open(os.path.join(args.out, "degradation.json"), "w") as f:
        json.dump(allres, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "degradation.json"), flush=True)


if __name__ == "__main__":
    main()
