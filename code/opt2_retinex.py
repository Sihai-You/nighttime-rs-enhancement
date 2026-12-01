#!/usr/bin/env python3
"""P3：Retinex-T 跨退化鲁棒性 —— DARK×NOISE 网格重评（对比 U-Net-T）。

使用已训练的 Retinex-T（训练点 d=0.3/n=0.06）在分布外退化强度上重评，
验证物理先验是否比黑盒 U-Net 更鲁棒。结果与 opt2（U-Net）对比。

用法：python opt2_retinex.py --device 1 --out results/opt2_retinex
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.utils.data import DataLoader

import levir_change_baseline as LCB
from levir_change_baseline import UNet_EF, LEVIRCD, evaluate
from retinex_enhance_change import RetinexEnhancer, evaluate_enhanced

CKPT = "/data/lowlight_research/nighttime_remote_sensing/results/levir_change/baseline/best.pth"
RETINEX_CKPT = "/data/lowlight_research/nighttime_remote_sensing/results/retinex/t_seed0/best.pth"

DARK_GRID = [0.2, 0.3, 0.5]
NOISE_GRID = [0.03, 0.06, 0.12]


def set_degrade(dark, noise):
    LCB.DARK = dark
    LCB.NOISE = noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, default="results/opt2_retinex")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"[opt2-retinex] device={device}", flush=True)

    fc = UNet_EF().to(device)
    fc.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)

    enh = RetinexEnhancer().to(device)
    enh.load_state_dict(torch.load(RETINEX_CKPT, map_location=device, weights_only=True))
    enh.eval()
    print(f"[opt2-retinex] Retinex-T loaded gamma={enh.gamma().item():.3f}", flush=True)

    results = {}
    for dark in DARK_GRID:
        for noise in NOISE_GRID:
            set_degrade(dark, noise)
            key = f"d{dark}_n{noise}"
            dl_low = DataLoader(LEVIRCD("test", mode="low"),
                                batch_size=args.batch, num_workers=args.workers)
            results[key] = {
                "low": evaluate(fc, dl_low, device),
                "enhanced_t": evaluate_enhanced(fc, enh, dl_low, device),
            }
            print(f"[opt2-retinex] {key}: low={results[key]['low']['f1']} "
                  f"enhT={results[key]['enhanced_t']['f1']}", flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


if __name__ == "__main__":
    main()
