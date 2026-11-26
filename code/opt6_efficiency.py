#!/usr/bin/env python3
"""优化实验⑥：效率对比 —— 参数量 / FLOPs / 推理时间。

对比：Enhancer(U-Net, base=32, 本文) / DCE(Zero-DCE) / FC-EF(变化检测器)。
输入：增强网络 3×256×256，FC-EF 6×256×256。

用法：
  python opt6_efficiency.py --device 0 --out results/opt6
"""
import os, sys, json, argparse, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levir_change_baseline import UNet_EF
from levir_enhance_change import Enhancer
import w3_vedai_benchmark as W


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def profile(model, x, device, iters=50):
    from thop import profile as thop_profile
    macs, params = thop_profile(model, inputs=(x,), verbose=False)
    model.eval()
    with torch.no_grad():
        for _ in range(10):  # warmup
            model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / iters * 1000.0  # ms
    return {"params_M": round(params / 1e6, 3),
            "MACs_G": round(macs / 1e9, 3),
            "GFLOPs": round(macs * 2 / 1e9, 3),
            "latency_ms": round(dt, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/opt6")
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    models = {
        "Enhancer (Ours, U-Net base32)": (Enhancer().to(device), torch.randn(1, 3, 256, 256, device=device)),
        "Zero-DCE (DCE-Net)": (W.DCE().to(device), torch.randn(1, 3, 256, 256, device=device)),
        "FC-EF (change detector)": (UNet_EF().to(device), torch.randn(1, 6, 256, 256, device=device)),
    }
    results = {}
    for name, (m, x) in models.items():
        r = profile(m, x, device)
        results[name] = r
        print(f"[{name}] {r}", flush=True)

    with open(os.path.join(args.out, "efficiency.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "efficiency.json"), flush=True)


if __name__ == "__main__":
    main()
