#!/usr/bin/env python3
"""补充效率测量：RetinexEnhancer(IllumNet) + ResEnh(检测增强器)。合并进 efficiency.json。"""
import os, sys, json, argparse, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retinex_enhance_change import RetinexEnhancer, IllumNet
from w3_vedai_benchmark import ResEnh


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def profile_flops(model, x):
    from thop import profile
    macs, _ = profile(model, inputs=(x,), verbose=False)
    return round(macs * 2 / 1e9, 3)  # GFLOPs


def profile_latency(fn, x, iters=100):
    for _ in range(10):
        fn(x)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn(x)
    torch.cuda.synchronize()
    return round((time.time() - t0) / iters * 1000, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/opt6")
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    retinex = RetinexEnhancer().to(device)
    illum = retinex.l_net
    resenh = ResEnh().to(device)

    x256 = torch.randn(1, 3, 256, 256, device=device)
    x640 = torch.randn(1, 3, 640, 640, device=device)

    results = {}
    results["RetinexEnhancer (IllumNet base32)"] = {
        "params_M": round(count_params(retinex) / 1e6, 3),
        "GFLOPs@256": profile_flops(illum, x256),
        "latency_ms@256": profile_latency(lambda x: retinex(x), x256),
    }
    results["ResEnh (detection)"] = {
        "params_M": round(count_params(resenh) / 1e6, 3),
        "GFLOPs@256": profile_flops(resenh, x256),
        "GFLOPs@640": profile_flops(resenh, x640),
        "latency_ms@256": profile_latency(lambda x: resenh(x), x256),
        "latency_ms@640": profile_latency(lambda x: resenh(x), x640),
    }

    path = os.path.join(args.out, "efficiency.json")
    existing = {}
    if os.path.exists(path):
        existing = json.load(open(path))
    existing.update(results)
    json.dump(existing, open(path, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("[done]", path)


if __name__ == "__main__":
    main()
