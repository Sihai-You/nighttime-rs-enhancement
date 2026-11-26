#!/usr/bin/env python3
"""优化实验⑤补充：失败案例分析 —— 检测导向增强仍无法恢复的样本。

对 LEVIR-CD test 中有变化的样本，逐样本计算 clean F1 / low F1 / enhanced-T F1，
按 clean_F1 - enhanced_F1（恢复缺口）从大到小排序，保存最差的 K 个四联可视化。

用法：
  python opt5_fail.py --k 4 --device 0 --out results/opt5/fail
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from levir_change_baseline import UNet_EF, LEVIRCD, DARK, NOISE
from levir_enhance_change import Enhancer, CKPT

CKPT_CD = "results/levir_change/baseline/best.pth"
CKPT_T = "results/levir_change/enh_t/best.pth"


def degrade_tensor(x, seed):
    g = torch.Generator().manual_seed(seed)
    return (x * DARK + torch.randn(x.shape, generator=g) * NOISE).clamp(0, 1)


def per_sample_f1(pred, gt):
    pred = (pred > 0.5).float()
    tp = (pred * gt).sum().item()
    fp = (pred * (1 - gt)).sum().item()
    fn = ((1 - pred) * gt).sum().item()
    return tp / (tp + fp + fn + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/opt5/fail")
    ap.add_argument("--min_frac", type=float, default=0.02)
    ap.add_argument("--min_clean_f1", type=float, default=0.5)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    fc = UNet_EF().to(device)
    fc.load_state_dict(torch.load(CKPT_CD, map_location=device, weights_only=True))
    fc.eval()
    et = Enhancer().to(device)
    et.load_state_dict(torch.load(CKPT_T, map_location=device, weights_only=True))
    et.eval()

    ds = LEVIRCD("test", mode="clean")
    rows = []
    for i in range(len(ds)):
        x, l = ds[i]
        frac = l.mean().item()
        if frac < args.min_frac:
            continue
        x = x.unsqueeze(0)
        a, b = x[:, :3], x[:, 3:]
        da = degrade_tensor(a, seed=1000 + i)
        db = degrade_tensor(b, seed=1000 + i)
        ea = et(da.to(device)).detach().cpu()
        eb = et(db.to(device)).detach().cpu()
        with torch.no_grad():
            pc = torch.sigmoid(fc(x.to(device))).cpu()
            pl = torch.sigmoid(fc(torch.cat([da, db], 1).to(device))).cpu()
            pt = torch.sigmoid(fc(torch.cat([ea, eb], 1).to(device))).cpu()
        f1c = per_sample_f1(pc, l)
        f1l = per_sample_f1(pl, l)
        f1t = per_sample_f1(pt, l)
        if f1c < args.min_clean_f1:
            continue
        rows.append({"i": i, "f1c": f1c, "f1l": f1l, "f1t": f1t,
                     "gap": f1c - f1t})
        if len(rows) > 5000:
            break

    rows.sort(key=lambda r: -r["gap"])
    picked = rows[:args.k]
    print("[fail] worst recovery-gap samples:", flush=True)
    for r in picked:
        print(f"  idx={r['i']} clean_f1={r['f1c']:.3f} low_f1={r['f1l']:.3f} "
              f"enhT_f1={r['f1t']:.3f} gap={r['gap']:.3f}", flush=True)

    # 可视化最差样本
    for r in picked:
        i = r["i"]
        x, l = ds[i]
        x = x.unsqueeze(0)
        a, b = x[:, :3], x[:, 3:]
        da = degrade_tensor(a, seed=1000 + i)
        db = degrade_tensor(b, seed=1000 + i)
        ea = et(da.to(device)).detach().cpu()
        eb = et(db.to(device)).detach().cpu()
        with torch.no_grad():
            pc = torch.sigmoid(fc(x.to(device))).cpu()
            pl = torch.sigmoid(fc(torch.cat([da, db], 1).to(device))).cpu()
            pt = torch.sigmoid(fc(torch.cat([ea, eb], 1).to(device))).cpu()

        fig, axes = plt.subplots(4, 4, figsize=(14, 14))
        for rr, (rname, ra, rb, rpred) in enumerate([
                ("clean", a, b, pc), ("night", da, db, pl),
                ("enh-T", ea, eb, pt), ("GT", l, l, l)]):
            for c, img in enumerate([ra, rb, l, rpred]):
                ax = axes[rr, c]
                if c < 2:
                    im = img[0].permute(1, 2, 0).clamp(0, 1).numpy()
                    cmap = None
                else:
                    im = img.squeeze().numpy()
                    cmap = "jet"
                ax.imshow(im, cmap=cmap, vmin=0, vmax=1)
                ax.set_xticks([]); ax.set_yticks([])
                if rr == 0:
                    ax.set_title(["A (t1)", "B (t2)", "GT change", "pred"][c], fontsize=11)
            axes[rr, 0].set_ylabel(rname, fontsize=11)
        plt.suptitle(f"idx={i} clean_f1={r['f1c']:.3f} enhT_f1={r['f1t']:.3f}", fontsize=12)
        plt.tight_layout()
        out = os.path.join(args.out, f"fail_{i}.png")
        plt.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[fail] saved {out}", flush=True)

    import json
    with open(os.path.join(args.out, "fail_cases.json"), "w") as f:
        json.dump(picked, f, indent=2, ensure_ascii=False)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
