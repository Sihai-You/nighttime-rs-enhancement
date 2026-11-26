#!/usr/bin/env python3
"""S2Looking 卫星域定性可视化：clean / 夜间退化 / 画质增强 / 检测增强 四联对比图。

用法：
  python s2looking_vis.py --n 3 --device 0 --out results/s2looking/vis
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from levir_change_baseline import UNet_EF, DARK, NOISE
from levir_enhance_change import Enhancer
from s2looking_baseline import S2LookingCD

CKPT_CD = "results/s2looking/baseline/best.pth"
CKPT_Q = "results/s2looking/enh_q/best.pth"
CKPT_T = "results/s2looking/enh_t/best.pth"


@torch.no_grad()
def to_pred(fc, x, device):
    return torch.sigmoid(fc(x.to(device))).cpu()


def degrade_tensor(x, seed):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(x.shape, generator=g)
    return (x * DARK + noise * NOISE).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/s2looking/vis")
    ap.add_argument("--change_frac", type=float, default=0.03)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    fc = UNet_EF().to(device)
    fc.load_state_dict(torch.load(CKPT_CD, map_location=device, weights_only=True))
    fc.eval()
    eq = Enhancer().to(device)
    eq.load_state_dict(torch.load(CKPT_Q, map_location=device, weights_only=True))
    eq.eval()
    et = Enhancer().to(device)
    et.load_state_dict(torch.load(CKPT_T, map_location=device, weights_only=True))
    et.eval()
    print("[vis] models loaded", flush=True)

    ds = S2LookingCD("test", mode="clean")
    picked = 0
    for i in range(len(ds)):
        x, l = ds[i]
        frac = l.mean().item()
        if frac < args.change_frac:
            continue
        x = x.unsqueeze(0)
        a, b = x[:, :3], x[:, 3:]
        da = degrade_tensor(a, seed=2000 + i)
        db = degrade_tensor(b, seed=2000 + i)
        ea_q = eq(da.to(device)).detach().cpu()
        eb_q = eq(db.to(device)).detach().cpu()
        ea_t = et(da.to(device)).detach().cpu()
        eb_t = et(db.to(device)).detach().cpu()

        pred_clean = to_pred(fc, torch.cat([a, b], 1), device)
        pred_low = to_pred(fc, torch.cat([da, db], 1), device)
        pred_q = to_pred(fc, torch.cat([ea_q, eb_q], 1), device)
        pred_t = to_pred(fc, torch.cat([ea_t, eb_t], 1), device)

        rows = [
            ("clean", a, b, pred_clean),
            ("night", da, db, pred_low),
            ("enh-Q", ea_q, eb_q, pred_q),
            ("enh-T", ea_t, eb_t, pred_t),
        ]

        fig, axes = plt.subplots(4, 4, figsize=(14, 14))
        for r, (rname, ra, rb, rpred) in enumerate(rows):
            for c, img in enumerate([ra, rb, l, rpred]):
                ax = axes[r, c]
                if c < 2:
                    im = img[0].permute(1, 2, 0).clamp(0, 1).numpy()
                    cmap = None
                else:
                    im = img.squeeze().numpy()
                    cmap = "jet"
                ax.imshow(im, cmap=cmap, vmin=0, vmax=1)
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(["A (t1)", "B (t2)", "GT change", "pred"][c], fontsize=11)
            axes[r, 0].set_ylabel(rname, fontsize=11)
        plt.tight_layout()
        out = os.path.join(args.out, f"sample_{i}.png")
        plt.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[vis] saved {out} (change_frac={frac:.3f})", flush=True)
        picked += 1
        if picked >= args.n:
            break
    print("[vis] done", flush=True)


if __name__ == "__main__":
    main()
