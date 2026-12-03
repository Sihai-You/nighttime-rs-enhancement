#!/usr/bin/env python3
"""跨退化鲁棒性热力图：F1 随 DARK×NOISE 网格变化（读取 opt2/degradation.json）。

为 LEVIR-CD 与 S2Looking 两域各画 3 张热力图（low / enhanced-Q / enhanced-T），
x 轴 = NOISE，y 轴 = DARK，单元格数值为 F1。

用法：
  python opt2_heatmap.py --json results/opt2/degradation.json --out results/opt2
"""
import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DARK_GRID = [0.2, 0.3, 0.5]
NOISE_GRID = [0.03, 0.06, 0.12]
CONDITIONS = [("low", "Night (low)"), ("enhanced_q", "Quality-Q"),
              ("enhanced_t", "Detection-T")]
DOMAIN_TITLE = {"levir": "LEVIR-CD (aerial)", "s2looking": "S2Looking (satellite)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/opt2/degradation.json")
    ap.add_argument("--out", default="results/opt2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = json.load(open(args.json))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for di, domain in enumerate(["levir", "s2looking"]):
        dom = data[domain]
        for ci, (key, title) in enumerate(CONDITIONS):
            mat = np.zeros((len(DARK_GRID), len(NOISE_GRID)))
            for ri, dark in enumerate(DARK_GRID):
                for ci2, noise in enumerate(NOISE_GRID):
                    mat[ri, ci2] = dom[f"d{dark}_n{noise}"][key]["f1"]
            ax = axes[di, ci]
            im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(NOISE_GRID)))
            ax.set_xticklabels([f"{n:.2f}" for n in NOISE_GRID])
            ax.set_yticks(range(len(DARK_GRID)))
            ax.set_yticklabels([f"{d:.2f}" for d in DARK_GRID])
            ax.set_xlabel("NOISE ($\\sigma$)")
            ax.set_ylabel("DARK factor")
            for ri in range(len(DARK_GRID)):
                for ci2 in range(len(NOISE_GRID)):
                    ax.text(ci2, ri, f"{mat[ri, ci2]:.3f}", ha="center",
                            va="center", fontsize=9,
                            color="white" if mat[ri, ci2] < 0.5 else "black")
            ax.set_title(f"{DOMAIN_TITLE[domain]} — {title}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle("F1 across degradation grid (DARK × NOISE)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(args.out, "degradation_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
