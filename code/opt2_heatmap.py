#!/usr/bin/env python3
"""跨退化鲁棒性热力图：F1 随 DARK×NOISE 网格变化（读取 opt2/degradation.json）。

x 轴 = NOISE，y 轴 = DARK，单元格数值为 F1。全宽版（table*，约 7in）放大字号。
"""
import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'DejaVu Sans'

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
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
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
            ax.set_xticklabels([f"{n:.2f}" for n in NOISE_GRID], fontsize=11)
            ax.set_yticks(range(len(DARK_GRID)))
            ax.set_yticklabels([f"{d:.2f}" for d in DARK_GRID], fontsize=11)
            ax.set_xlabel("NOISE ($\\sigma$)", fontsize=11)
            ax.set_ylabel("DARK factor", fontsize=11)
            for ri in range(len(DARK_GRID)):
                for ci2 in range(len(NOISE_GRID)):
                    ax.text(ci2, ri, f"{mat[ri, ci2]:.3f}", ha="center",
                            va="center", fontsize=11, fontweight='bold',
                            color="white" if mat[ri, ci2] < 0.5 else "black")
            ax.set_title(f"{DOMAIN_TITLE[domain]} — {title}", fontsize=12)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=10)
    plt.suptitle("F1 across degradation grid (DARK × NOISE)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(args.out, "degradation_heatmap.png")
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    # 同步到论文目录
    plt.savefig("/workspace/nighttime-rs-enhancement/tex_en/figures/fig3_heatmap.png",
                dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
