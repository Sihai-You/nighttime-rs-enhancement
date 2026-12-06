#!/usr/bin/env python3
"""从 opt5 的 *_mechanism.json 重绘 t-SNE 图（放大字号，供论文使用）。

用法：
  python opt5_tsne_plot.py --levir results/opt5/levir_mechanism.json \
      --s2 results/opt5/s2looking_mechanism.json --out ../../tex_en/figures
"""
import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'DejaVu Sans'

COLORS = {"clean": "#2ca02c", "low": "#d62728", "enh_q": "#ff7f0e", "enh_t": "#1f77b4"}
LABELS = {"clean": "clean (day)", "low": "night", "enh_q": "quality (Q)",
          "enh_t": "detection (T)"}
DOMAIN = {"levir": "LEVIR-CD (aerial)", "s2looking": "S2Looking (satellite)"}


def plot_one(json_path, out_png, domain):
    d = json.load(open(json_path))
    pts = {lab: np.array([[p["x"], p["y"]] for p in d["tsne"] if p["label"] == lab])
           for lab in COLORS}

    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    for lab in ["clean", "low", "enh_q", "enh_t"]:
        ax.scatter(pts[lab][:, 0], pts[lab][:, 1], s=18, c=COLORS[lab],
                   label=LABELS[lab], alpha=0.75, edgecolors='none')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=11, loc='best', markerscale=1.2, framealpha=0.9)
    ax.set_title(f"{DOMAIN[domain]}: detector-feature t-SNE", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[done]", out_png, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levir", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plot_one(args.levir, os.path.join(args.out, "fig4_tsne_levir.png"), "levir")
    plot_one(args.s2, os.path.join(args.out, "fig4_tsne_s2.png"), "s2looking")


if __name__ == "__main__":
    main()
