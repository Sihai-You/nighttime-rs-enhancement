#!/usr/bin/env python3
"""优化实验⑤：机制分析 —— 域距离(FID/MMD)、t-SNE、失败案例。

用冻结 FC-EF 变化检测器的瓶颈特征（bottleneck 全局平均池化，512 维）作为域表征，
量化 clean / low / enhanced(Q) / enhanced(T) 四组特征分布之间的距离：
  - FID（Fréchet 距离，特征高斯拟合）
  - MMD（RBF 核，median heuristic）
并输出 t-SNE 2D 坐标 + 可视化图，以及增强失败的定性样本。

用法：
  python opt5_mechanism.py --domain levir --device 0 --maxn 500 --out results/opt5
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levir_change_baseline import UNet_EF, LEVIRCD, evaluate
from levir_enhance_change import Enhancer, evaluate_enhanced, CKPT as LEVIR_CKPT
from s2looking_baseline import S2LookingCD
from s2looking_enhance import CKPT as S2_CKPT


@torch.no_grad()
def extract_feats(fc, loader, device, enhancer=None):
    feats = []
    def hook(m, i, o):
        feats.append(o.detach().cpu().flatten(2).mean(-1))  # [B, C]
    h = fc.down4.register_forward_hook(hook)
    fc.eval()
    for x, _ in loader:
        x = x.to(device)
        if enhancer is not None:
            a, b = x[:, :3], x[:, 3:]
            x = torch.cat([enhancer(a), enhancer(b)], 1)
        fc(x)
    h.remove()
    return torch.cat(feats, 0).numpy()  # [N, C]


def mmd_rbf(X, Y):
    X = X.astype(np.float64); Y = Y.astype(np.float64)
    dxy = ((X[:, None] - Y[None, :]) ** 2).sum(-1)
    dxx = ((X[:, None] - X[None, :]) ** 2).sum(-1)
    dyy = ((Y[:, None] - Y[None, :]) ** 2).sum(-1)
    sigma2 = np.median(dxy) + 1e-12
    Kxy = np.exp(-dxy / (2 * sigma2))
    Kxx = np.exp(-dxx / (2 * sigma2))
    Kyy = np.exp(-dyy / (2 * sigma2))
    return Kxx.mean() + Kyy.mean() - 2 * Kxy.mean()


def frechet(mu1, S1, mu2, S2):
    from scipy.linalg import sqrtm
    diff = mu1 - mu2
    covmean = sqrtm(S1 @ S2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(S1 + S2 - 2 * covmean))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="levir", choices=["levir", "s2looking"])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--maxn", type=int, default=500)
    ap.add_argument("--out", type=str, default="results/opt5")
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    fc_ckpt = LEVIR_CKPT if args.domain == "levir" else S2_CKPT
    enh_dir = "results/levir_change" if args.domain == "levir" else "results/s2looking"
    CleanDS = LEVIRCD if args.domain == "levir" else S2LookingCD
    fc = UNet_EF().to(device)
    fc.load_state_dict(torch.load(fc_ckpt, map_location=device, weights_only=True))
    fc.eval()

    def build_loader(ds):
        return DataLoader(ds, batch_size=args.batch, num_workers=4)

    low_ds = CleanDS("test", mode="low")
    # 限制样本数
    low_ds.names = low_ds.names[:args.maxn]
    clean_ds = CleanDS("test", mode="clean")
    clean_ds.names = clean_ds.names[:args.maxn]

    feats = {}
    feats["clean"] = extract_feats(fc, build_loader(clean_ds), device)
    feats["low"] = extract_feats(fc, build_loader(low_ds), device)
    for par in ["q", "t"]:
        en = Enhancer().to(device)
        en.load_state_dict(torch.load(os.path.join(enh_dir, f"enh_{par}", "best.pth"),
                                      map_location=device, weights_only=True))
        en.eval()
        feats[f"enh_{par}"] = extract_feats(fc, build_loader(low_ds), device, enhancer=en)

    # 特征降维（PCA 32 维）用于 FID；MMD 用全维特征
    allf = np.concatenate([feats[k] for k in ["clean", "low", "enh_q", "enh_t"]], 0)
    mu_all = allf.mean(0)
    _, _, Vt = np.linalg.svd(allf - mu_all, full_matrices=False)
    n_comp = 32
    P = Vt[:n_comp].T
    red = {k: (feats[k] - mu_all) @ P for k in feats}

    # FID / MMD
    dist = {}
    for cond in ["low", "enh_q", "enh_t"]:
        a, b = red["clean"], red[cond]
        mu_c, S_c = a.mean(0), np.cov(a.T) + 1e-4 * np.eye(n_comp)
        mu_x, S_x = b.mean(0), np.cov(b.T) + 1e-4 * np.eye(n_comp)
        fid = frechet(mu_c, S_c, mu_x, S_x)
        dist[cond] = {
            "FID": round(fid, 4),
            "MMD": round(float(mmd_rbf(feats["clean"], feats[cond])), 6),
        }
        print(f"[{args.domain}] clean vs {cond}: FID={dist[cond]['FID']} MMD={dist[cond]['MMD']}", flush=True)

    # t-SNE 2D
    from sklearn.manifold import TSNE
    allf = np.concatenate([feats["clean"], feats["low"], feats["enh_q"], feats["enh_t"]], 0)
    labels = (["clean"] * len(feats["clean"]) + ["low"] * len(feats["low"])
              + ["enh_q"] * len(feats["enh_q"]) + ["enh_t"] * len(feats["enh_t"]))
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                random_state=0).fit_transform(allf)
    tsne_out = [{"x": float(p[0]), "y": float(p[1]), "label": l} for p, l in zip(tsne, labels)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"clean": "#2ca02c", "low": "#d62728", "enh_q": "#ff7f0e", "enh_t": "#1f77b4"}
    fig, ax = plt.subplots(figsize=(7, 6))
    for lab in ["clean", "low", "enh_q", "enh_t"]:
        pts = np.array([[p["x"], p["y"]] for p in tsne_out if p["label"] == lab])
        ax.scatter(pts[:, 0], pts[:, 1], s=8, c=colors[lab], label=lab, alpha=0.7)
    ax.legend()
    ax.set_title(f"{args.domain}: detector-feature t-SNE")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, f"{args.domain}_tsne.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(args.out, f"{args.domain}_mechanism.json"), "w") as f:
        json.dump({"domain": args.domain, "n": args.maxn, "distance": dist,
                   "tsne": tsne_out}, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, f"{args.domain}_mechanism.json"), flush=True)


if __name__ == "__main__":
    main()
