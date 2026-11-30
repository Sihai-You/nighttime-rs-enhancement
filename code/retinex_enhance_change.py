#!/usr/bin/env python3
"""可学习 Retinex 增强 → 变化检测恢复（设计1：传统方法 + 可学习模块）。

Retinex 分解：I = R · L（反射率 × 照度）。夜间退化本质是照度下降，故用可学习网络
估计照度 L，并任务驱动地恢复反射率：

    I_enh = I / (L^γ + ε)，γ∈(0,1) 为可学习增强强度（由下游检测损失驱动）

相比黑盒 U-Net 增强器，本方案引入物理先验：
  1) 反射一致性（I_enh 与 clean 的 L1 重建，λ）
  2) 照度平滑（L 的 TV 正则，λ_tv）

两种范式：
  q: 画质导向（仅 L1 重建 + TV）
  t: 检测导向 DGE（冻结 FC-EF 反传变化检测损失 + 温和 L1 + TV）

用法：
  python retinex_enhance_change.py --paradigm q --device 0 --out results/retinex/q
  python retinex_enhance_change.py --paradigm t --device 1 --out results/retinex/t
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from levir_change_baseline import (
    UNet_EF, LEVIRCD, evaluate, criterion, DoubleConv, DARK, NOISE,
)

CKPT = "/data/lowlight_research/nighttime_remote_sensing/results/levir_change/baseline/best.pth"


class IllumNet(nn.Module):
    """3 -> 1 照度估计：轻量 U-Net，输出 [0,1] 平滑照度图。"""

    def __init__(self, base=32):
        super().__init__()
        self.inc = DoubleConv(3, base)
        self.d1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2))
        self.d2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 2, base * 4))
        self.d3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 4, base * 8))
        self.u1 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.c1 = DoubleConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.c2 = DoubleConv(base * 4, base * 2)
        self.u3 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.c3 = DoubleConv(base * 2, base)
        self.outc = nn.Sequential(nn.Conv2d(base, 1, 1), nn.Sigmoid())

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        y = self.u1(x4)
        y = self.c1(torch.cat([y, x3], 1))
        y = self.u2(y)
        y = self.c2(torch.cat([y, x2], 1))
        y = self.u3(y)
        y = self.c3(torch.cat([y, x1], 1))
        return self.outc(y)


class RetinexEnhancer(nn.Module):
    """可学习 Retinex 增强器：估计照度 L + 任务驱动 γ 增强。"""

    def __init__(self, base=32, learnable_gamma=True):
        super().__init__()
        self.l_net = IllumNet(base)
        self.learnable_gamma = learnable_gamma
        if learnable_gamma:
            # γ：可学习标量（logit 参数化 → sigmoid 映射到 (0,1)，初始 0.5）
            self.gamma_raw = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("gamma_raw", torch.tensor(0.0))  # γ 固定 0.5
        self.eps = 1e-6

    def gamma(self):
        return torch.sigmoid(self.gamma_raw)

    def forward(self, x):
        L = self.l_net(x)
        g = self.gamma()
        Lg = torch.pow(L + self.eps, g)
        out = (x / (Lg + self.eps)).clamp(0, 1)
        return out, L


def degrade_tensor(x):
    return (x * DARK + torch.randn_like(x) * NOISE).clamp(0, 1)


def tv_loss(x):
    dh = x[:, :, 1:, :] - x[:, :, :-1, :]
    dw = x[:, :, :, 1:] - x[:, :, :, :-1]
    return (dh.abs().mean() + dw.abs().mean())


@torch.no_grad()
def evaluate_enhanced(fc_ef, enhancer, loader, device):
    fc_ef.eval()
    enhancer.eval()
    tp = fp = fn = 0
    for x, l in loader:
        x = x.to(device)
        a, b = x[:, :3], x[:, 3:]
        ea = enhancer(a)[0]
        eb = enhancer(b)[0]
        logit = fc_ef(torch.cat([ea, eb], 1))
        pred = (torch.sigmoid(logit) > 0.5).float().cpu()
        l = l.cpu()
        tp += (pred * l).sum().item()
        fp += (pred * (1 - l)).sum().item()
        fn += ((1 - pred) * l).sum().item()
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "iou": round(iou, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paradigm", required=True, choices=["q", "t"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--lam-tv", type=float, default=0.01)
    ap.add_argument("--gamma-fixed", action="store_true",
                    help="固定 γ=0.5（消融：可学习 γ vs 固定 γ）")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/retinex")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"[retinex {args.paradigm}] device={device} out={args.out}", flush=True)

    fc_ef = UNet_EF().to(device)
    fc_ef.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    fc_ef.eval()
    for p in fc_ef.parameters():
        p.requires_grad_(False)
    print(f"[retinex {args.paradigm}] FC-EF loaded (frozen)", flush=True)

    enhancer = RetinexEnhancer(learnable_gamma=not args.gamma_fixed).to(device)
    n = sum(p.numel() for p in enhancer.parameters())
    print(f"[retinex {args.paradigm}] RetinexEnhancer params={n/1e6:.3f}M "
          f"(gamma={'learnable' if not args.gamma_fixed else 'fixed'})", flush=True)

    train_ds = LEVIRCD("train", mode="clean", aug=True, limit=args.limit)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    opt = torch.optim.Adam(enhancer.parameters(), lr=args.lr, weight_decay=1e-4)

    for ep in range(1, args.epochs + 1):
        enhancer.train()
        t0 = time.time()
        run_loss = 0.0
        for x, l in train_dl:
            x = x.to(device)
            l = l.to(device)
            a, b = x[:, :3], x[:, 3:]
            da = degrade_tensor(a)
            db = degrade_tensor(b)
            ea, La = enhancer(da)
            eb, Lb = enhancer(db)
            reg = args.lam * (F.l1_loss(ea, a) + F.l1_loss(eb, b))
            reg_tv = args.lam_tv * (tv_loss(La) + tv_loss(Lb))
            if args.paradigm == "q":
                loss = F.l1_loss(ea, a) + F.l1_loss(eb, b) + reg_tv
            else:
                logit = fc_ef(torch.cat([ea, eb], 1))
                loss = criterion(logit, l) + reg + reg_tv
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item()
        g = enhancer.gamma().item()
        print(f"[retinex {args.paradigm}] ep {ep}/{args.epochs} "
              f"loss={run_loss/len(train_dl):.5f} gamma={g:.3f} "
              f"({time.time()-t0:.1f}s)", flush=True)

    torch.save(enhancer.state_dict(), os.path.join(args.out, "best.pth"))

    results = {"paradigm": args.paradigm, "epochs": args.epochs,
               "lam": args.lam, "lam_tv": args.lam_tv,
               "gamma": enhancer.gamma().item()}
    for split in ["test"]:
        dl_clean = DataLoader(LEVIRCD(split, mode="clean"),
                              batch_size=args.batch, num_workers=args.workers)
        results["clean"] = evaluate(fc_ef, dl_clean, device)
        print(f"[eval {args.paradigm}] clean: {results['clean']}", flush=True)

        dl_low = DataLoader(LEVIRCD(split, mode="low"),
                            batch_size=args.batch, num_workers=args.workers)
        results["low"] = evaluate(fc_ef, dl_low, device)
        print(f"[eval {args.paradigm}] low: {results['low']}", flush=True)

        results["enhanced"] = evaluate_enhanced(fc_ef, enhancer, dl_low, device)
        print(f"[eval {args.paradigm}] enhanced: {results['enhanced']}", flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


if __name__ == "__main__":
    main()
