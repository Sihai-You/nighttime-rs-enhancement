#!/usr/bin/env python3
"""SDGSAT-1 真实夜间变化检测基准：FC-EF baseline + DARE 任务导向增强。

SDGSAT-1 Night-CDP 是真实夜间灯光影像（A/B 本身即夜间微光，无白天参照）。
本脚本验证：在真实夜间 CD 上，检测导向增强（DARE）能否提升冻结 FC-EF 的 F1。

两个阶段：
  1) train-fc-ef   ：在 SDGSAT train 上训练 FC-EF，得真实夜间 CD baseline（raw）
  2) train-dare    ：冻结 FC-EF，任务损失驱动 Retinex 增强器，增强 A/B 再喂 FC-EF

DARE 增强器无白天参照，正则改为「弱恒等」（增强图贴近原图）+ 照度 TV 平滑，
主项仍是冻结 FC-EF 的 BCE+Dice 变化检测损失。

用法：
  python sdgsat_change_dare.py --stage fc-ef --device 0 --out results/sdgsat/fc_ef
  python sdgsat_change_dare.py --stage dare  --device 0 --out results/sdgsat/dare
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from levir_change_baseline import UNet_EF, criterion, evaluate, DoubleConv

DATA = "/data/lowlight_research/nighttime_remote_sensing/data/sdgsat_night_cd"


# ---------------- 数据 ----------------
def _load_rgb(p):
    return np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(p).convert("RGB"),
                      dtype=np.float32) / 255.0


def _load_label(p):
    g = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(p).convert("L"),
                   dtype=np.float32)
    return (g > 127).astype(np.float32)


class SDGSATCD(Dataset):
    """A/B 均为真实夜间灯光 RGB 图，label 为灯光差异变化（0/1）。"""

    def __init__(self, split, limit=None, aug=False):
        self.split = split
        self.aug = aug
        self.base = os.path.join(DATA, split)
        self.names = sorted(os.listdir(os.path.join(self.base, "A")))
        assert self.names == sorted(os.listdir(os.path.join(self.base, "B"))), "A/B mismatch"
        assert self.names == sorted(os.listdir(os.path.join(self.base, "label"))), "label mismatch"
        if limit:
            self.names = self.names[:limit]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a = _load_rgb(os.path.join(self.base, "A", n))
        b = _load_rgb(os.path.join(self.base, "B", n))
        l = _load_label(os.path.join(self.base, "label", n))
        if self.aug:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                a, b, l = a[::-1], b[::-1], l[::-1]
            if rng.random() < 0.5:
                a, b, l = a[:, ::-1], b[:, ::-1], l[:, ::-1]
        a = np.ascontiguousarray(a.transpose(2, 0, 1))
        b = np.ascontiguousarray(b.transpose(2, 0, 1))
        x = torch.cat([torch.from_numpy(a), torch.from_numpy(b)], 0)  # 6xHxW
        return x, torch.from_numpy(np.ascontiguousarray(l)).unsqueeze(0)


# ---------------- DARE 增强器（复用 Retinex） ----------------
class IllumNet(nn.Module):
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
    def __init__(self, base=32):
        super().__init__()
        self.l_net = IllumNet(base)
        self.gamma_raw = nn.Parameter(torch.tensor(0.0))
        self.eps = 1e-6

    def gamma(self):
        return torch.sigmoid(self.gamma_raw)

    def forward(self, x):
        L = self.l_net(x)
        g = self.gamma()
        Lg = torch.pow(L + self.eps, g)
        out = (x / (Lg + self.eps)).clamp(0, 1)
        return out, L


def tv_loss(x):
    dh = x[:, :, 1:, :] - x[:, :, :-1, :]
    dw = x[:, :, :, 1:] - x[:, :, :, :-1]
    return dh.abs().mean() + dw.abs().mean()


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
        pred = (torch.sigmoid(fc_ef(torch.cat([ea, eb], 1))) > 0.5).float().cpu()
        l = l.cpu()
        tp += (pred * l).sum().item()
        fp += (pred * (1 - l)).sum().item()
        fn += ((1 - pred) * l).sum().item()
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec + 1e-9), 4),
            "iou": round(tp / (tp + fp + fn + 1e-9), 4)}


# ---------------- 阶段 1：训练 FC-EF ----------------
def train_fc_ef(args, device):
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "best.pth")
    model = UNet_EF().to(device)
    print(f"[sdgsat-fcef] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    train_dl = DataLoader(SDGSATCD("train", limit=args.limit, aug=True),
                          batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(SDGSATCD("val"), batch_size=args.batch,
                        num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        for x, l in train_dl:
            x, l = x.to(device), l.to(device)
            opt.zero_grad()
            loss = criterion(model(x), l)
            loss.backward()
            opt.step()
            run += loss.item()
        sched.step()
        vm = evaluate(model, val_dl, device)
        print(f"[sdgsat-fcef] ep {ep}/{args.epochs} loss={run/len(train_dl):.4f} "
              f"val_f1={vm['f1']:.4f} val_iou={vm['iou']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if vm["f1"] >= best:
            best = vm["f1"]
            torch.save(model.state_dict(), ckpt)
            print(f"[sdgsat-fcef]   new best f1={best:.4f}", flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    results = {"val_best_f1": best}
    for split in ["val", "test"]:
        dl = DataLoader(SDGSATCD(split), batch_size=args.batch, num_workers=args.workers)
        m = evaluate(model, dl, device)
        results[f"{split}_raw"] = m
        print(f"[sdgsat-fcef] {split}/raw: {m}", flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


# ---------------- 阶段 2：训练 DARE ----------------
def train_dare(args, device):
    os.makedirs(args.out, exist_ok=True)
    fc_ckpt = args.fc_ckpt
    fc_ef = UNet_EF().to(device)
    fc_ef.load_state_dict(torch.load(fc_ckpt, map_location=device, weights_only=True))
    fc_ef.eval()
    for p in fc_ef.parameters():
        p.requires_grad_(False)
    print(f"[sdgsat-dare] FC-EF loaded (frozen) from {fc_ckpt}", flush=True)

    enhancer = RetinexEnhancer().to(device)
    print(f"[sdgsat-dare] enhancer params={sum(p.numel() for p in enhancer.parameters())/1e6:.3f}M", flush=True)

    train_dl = DataLoader(SDGSATCD("train", limit=args.limit, aug=True),
                          batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    opt = torch.optim.Adam(enhancer.parameters(), lr=args.lr, weight_decay=1e-4)

    for ep in range(1, args.epochs + 1):
        enhancer.train()
        t0 = time.time()
        run = 0.0
        for x, l in train_dl:
            x, l = x.to(device), l.to(device)
            a, b = x[:, :3], x[:, 3:]
            ea, La = enhancer(a)
            eb, Lb = enhancer(b)
            # 任务损失（主项）+ 弱恒等（贴近原图，防崩坏）+ 照度 TV
            task = criterion(fc_ef(torch.cat([ea, eb], 1)), l)
            ident = args.lam * (F.l1_loss(ea, a) + F.l1_loss(eb, b))
            tv = args.lam_tv * (tv_loss(La) + tv_loss(Lb))
            loss = task + ident + tv
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        print(f"[sdgsat-dare] ep {ep}/{args.epochs} loss={run/len(train_dl):.5f} "
              f"gamma={enhancer.gamma().item():.3f} ({time.time()-t0:.1f}s)", flush=True)

    torch.save(enhancer.state_dict(), os.path.join(args.out, "best.pth"))
    results = {"lam": args.lam, "lam_tv": args.lam_tv, "gamma": enhancer.gamma().item()}
    for split in ["val", "test"]:
        dl = DataLoader(SDGSATCD(split), batch_size=args.batch, num_workers=args.workers)
        results[f"{split}_raw"] = evaluate(fc_ef, dl, device)
        print(f"[sdgsat-dare] {split}/raw: {results[f'{split}_raw']}", flush=True)
        results[f"{split}_enhanced"] = evaluate_enhanced(fc_ef, enhancer, dl, device)
        print(f"[sdgsat-dare] {split}/enhanced: {results[f'{split}_enhanced']}", flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["fc-ef", "dare"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.05, help="弱恒等正则权重")
    ap.add_argument("--lam-tv", type=float, default=0.01, help="照度 TV 权重")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/sdgsat")
    ap.add_argument("--fc-ckpt", type=str, default="", help="dare 阶段冻结的 FC-EF ckpt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[sdgsat] stage={args.stage} device={device} out={args.out}", flush=True)

    if args.stage == "fc-ef":
        train_fc_ef(args, device)
    else:
        train_dare(args, device)


if __name__ == "__main__":
    main()
