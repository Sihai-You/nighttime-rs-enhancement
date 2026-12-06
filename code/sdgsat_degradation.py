#!/usr/bin/env python3
"""SDGSAT-1 真实夜间灯光纹理上的合成退化协议（与 LEVIR 主表同构）。

在真实夜间灯光图 I_c 上施加合成暗化 I_n = 0.3*I_c + N(0,0.06)，语义一致、只变光照域，
测 DARE 的「纹理泛化」：在真实夜间灯光纹理上，画质导向(Q) vs 检测导向(T) 是否仍成立。

四列评测：clean / night(暗化) / Q(画质导向增强) / T(检测导向增强=DARE)。

用法：
  python sdgsat_degradation.py --stage fc-ef  --device 0
  python sdgsat_degradation.py --stage q       --device 0 --fc-ckpt <fc_ef best>
  python sdgsat_degradation.py --stage t       --device 0 --fc-ckpt <fc_ef best>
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


def _load_rgb(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def _load_label(p):
    from PIL import Image
    g = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
    return (g > 127).astype(np.float32)


def degrade(x, rng=None):
    """x: (3,H,W) float [0,1] -> 0.3*x + N(0,0.06)"""
    rng = rng or np.random.default_rng()
    n = rng.normal(0, 0.06, x.shape).astype(np.float32)
    return np.clip(0.3 * x + n, 0, 1)


class SDGSAT(Dataset):
    """返回 clean A/B (6ch) + degraded A/B (6ch) + label，语义=灯光变化。"""

    def __init__(self, split, aug=False, limit=None):
        self.split = split
        self.aug = aug
        self.base = os.path.join(DATA, split)
        self.names = sorted(os.listdir(os.path.join(self.base, "A")))
        if limit:
            self.names = self.names[:limit]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a = _load_rgb(os.path.join(self.base, "A", n))
        b = _load_rgb(os.path.join(self.base, "B", n))
        l = _load_label(os.path.join(self.base, "label", n))
        rng = np.random.default_rng()
        an, bn = degrade(a, rng), degrade(b, rng)
        if self.aug:
            if rng.random() < 0.5:
                a, b, an, bn, l = a[::-1], b[::-1], an[::-1], bn[::-1], l[::-1]
            if rng.random() < 0.5:
                a, b, an, bn, l = a[:, ::-1], b[:, ::-1], an[:, ::-1], bn[:, ::-1], l[:, ::-1]
        to = lambda x: torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        clean = torch.cat([to(a), to(b)], 0)
        night = torch.cat([to(an), to(bn)], 0)
        lab = torch.from_numpy(np.ascontiguousarray(l)).unsqueeze(0)
        return clean, night, lab


# ---- Retinex 增强器（Q/T 共用结构，仅损失不同）----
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
        y = self.c1(torch.cat([self.u1(x4), x3], 1))
        y = self.c2(torch.cat([self.u2(y), x2], 1))
        y = self.c3(torch.cat([self.u3(y), x1], 1))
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
        Lg = torch.pow(L + self.eps, self.gamma())
        return (x / (Lg + self.eps)).clamp(0, 1), L


def tv_loss(x):
    dh = x[:, :, 1:, :] - x[:, :, :-1, :]
    dw = x[:, :, :, 1:] - x[:, :, :, :-1]
    return dh.abs().mean() + dw.abs().mean()


@torch.no_grad()
def eval_enh(fc_ef, enh, loader, device, mode):
    """mode: 'clean'|'night'|'q'|'t'"""
    fc_ef.eval()
    if enh is not None:
        enh.eval()
    tp = fp = fn = 0
    for clean, night, l in loader:
        clean, night = clean.to(device), night.to(device)
        if mode == "clean":
            x = clean
        elif mode == "night":
            x = night
        else:
            a, b = night[:, :3], night[:, 3:]
            ea = enh(a)[0]
            eb = enh(b)[0]
            x = torch.cat([ea, eb], 1)
        pred = (torch.sigmoid(fc_ef(x)) > 0.5).float().cpu()
        l = l.cpu()
        tp += (pred * l).sum().item()
        fp += (pred * (1 - l)).sum().item()
        fn += ((1 - pred) * l).sum().item()
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec + 1e-9), 4),
            "iou": round(tp / (tp + fp + fn + 1e-9), 4)}


def train_fc_ef(args, device):
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "best.pth")
    model = UNet_EF().to(device)
    train_dl = DataLoader(SDGSAT("train", aug=True, limit=args.limit),
                          batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(SDGSAT("val"), batch_size=args.batch, num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = -1
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0
        t0 = time.time()
        for clean, night, l in train_dl:
            clean, l = clean.to(device), l.to(device)
            opt.zero_grad()
            loss = criterion(model(clean), l)
            loss.backward()
            opt.step()
            run += loss.item()
        sched.step()
        vm = eval_enh(model, None, val_dl, device, "clean")
        print(f"[sdgsat-deg][fcef] ep {ep}/{args.epochs} loss={run/len(train_dl):.4f} "
              f"val_f1={vm['f1']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if vm["f1"] >= best:
            best = vm["f1"]
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    results = {"val_best_f1": best}
    for split in ["val", "test"]:
        dl = DataLoader(SDGSAT(split), batch_size=args.batch, num_workers=args.workers)
        results[f"{split}_clean"] = eval_enh(model, None, dl, device, "clean")
        results[f"{split}_night"] = eval_enh(model, None, dl, device, "night")
        print(f"[sdgsat-deg][fcef] {split} clean={results[f'{split}_clean']} "
              f"night={results[f'{split}_night']}", flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", args.out, flush=True)


def train_enh(args, device, mode):
    os.makedirs(args.out, exist_ok=True)
    fc_ef = UNet_EF().to(device)
    fc_ef.load_state_dict(torch.load(args.fc_ckpt, map_location=device, weights_only=True))
    fc_ef.eval()
    for p in fc_ef.parameters():
        p.requires_grad_(False)
    enh = RetinexEnhancer().to(device)
    train_dl = DataLoader(SDGSAT("train", aug=True, limit=args.limit),
                          batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    opt = torch.optim.Adam(enh.parameters(), lr=args.lr, weight_decay=1e-4)
    for ep in range(1, args.epochs + 1):
        enh.train()
        run = 0
        t0 = time.time()
        for clean, night, l in train_dl:
            clean, night, l = clean.to(device), night.to(device), l.to(device)
            a, b = night[:, :3], night[:, 3:]
            ca, cb = clean[:, :3], clean[:, 3:]
            ea, La = enh(a)
            eb, Lb = enh(b)
            if mode == "q":
                loss = F.l1_loss(ea, ca) + F.l1_loss(eb, cb) + args.lam_tv * (tv_loss(La) + tv_loss(Lb))
            else:  # t / DARE
                task = criterion(fc_ef(torch.cat([ea, eb], 1)), l)
                ident = args.lam * (F.l1_loss(ea, a) + F.l1_loss(eb, b))
                tv = args.lam_tv * (tv_loss(La) + tv_loss(Lb))
                loss = task + ident + tv
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        print(f"[sdgsat-deg][{mode}] ep {ep}/{args.epochs} loss={run/len(train_dl):.5f} "
              f"gamma={enh.gamma().item():.3f} ({time.time()-t0:.1f}s)", flush=True)
    torch.save(enh.state_dict(), os.path.join(args.out, "best.pth"))
    results = {"mode": mode, "gamma": enh.gamma().item()}
    for split in ["val", "test"]:
        dl = DataLoader(SDGSAT(split), batch_size=args.batch, num_workers=args.workers)
        for m in ["clean", "night", "q", "t"]:
            results[f"{split}_{m}"] = eval_enh(fc_ef, enh, dl, device, m)
        print(f"[sdgsat-deg][{mode}] {split}: " +
              " ".join(f"{m}={results[f'{split}_{m}']['f1']}" for m in ["clean", "night", "q", "t"]), flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", args.out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["fc-ef", "q", "t"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--lam-tv", type=float, default=0.01)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--fc-ckpt", type=str, default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    if not args.out:
        args.out = f"results/sdgsat_deg/{args.stage}"
    print(f"[sdgsat-deg] stage={args.stage} device={device} out={args.out}", flush=True)
    if args.stage == "fc-ef":
        train_fc_ef(args, device)
    else:
        train_enh(args, device, args.stage)


if __name__ == "__main__":
    main()
