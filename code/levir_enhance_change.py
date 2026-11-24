#!/usr/bin/env python3
"""增强 → 变化检测恢复：在 LEVIR-CD 上训练增强器，验证「夜间退化→增强→变化检测」恢复。

两种增强范式：
  q: 画质导向（L1 重建，退化为输入、clean 为 GT）
  t: 检测导向 DGE（冻结 FC-EF 反传变化检测损失 + 温和 L1 先验）

用法：
  python levir_enhance_change.py --paradigm q --device 0 --out results/levir_change/enh_q
  python levir_enhance_change.py --paradigm t --device 1 --out results/levir_change/enh_t
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from levir_change_baseline import (
    UNet_EF, LEVIRCD, evaluate, criterion, DoubleConv, DARK, NOISE,
)

CKPT = "/data/lowlight_research/nighttime_remote_sensing/results/levir_change/baseline/best.pth"


class Enhancer(nn.Module):
    """3->3 轻量 U-Net 增强器。"""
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
        self.outc = nn.Sequential(nn.Conv2d(base, 3, 1), nn.Sigmoid())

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


def degrade_tensor(x):
    return (x * DARK + torch.randn_like(x) * NOISE).clamp(0, 1)


@torch.no_grad()
def evaluate_enhanced(fc_ef, enhancer, loader, device):
    fc_ef.eval()
    enhancer.eval()
    tp = fp = fn = 0
    for x, l in loader:
        x = x.to(device)  # 6ch degraded
        a, b = x[:, :3], x[:, 3:]
        ea = enhancer(a)
        eb = enhancer(b)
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
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/levir_change/enh")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"[enh {args.paradigm}] device={device} out={args.out}", flush=True)

    fc_ef = UNet_EF().to(device)
    fc_ef.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    fc_ef.eval()
    for p in fc_ef.parameters():
        p.requires_grad_(False)
    print(f"[enh {args.paradigm}] FC-EF loaded (frozen)", flush=True)

    enhancer = Enhancer().to(device)
    n = sum(p.numel() for p in enhancer.parameters())
    print(f"[enh {args.paradigm}] Enhancer params={n/1e6:.2f}M", flush=True)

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
            ea = enhancer(da)
            eb = enhancer(db)
            if args.paradigm == "q":
                loss = F.l1_loss(ea, a) + F.l1_loss(eb, b)
            else:
                logit = fc_ef(torch.cat([ea, eb], 1))
                loss = criterion(logit, l) + args.lam * (F.l1_loss(ea, a) + F.l1_loss(eb, b))
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item()
        print(f"[enh {args.paradigm}] ep {ep}/{args.epochs} "
              f"loss={run_loss/len(train_dl):.5f} ({time.time()-t0:.1f}s)", flush=True)

    torch.save(enhancer.state_dict(), os.path.join(args.out, "best.pth"))

    results = {"paradigm": args.paradigm, "epochs": args.epochs, "lam": args.lam}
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
