#!/usr/bin/env python3
"""LEVIR-CD 变化检测基线：FC-EF（早融合 U-Net）

实验设计（方向11「低光增强 → 变化检测」下游验证）：
  1) 在 clean（白天）LEVIR-CD train 上训练变化检测器
  2) 在 clean test 上评估 -> 上界
  3) 对 test 做白天->夜间退化合成（x0.30 + sigma0.06），评估 -> 下界（夜间域差）
  4) （后续）对夜间退化图做增强，评估恢复 -> 本脚本暂不涉及

指标：变化像素级 Precision / Recall / F1 / IoU（sigmoid 阈值 0.5，微平均）

用法：
  python levir_change_baseline.py --epochs 30 --device 0 --out results/levir_change/baseline
  python levir_change_baseline.py --limit 200 --epochs 1 --device 0 --out results/levir_change/smoke
"""
import os, sys, json, time, argparse
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

DATA = "/data/lowlight_research/nighttime_remote_sensing/data/levir"
DARK, NOISE = 0.30, 0.06


# ---------------- 模型 ----------------
class DoubleConv(nn.Module):
    def __init__(self, inc, outc):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inc, outc, 3, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),
            nn.Conv2d(outc, outc, 3, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet_EF(nn.Module):
    """FC-EF：A|B 6 通道 concat -> U-Net -> 1 通道变化 logit。base=64 约 8.6M 参数。"""

    def __init__(self, in_ch=6, base=64):
        super().__init__()
        self.inc = DoubleConv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 4, base * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 8, base * 8))
        self.up1 = nn.ConvTranspose2d(base * 8, base * 8, 2, stride=2)
        self.conv1 = DoubleConv(base * 16, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 4, 2, stride=2)
        self.conv2 = DoubleConv(base * 8, base * 2)
        self.up3 = nn.ConvTranspose2d(base * 2, base * 2, 2, stride=2)
        self.conv3 = DoubleConv(base * 4, base)
        self.up4 = nn.ConvTranspose2d(base, base, 2, stride=2)
        self.conv4 = DoubleConv(base * 2, base)
        self.outc = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        y = self.up1(x5)
        y = self.conv1(torch.cat([y, x4], 1))
        y = self.up2(y)
        y = self.conv2(torch.cat([y, x3], 1))
        y = self.up3(y)
        y = self.conv3(torch.cat([y, x2], 1))
        y = self.up4(y)
        y = self.conv4(torch.cat([y, x1], 1))
        return self.outc(y)


# ---------------- 数据 ----------------
def _load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def _load_label(p):
    # LEVIR-CD label: 0/255, 255 为变化
    g = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
    return (g > 127).astype(np.float32)


def degrade(x, seed):
    rng = np.random.default_rng(seed)
    y = x * DARK + rng.normal(0, NOISE, x.shape).astype(np.float32)
    return np.clip(y, 0, 1)


class LEVIRCD(Dataset):
    def __init__(self, split, mode="clean", degrade_seed=0, limit=None, aug=False):
        self.split = split
        self.mode = mode          # clean | low
        self.aug = aug
        self.base = os.path.join(DATA, split)
        self.names = sorted(os.listdir(os.path.join(self.base, "A")))
        # A/B 文件名应一一对应
        assert self.names == sorted(os.listdir(os.path.join(self.base, "B"))), "A/B mismatch"
        assert self.names == sorted([n.replace(".png", ".jpg") if n.endswith(".png") else n
                                     for n in os.listdir(os.path.join(self.base, "label"))]), "label mismatch"
        if limit:
            self.names = self.names[:limit]
        self.degrade_seed = degrade_seed

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a = _load_rgb(os.path.join(self.base, "A", n))
        b = _load_rgb(os.path.join(self.base, "B", n))
        lab_name = n[:-4] + ".png"
        l = _load_label(os.path.join(self.base, "label", lab_name))

        if self.mode == "low":
            a = degrade(a, self.degrade_seed + i)
            b = degrade(b, self.degrade_seed + i)

        if self.aug:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                a, b, l = a[::-1], b[::-1], l[::-1]
            if rng.random() < 0.5:
                a, b, l = a[:, ::-1], b[:, ::-1], l[:, ::-1]

        a = np.ascontiguousarray(a.transpose(2, 0, 1))
        b = np.ascontiguousarray(b.transpose(2, 0, 1))
        l = np.ascontiguousarray(l)
        x = torch.cat([torch.from_numpy(a), torch.from_numpy(b)], 0)  # 6 x H x W
        l = torch.from_numpy(l).unsqueeze(0)
        return x, l


# ---------------- 损失与指标 ----------------
def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum() + eps
    den = p.sum() + target.sum() + eps
    return 1 - num / den


def criterion(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return bce + dice_loss(logits, target)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tp = fp = fn = 0
    for x, l in loader:
        x = x.to(device)
        pred = (torch.sigmoid(model(x)) > 0.5).float().cpu()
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
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/levir_change/baseline")
    ap.add_argument("--limit", type=int, default=0, help="limit train samples (smoke test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-only", type=str, default="", help="ckpt path, skip training")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    model = UNet_EF().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[cd] FC-EF params={n_params/1e6:.2f}M device={device}", flush=True)

    if args.eval_only:
        model.load_state_dict(torch.load(args.eval_only, map_location=device, weights_only=True))
        results = {}
        for split in ["test"]:
            for mode in ["clean", "low"]:
                ds = LEVIRCD(split, mode=mode)
                dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
                m = evaluate(model, dl, device)
                results[f"{split}_{mode}"] = m
                print(f"[eval] {split}/{mode}: {m}", flush=True)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print("[done]", os.path.join(args.out, "results.json"), flush=True)
        return

    train_ds = LEVIRCD("train", mode="clean", limit=args.limit, aug=True)
    val_ds = LEVIRCD("val", mode="clean")
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1 = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        for x, l in train_dl:
            x, l = x.to(device), l.to(device)
            opt.zero_grad()
            loss = criterion(model(x), l)
            loss.backward()
            opt.step()
            run_loss += loss.item()
        sched.step()
        vm = evaluate(model, val_dl, device)
        line = (f"[cd] ep {ep}/{args.epochs} loss={run_loss/len(train_dl):.4f} "
                f"val_f1={vm['f1']:.4f} val_iou={vm['iou']:.4f} "
                f"({time.time()-t0:.1f}s)")
        print(line, flush=True)
        if vm["f1"] >= best_f1:
            best_f1 = vm["f1"]
            torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
            print(f"[cd]   new best f1={best_f1:.4f}", flush=True)

    # 最终在 test 上评估 clean / low
    model.load_state_dict(torch.load(os.path.join(args.out, "best.pth"), map_location=device, weights_only=True))
    results = {"val_best_f1": best_f1}
    for split in ["val", "test"]:
        for mode in ["clean", "low"]:
            ds = LEVIRCD(split, mode=mode)
            dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
            m = evaluate(model, dl, device)
            results[f"{split}_{mode}"] = m
            print(f"[eval] {split}/{mode}: {m}", flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


if __name__ == "__main__":
    main()
