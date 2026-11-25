#!/usr/bin/env python3
"""S2Looking 卫星变化检测基线：clean vs 夜间退化（1024→256 resize，复用 FC-EF）。

用法：
  python s2looking_baseline.py --epochs 30 --device 0 --out results/s2looking/baseline
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from levir_change_baseline import UNet_EF, evaluate, criterion, degrade, DARK, NOISE

DATA = "/data/lowlight_research/nighttime_remote_sensing/data/s2looking/S2Looking"


class S2LookingCD(Dataset):
    def __init__(self, split, mode="clean", size=256, limit=0, degrade_seed=0):
        self.base = os.path.join(DATA, split)
        self.names = sorted(os.listdir(os.path.join(self.base, "A")))
        if limit:
            self.names = self.names[:limit]
        self.size = size
        self.mode = mode
        self.degrade_seed = degrade_seed

    def _load(self, sub, name):
        im = Image.open(os.path.join(self.base, sub, name)).convert("RGB")
        im = im.resize((self.size, self.size), Image.BILINEAR)
        return np.array(im).transpose(2, 0, 1).astype(np.float32) / 255.0

    def _load_label(self, name):
        lb = Image.open(os.path.join(self.base, "label", name))
        lb = lb.resize((self.size, self.size), Image.NEAREST)
        return ((np.array(lb) > 0).astype(np.float32))[None]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a = self._load("A", n)
        b = self._load("B", n)
        l = self._load_label(n)
        if self.mode == "low":
            a = degrade(a, self.degrade_seed + i)
            b = degrade(b, self.degrade_seed + i)
        x = np.concatenate([a, b], 0)
        return torch.from_numpy(x).float(), torch.from_numpy(l).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/s2looking/baseline")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"[s2looking] device={device} out={args.out}", flush=True)

    model = UNet_EF().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_ds = S2LookingCD("train", mode="clean", limit=args.limit)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    val_ds = S2LookingCD("val", mode="clean")
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)

    best_f1 = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        for x, l in train_dl:
            x, l = x.to(device), l.to(device)
            logit = model(x)
            loss = criterion(logit, l)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        vm = evaluate(model, val_dl, device)
        if vm["f1"] > best_f1:
            best_f1 = vm["f1"]
            torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
        print(f"[s2looking] ep {ep}/{args.epochs} loss={run/len(train_dl):.5f} "
              f"val_f1={vm['f1']} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pth"),
                                     map_location=device, weights_only=True))
    results = {"epochs": args.epochs, "best_val_f1": best_f1}
    for split in ["test"]:
        dl_clean = DataLoader(S2LookingCD(split, mode="clean"),
                              batch_size=args.batch, num_workers=args.workers)
        results["clean"] = evaluate(model, dl_clean, device)
        print(f"[s2looking] clean: {results['clean']}", flush=True)
        dl_low = DataLoader(S2LookingCD(split, mode="low"),
                            batch_size=args.batch, num_workers=args.workers)
        results["low"] = evaluate(model, dl_low, device)
        print(f"[s2looking] low: {results['low']}", flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


if __name__ == "__main__":
    main()
