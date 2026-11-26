#!/usr/bin/env python3
"""优化实验④：消融深化（LEVIR-CD 检测导向 DGE）。

四类消融：
  --ablation lam      先验权重 λ∈{0, 0.01, 0.1, 1}
  --ablation prior    先验类型 ∈{L1, TV, exposure}
  --ablation capacity 增强器容量 base∈{16, 32, 64}
  --ablation freeze   下游冻结 vs 微调（freeze / finetune）

用法：
  python opt4_ablation.py --ablation lam --device 0 --out results/opt4/lam
  python opt4_ablation.py --ablation prior --device 1 --out results/opt4/prior
  python opt4_ablation.py --ablation capacity --device 2 --out results/opt4/capacity
  python opt4_ablation.py --ablation freeze --device 3 --out results/opt4/freeze
"""
import os, sys, json, argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levir_change_baseline import UNet_EF, LEVIRCD, evaluate, criterion
from levir_enhance_change import Enhancer, degrade_tensor, evaluate_enhanced, CKPT
import w3_vedai_benchmark as W


def tv_loss(x):
    return ((x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
            + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean())


def prior_loss(prior, ea, eb, a, b):
    if prior == "L1":
        return F.l1_loss(ea, a) + F.l1_loss(eb, b)
    if prior == "TV":
        return tv_loss(ea) + tv_loss(eb)
    if prior == "exposure":
        return W.exposure_control_loss(ea, E=0.5) + W.exposure_control_loss(eb, E=0.5)
    raise ValueError(prior)


def train_and_eval(device, lam=0.1, prior="L1", base=32, finetune=False, epochs=40, batch=32):
    fc = UNet_EF().to(device)
    fc.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    if finetune:
        fc.train()
        for p in fc.parameters():
            p.requires_grad_(True)
    else:
        fc.eval()
        for p in fc.parameters():
            p.requires_grad_(False)

    enh = Enhancer(base=base).to(device)
    train_ds = LEVIRCD("train", mode="clean", aug=True)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=4, drop_last=True)
    params = list(enh.parameters()) + (list(fc.parameters()) if finetune else [])
    opt = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)

    for ep in range(1, epochs + 1):
        enh.train()
        if finetune:
            fc.train()
        run = 0.0
        for x, l in train_dl:
            x, l = x.to(device), l.to(device)
            a, b = x[:, :3], x[:, 3:]
            da = degrade_tensor(a)
            db = degrade_tensor(b)
            ea = enh(da)
            eb = enh(db)
            logit = fc(torch.cat([ea, eb], 1))
            loss = criterion(logit, l) + lam * prior_loss(prior, ea, eb, a, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        if ep % 20 == 0 or ep == epochs:
            print(f"[ablation lam={lam} prior={prior} base={base} ft={finetune}] "
                  f"ep {ep}/{epochs} loss={run/len(train_dl):.5f}", flush=True)

    dl_low = DataLoader(LEVIRCD("test", mode="low"), batch_size=batch, num_workers=4)
    fc.eval()
    return evaluate_enhanced(fc, enh, dl_low, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", required=True, choices=["lam", "prior", "capacity", "freeze"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/opt4/exp")
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    results = {"ablation": args.ablation, "items": []}

    if args.ablation == "lam":
        for lam in [0.0, 0.01, 0.1, 1.0]:
            r = train_and_eval(device, lam=lam, epochs=args.epochs, batch=args.batch)
            results["items"].append({"lam": lam, "enhanced": r})
            print(f"[lam={lam}] {r}", flush=True)
    elif args.ablation == "prior":
        for prior in ["L1", "TV", "exposure"]:
            r = train_and_eval(device, prior=prior, epochs=args.epochs, batch=args.batch)
            results["items"].append({"prior": prior, "enhanced": r})
            print(f"[prior={prior}] {r}", flush=True)
    elif args.ablation == "capacity":
        for base in [16, 32, 64]:
            r = train_and_eval(device, base=base, epochs=args.epochs, batch=args.batch)
            results["items"].append({"base": base, "enhanced": r})
            print(f"[capacity base={base}] {r}", flush=True)
    elif args.ablation == "freeze":
        for ft in [False, True]:
            r = train_and_eval(device, finetune=ft, epochs=args.epochs, batch=args.batch)
            results["items"].append({"finetune": ft, "enhanced": r})
            print(f"[finetune={ft}] {r}", flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


if __name__ == "__main__":
    main()
