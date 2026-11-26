#!/usr/bin/env python3
"""优化实验①：统计鲁棒性 —— 多 seed 变化检测增强训练。

对 (domain ∈ {levir, s2looking}) × (paradigm ∈ {q 画质导向, t 检测导向}) 各跑 N 个 seed，
输出每个 seed 的 clean/low/enhanced 指标，以及 mean±std。

用法（并行到不同 GPU）：
  python opt1_seed.py --domain levir --paradigm t --seeds 0 1 2 --epochs 40 --device 0 --out results/opt1/levir_t
  python opt1_seed.py --domain levir --paradigm q --seeds 0 1 2 --epochs 40 --device 1 --out results/opt1/levir_q
  python opt1_seed.py --domain s2looking --paradigm t --seeds 0 1 2 --epochs 40 --device 2 --out results/opt1/s2looking_t
  python opt1_seed.py --domain s2looking --paradigm q --seeds 0 1 2 --epochs 40 --device 3 --out results/opt1/s2looking_q
"""
import os, sys, json, time, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levir_change_baseline import UNet_EF, LEVIRCD, evaluate, criterion
from levir_enhance_change import Enhancer, degrade_tensor, evaluate_enhanced, CKPT as LEVIR_CKPT
from s2looking_baseline import S2LookingCD
from s2looking_enhance import CKPT as S2_CKPT


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def train_one(domain, paradigm, seed, epochs, batch, lr, lam, device, out_dir):
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    if domain == "levir":
        ckpt = LEVIR_CKPT
        train_ds = LEVIRCD("train", mode="clean", aug=True)
        clean_ds = LEVIRCD("test", mode="clean")
        low_ds = LEVIRCD("test", mode="low")
    else:
        ckpt = S2_CKPT
        train_ds = S2LookingCD("train", mode="clean")
        clean_ds = S2LookingCD("test", mode="clean")
        low_ds = S2LookingCD("test", mode="low")

    fc = UNet_EF().to(device)
    fc.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)

    enh = Enhancer().to(device)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=4,
                          drop_last=True, generator=g)
    opt = torch.optim.Adam(enh.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        enh.train()
        run = 0.0
        for x, l in train_dl:
            x, l = x.to(device), l.to(device)
            a, b = x[:, :3], x[:, 3:]
            da = degrade_tensor(a)
            db = degrade_tensor(b)
            ea = enh(da)
            eb = enh(db)
            if paradigm == "q":
                loss = F.l1_loss(ea, a) + F.l1_loss(eb, b)
            else:
                logit = fc(torch.cat([ea, eb], 1))
                loss = criterion(logit, l) + lam * (F.l1_loss(ea, a) + F.l1_loss(eb, b))
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        if ep % 10 == 0 or ep == epochs:
            print(f"[{domain}/{paradigm}/seed{seed}] ep {ep}/{epochs} "
                  f"loss={run/len(train_dl):.5f} ({time.time()-t0:.1f}s)", flush=True)

    torch.save(enh.state_dict(), os.path.join(out_dir, f"best_seed{seed}.pth"))
    dl_clean = DataLoader(clean_ds, batch_size=batch, num_workers=4)
    dl_low = DataLoader(low_ds, batch_size=batch, num_workers=4)
    res = {
        "seed": seed,
        "clean": evaluate(fc, dl_clean, device),
        "low": evaluate(fc, dl_low, device),
        "enhanced": evaluate_enhanced(fc, enh, dl_low, device),
    }
    print(f"[{domain}/{paradigm}/seed{seed}] clean={res['clean']} "
          f"low={res['low']} enhanced={res['enhanced']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["levir", "s2looking"])
    ap.add_argument("--paradigm", required=True, choices=["q", "t"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/opt1/exp")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"[opt1] domain={args.domain} paradigm={args.paradigm} "
          f"seeds={args.seeds} device={device}", flush=True)

    allres = []
    for seed in args.seeds:
        r = train_one(args.domain, args.paradigm, seed, args.epochs, args.batch,
                      args.lr, args.lam, device, args.out)
        allres.append(r)

    with open(os.path.join(args.out, "seeds.json"), "w") as f:
        json.dump({"domain": args.domain, "paradigm": args.paradigm,
                   "seeds": args.seeds, "epochs": args.epochs, "lam": args.lam,
                   "results": allres}, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "seeds.json"), flush=True)


if __name__ == "__main__":
    main()
