#!/usr/bin/env python3
"""S2Looking 卫星变化检测：可学习 Retinex 增强 → 恢复（画质 Q vs 检测 T）。

与 levir 版一致，仅数据集换成 S2LookingCD。Retinex 分解 I=R·L，估计照度 L，
任务驱动恢复 I_enh = I / L^γ。

用法：
  python retinex_enhance_s2.py --paradigm t --device 6 --out results/retinex_s2/t
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from s2looking_baseline import S2LookingCD
from levir_change_baseline import UNet_EF, evaluate, criterion
from retinex_enhance_change import RetinexEnhancer, degrade_tensor, evaluate_enhanced, tv_loss

CKPT = "/data/lowlight_research/nighttime_remote_sensing/results/s2looking/baseline/best.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paradigm", required=True, choices=["q", "t"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--lam-tv", type=float, default=0.01)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/retinex_s2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"[retinex-s2 {args.paradigm}] device={device} out={args.out}", flush=True)

    fc = UNet_EF().to(device)
    fc.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    print(f"[retinex-s2 {args.paradigm}] S2Looking FC-EF loaded (frozen)", flush=True)

    enhancer = RetinexEnhancer().to(device)
    n = sum(p.numel() for p in enhancer.parameters())
    print(f"[retinex-s2 {args.paradigm}] RetinexEnhancer params={n/1e6:.3f}M", flush=True)

    train_ds = S2LookingCD("train", mode="clean", limit=args.limit)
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
                logit = fc(torch.cat([ea, eb], 1))
                loss = criterion(logit, l) + reg + reg_tv
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item()
        print(f"[retinex-s2 {args.paradigm}] ep {ep}/{args.epochs} "
              f"loss={run_loss/len(train_dl):.5f} gamma={enhancer.gamma().item():.3f} "
              f"({time.time()-t0:.1f}s)", flush=True)

    torch.save(enhancer.state_dict(), os.path.join(args.out, "best.pth"))

    results = {"paradigm": args.paradigm, "epochs": args.epochs,
               "lam": args.lam, "lam_tv": args.lam_tv,
               "gamma": enhancer.gamma().item()}
    for split in ["test"]:
        dl_clean = DataLoader(S2LookingCD(split, mode="clean"),
                              batch_size=args.batch, num_workers=args.workers)
        results["clean"] = evaluate(fc, dl_clean, device)
        print(f"[eval {args.paradigm}] clean: {results['clean']}", flush=True)

        dl_low = DataLoader(S2LookingCD(split, mode="low"),
                            batch_size=args.batch, num_workers=args.workers)
        results["low"] = evaluate(fc, dl_low, device)
        print(f"[eval {args.paradigm}] low: {results['low']}", flush=True)

        results["enhanced"] = evaluate_enhanced(fc, enhancer, dl_low, device)
        print(f"[eval {args.paradigm}] enhanced: {results['enhanced']}", flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "results.json"), flush=True)


if __name__ == "__main__":
    main()
