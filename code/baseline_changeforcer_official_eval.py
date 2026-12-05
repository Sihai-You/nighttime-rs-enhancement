#!/usr/bin/env python3
"""ChangeFormer V6 官方 LEVIR 权重评测：clean / night / DARE 三列 F1。

官方权重在 mean=0.5/std=0.5（即 [0,1]->[-1,1]）归一化下训练，输入需对齐。
"""
import os, sys, json, argparse
import torch

REPO = "/data/lowlight_research/nighttime_remote_sensing/baselines/ChangeFormer"
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from models.ChangeFormer import ChangeFormerV6

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from sota_cd_common import (ROOT, load_dare, build_loader)

CKPT = "/tmp/cf_levir_ext/CD_ChangeFormerV6_LEVIR_b16_lr0.0001_adamw_train_test_200_linear_ce_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256/best_ckpt.pt"


def eval_norm21(model, loader, device, enh=None):
    model.eval()
    if enh is not None:
        enh.eval()
    tp = fp = fn = 0.0
    for a, b, l in loader:
        a, b = a.to(device), b.to(device)
        if enh is not None:
            a = enh(a)[0]
            b = enh(b)[0]
        a = a * 2.0 - 1.0
        b = b * 2.0 - 1.0
        with torch.no_grad():
            out = model(a, b)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        pred = (out.argmax(dim=1) == 1).float().cpu()
        l = l.cpu().squeeze(1)
        tp += (pred * l).sum().item()
        fp += (pred * (1 - l)).sum().item()
        fn += ((1 - pred) * l).sum().item()
    return {"precision": round(tp / (tp + fp + 1e-9), 4),
            "recall": round(tp / (tp + fn + 1e-9), 4),
            "f1": round(2 * tp / (2 * tp + fp + fn + 1e-9), 4),
            "iou": round(tp / (tp + fp + fn + 1e-9), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default="results/sota_changeforcer")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    out_dir = args.out if args.out.startswith("/") else os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)

    model = ChangeFormerV6(embed_dim=256).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[cf] params={n/1e6:.2f}M device={device}", flush=True)

    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_G_state_dict"])
    print(f"[cf] loaded official ckpt best_val_acc={ck.get('best_val_acc')}", flush=True)

    enh = load_dare(device)
    results = {"note": "official ChangeFormerV6 LEVIR ckpt ([-1,1] 归一化输入)",
               "clean": eval_norm21(model, build_loader("test", "clean", args.batch, args.workers), device),
               "night": eval_norm21(model, build_loader("test", "low", args.batch, args.workers), device),
               "dare": eval_norm21(model, build_loader("test", "low", args.batch, args.workers), device, enh=enh)}
    for k, v in results.items():
        print(f"[cf][eval] {k}: {v}", flush=True)
    with open(os.path.join(out_dir, "results_official.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(out_dir, "results_official.json"), flush=True)


if __name__ == "__main__":
    main()
