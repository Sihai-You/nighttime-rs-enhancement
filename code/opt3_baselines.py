#!/usr/bin/env python3
"""优化实验③：增强 baseline 扩充 —— 传统(HE/Gamma/CLAHE/Retinex) + 深度(Zero-DCE) 统一对比。

对夜间退化测试图应用不同增强方法，再用冻结的 FC-EF 变化检测器评测 F1，
与本文的 Q（画质导向 U-Net）/ T（检测导向 DGE）并列。

用法：
  python opt3_baselines.py --device 0 --out results/opt3
"""
import os, sys, json, argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import levir_change_baseline as LCB
from levir_change_baseline import UNet_EF, LEVIRCD, evaluate
from levir_enhance_change import Enhancer, evaluate_enhanced, CKPT as LEVIR_CKPT
from s2looking_baseline import S2LookingCD
from s2looking_enhance import CKPT as S2_CKPT
import w3_vedai_benchmark as W


# ---------------- 传统增强变换（numpy HWC [0,1] -> [0,1]） ----------------
def t_identity(x):
    return x


def t_he(x):
    u = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    for c in range(3):
        u[:, :, c] = cv2.equalizeHist(u[:, :, c])
    return u.astype(np.float32) / 255.0


def t_gamma(x, g=2.2):
    return np.clip(x, 0, 1) ** (1.0 / g)


def _clahe():
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def t_clahe(x):
    cl = _clahe()
    u = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    for c in range(3):
        u[:, :, c] = cl.apply(u[:, :, c])
    return u.astype(np.float32) / 255.0


def t_retinex(x, scales=(15, 80, 250)):
    x = np.clip(x, 1e-6, 1.0).astype(np.float32)
    acc = np.zeros_like(x)
    for s in scales:
        blur = cv2.GaussianBlur(x, (0, 0), s)
        acc += np.log(x) - np.log(np.clip(blur, 1e-6, 1.0))
    acc /= len(scales)
    lo, hi = acc.min(), acc.max()
    if hi - lo < 1e-6:
        return x
    return (acc - lo) / (hi - lo)


TRAD = {"HE": t_he, "Gamma": t_gamma, "CLAHE": t_clahe, "Retinex(MSR)": t_retinex}


class TransCD(Dataset):
    """包装 low 数据集，对 A/B 各做 transform。"""
    def __init__(self, base, transform):
        self.base = base
        self.t = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, l = self.base[i]  # 6ch low
        a = x[:3].numpy().transpose(1, 2, 0)
        b = x[3:].numpy().transpose(1, 2, 0)
        ea = np.ascontiguousarray(self.t(a).transpose(2, 0, 1))
        eb = np.ascontiguousarray(self.t(b).transpose(2, 0, 1))
        return torch.cat([torch.from_numpy(ea), torch.from_numpy(eb)], 0), l


class Low3ch(Dataset):
    def __init__(self, domain, split):
        self.base = LEVIRCD(split, mode="low") if domain == "levir" else S2LookingCD(split, mode="low")

    def __len__(self):
        return len(self.base) * 2

    def __getitem__(self, i):
        x, _ = self.base[i // 2]
        return x[(i % 2) * 3:(i % 2) * 3 + 3]


class DCEWrap(nn.Module):
    def __init__(self, dce):
        super().__init__()
        self.dce = dce

    def forward(self, x):
        return self.dce.enhance(x)


def train_zerodce(domain, device, epochs=30, batch=32):
    ds = Low3ch(domain, "train")
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=4, drop_last=True)
    model = W.DCE().to(device)
    w = {'spa': 1.0, 'exp': 10.0, 'col': 0.5, 'tv': 20.0}
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    for ep in range(1, epochs + 1):
        tot, n = 0.0, 0
        for x in dl:
            x = x.to(device)
            A = model(x)
            enh = model.enhance(x)
            loss = (w['spa'] * W.spatial_consistency_loss(enh, x)
                    + w['exp'] * W.exposure_control_loss(enh)
                    + w['col'] * W.color_constancy_loss(enh)
                    + w['tv'] * W.illumination_smoothness_loss(A, x))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        if ep % 10 == 0 or ep == epochs:
            print(f"[zerodce/{domain}] ep {ep}/{epochs} loss={tot/n:.5f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, default="results/opt3")
    ap.add_argument("--zerodce-epochs", type=int, default=30)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    allres = {}
    for domain in ["levir", "s2looking"]:
        fc_ckpt = LEVIR_CKPT if domain == "levir" else S2_CKPT
        enh_dir = "results/levir_change" if domain == "levir" else "results/s2looking"
        CleanDS = LEVIRCD if domain == "levir" else S2LookingCD
        fc = UNet_EF().to(device)
        fc.load_state_dict(torch.load(fc_ckpt, map_location=device, weights_only=True))
        fc.eval()

        dl_clean = DataLoader(CleanDS("test", mode="clean"), batch_size=args.batch, num_workers=4)
        dl_low = DataLoader(CleanDS("test", mode="low"), batch_size=args.batch, num_workers=4)

        res = {
            "clean": evaluate(fc, dl_clean, device),
            "low": evaluate(fc, dl_low, device),
        }
        # 传统方法
        for name, t in TRAD.items():
            dl = DataLoader(TransCD(CleanDS("test", mode="low"), t),
                            batch_size=args.batch, num_workers=4)
            res[name] = evaluate(fc, dl, device)
            print(f"[{domain}] {name}: {res[name]}", flush=True)
        # 深度 Zero-DCE
        zdc = train_zerodce(domain, device, epochs=args.zerodce_epochs, batch=args.batch)
        res["Zero-DCE"] = evaluate_enhanced(fc, DCEWrap(zdc), dl_low, device)
        print(f"[{domain}] Zero-DCE: {res['Zero-DCE']}", flush=True)
        # 本文 Q / T
        for par in ["q", "t"]:
            en = Enhancer().to(device)
            en.load_state_dict(torch.load(os.path.join(enh_dir, f"enh_{par}", "best.pth"),
                                          map_location=device, weights_only=True))
            en.eval()
            res["Ours_" + par.upper()] = evaluate_enhanced(fc, en, dl_low, device)
            print(f"[{domain}] Ours_{par.upper()}: {res['Ours_' + par.upper()]}", flush=True)

        allres[domain] = res

    with open(os.path.join(args.out, "baselines.json"), "w") as f:
        json.dump(allres, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(args.out, "baselines.json"), flush=True)


if __name__ == "__main__":
    main()
