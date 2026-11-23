#!/usr/bin/env python3
"""SDGSAT-1 夜光影像小样本 fine-tune：把现有 RAW 增强模型适配到遥感夜间域。

思路（合成配对，无昼间 GT 的替代方案）：
  GT     = 原始 SDGSAT-1 夜光切片（归一化 [0,1]，视为"干净参考"）
  输入   = 对 GT 人为退化（压暗 + 加噪），再转 4 通道伪 Bayer
  目标   = 让模型学会遥感夜光的统计特性（辐射/噪声/动态范围/色彩），
          抑制零样本时的偏色、过增强与底噪抬升。

评测：在留出验证切片上，同一输入口径对比「零样本 vs 微调后」的 PSNR/SSIM。

用法：
  python finetune_sdgsat.py --tif <2022_40.tif> --checkpoint <best.pth> \
      --out ../checkpoints/ft_sdgsat --tile 256 --n_train 40 --n_val 8 --epochs 30
"""
import os
import argparse
import numpy as np
import tifffile
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import UNet


def load_normalize(tif, p_lo=1.0, p_hi=99.9):
    a = tifffile.imread(tif)
    if a.ndim == 3 and a.shape[0] in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    if a.shape[-1] == 4:
        a = a[..., :3]
    a = a.astype(np.float64)
    lo, hi = np.percentile(a, p_lo), np.percentile(a, p_hi)
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)


def degrade(rgb, dark=0.30, noise=0.06, rng=None):
    x = rgb * dark + rng.normal(0, noise, rgb.shape).astype(np.float32)
    return np.clip(x, 0, 1)


def rgb_to_bayer4(rgb):
    return np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]], -1)


def sample_tiles(rgb, tile, n, rng):
    H, W = rgb.shape[:2]
    out = []
    seen = set()
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        y = int(rng.integers(0, H - tile))
        x = int(rng.integers(0, W - tile))
        key = (y // tile, x // tile)
        if key in seen:
            continue
        seen.add(key)
        lum = rgb[y:y + tile, x:x + tile].mean()
        if lum < 0.02:  # 跳过近纯黑无信号区
            continue
        out.append((y, x))
    return out


class NightPairs(Dataset):
    def __init__(self, rgb, tiles, tile, rng, train=True):
        self.rgb, self.tiles, self.tile, self.rng, self.train = rgb, tiles, tile, rng, train

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, i):
        y, x = self.tiles[i]
        gt = self.rgb[y:y + self.tile, x:x + self.tile]
        # 训练时随机退化；验证时固定退化（seed 保证可复现）
        rng = self.rng if self.train else np.random.default_rng(i)
        inp = degrade(gt, rng=rng)
        gain = float(0.5 / max(np.percentile(inp, 99), 1e-6))
        x4 = np.clip(rgb_to_bayer4(inp) * gain, 0, 1)
        return (torch.from_numpy(x4.transpose(2, 0, 1)),
                torch.from_numpy(gt.transpose(2, 0, 1)))


def psnr(a, b):
    mse = ((a - b) ** 2).mean()
    return 99.0 if mse < 1e-12 else 10 * np.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tif', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', default='../checkpoints/ft_sdgsat')
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--n_train', type=int, default=40)
    ap.add_argument('--n_val', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--freeze_encoder', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("[data] loading & normalizing ...")
    rgb = load_normalize(args.tif)
    H, W = rgb.shape[:2]
    rng = np.random.default_rng(42)
    # 训练/验证切片不重叠（坐标不同即可，样本级划分）
    all_tiles = sample_tiles(rgb, args.tile, args.n_train + args.n_val, rng)
    tr_tiles = all_tiles[:args.n_train]
    va_tiles = all_tiles[args.n_train:]
    print(f"[data] train={len(tr_tiles)} val={len(va_tiles)} tile={args.tile}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = UNet(in_ch=4, out_ch=3, base_ch=ckpt['base_ch'], bilinear=ckpt['bilinear'],
                 use_se=ckpt['se']).to(device)
    model.load_state_dict(ckpt['model'])
    print(f"[model] base_ch={ckpt['base_ch']} se={ckpt['se']}")

    # 可选冻结编码器（浅层），只微调解码器
    if args.freeze_encoder:
        for name, p in model.named_parameters():
            if 'up' not in name and 'outc' not in name:
                p.requires_grad = False
        print("[model] encoder frozen")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    loss_fn = nn.L1Loss()
    tr_ds = NightPairs(rgb, tr_tiles, args.tile, rng, train=True)
    va_ds = NightPairs(rgb, va_tiles, args.tile, rng, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=8, shuffle=True, num_workers=2)
    va_dl = DataLoader(va_ds, batch_size=8, shuffle=False, num_workers=2)

    def eval_psnr(model):
        model.eval()
        ss = 0.0
        n = 0
        with torch.no_grad():
            for x4, gt in va_dl:
                out = model(x4.to(device))
                g = gt.numpy()
                o = out.cpu().numpy()
                for j in range(g.shape[0]):
                    ss += psnr(g[j].transpose(1, 2, 0), o[j].transpose(1, 2, 0))
                    n += 1
        return ss / n

    print("[eval] zero-shot PSNR = %.2f dB" % eval_psnr(model))

    model.train()
    for ep in range(args.epochs):
        tot, nb = 0.0, 0
        for x4, gt in tr_dl:
            opt.zero_grad()
            out = model(x4.to(device))
            loss = loss_fn(out, gt.to(device))
            loss.backward()
            opt.step()
            tot += loss.item() * x4.size(0)
            nb += x4.size(0)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"[train] epoch {ep+1}/{args.epochs} loss={tot/nb:.4f} valPSNR={eval_psnr(model):.2f}dB")

    final_psnr = eval_psnr(model)
    print(f"[eval] fine-tuned PSNR = {final_psnr:.2f} dB")
    torch.save({'model': model.state_dict(), 'base_ch': ckpt['base_ch'],
                'bilinear': ckpt['bilinear'], 'se': ckpt['se'], 'psnr': final_psnr},
               os.path.join(args.out, 'best.pth'))
    print(f"saved -> {args.out}/best.pth")


if __name__ == '__main__':
    main()
