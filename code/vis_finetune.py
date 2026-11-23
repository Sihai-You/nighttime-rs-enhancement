#!/usr/bin/env python3
"""可视化：输入(退化) / 零样本 / 微调后 / GT 四联对比。"""
import os, argparse
import numpy as np
import tifffile
import torch
from PIL import Image
from model import UNet
from finetune_sdgsat import load_normalize, degrade, rgb_to_bayer4, sample_tiles


def prep(rgb, gain=None):
    if gain is None:
        gain = float(0.5 / max(np.percentile(rgb, 99), 1e-6))
    return np.clip(rgb_to_bayer4(rgb) * gain, 0, 1)


def run_model(model, x4, device, tile):
    ph = (16 - x4.shape[0] % 16) % 16
    pw = (16 - x4.shape[1] % 16) % 16
    xp = np.pad(x4, ((0, ph), (0, pw), (0, 0)), mode='reflect')
    t = torch.from_numpy(xp.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(t)
    return np.clip(out.squeeze(0).cpu().numpy().transpose(1, 2, 0)[:tile, :tile], 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tif', required=True)
    ap.add_argument('--ckpt0', required=True, help='零样本(预训练)权重')
    ap.add_argument('--ckpt1', required=True, help='微调后权重')
    ap.add_argument('--out', default='../results/ft_compare')
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--n', type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    rgb = load_normalize(args.tif)
    rng = np.random.default_rng(7)
    tiles = sample_tiles(rgb, args.tile, args.n, rng)

    def load(p):
        c = torch.load(p, map_location=device, weights_only=False)
        m = UNet(in_ch=4, out_ch=3, base_ch=c['base_ch'], bilinear=c['bilinear'], use_se=c['se']).to(device)
        m.load_state_dict(c['model']); m.eval(); return m
    m0 = load(args.ckpt0)
    m1 = load(args.ckpt1)

    for i, (y, x) in enumerate(tiles):
        gt = rgb[y:y + args.tile, x:x + args.tile]
        inp_rgb = degrade(gt, rng=np.random.default_rng(i))
        x4 = prep(inp_rgb)
        out0 = run_model(m0, x4, device, args.tile)
        out1 = run_model(m1, x4, device, args.tile)
        # 四联：输入 | 零样本 | 微调后 | GT
        row = np.concatenate([inp_rgb, out0, out1, gt], axis=1)
        Image.fromarray((row * 255).astype(np.uint8)).save(os.path.join(args.out, f'cmp{i}.png'))
        print(f"cmp{i}.png saved @({y},{x})")
    print(f"done -> {args.out}")


if __name__ == '__main__':
    main()
