#!/usr/bin/env python3
"""SDGSAT-1 夜间微光影像：检查 -> 归一化 -> 切块 -> 零样本增强。

数据：GHS-SDGSAT-1 RGB Total 合成（40m 夜光，Mollweide ESRI:54009）。
夜光辐射值范围大且长尾，用稳健百分位拉伸归一化到 [0,1]，再切块喂现有 RAW 增强模型，
观察跨域零样本增强现象（偏色/伪影/过增强）。

用法：
  python sdgsat_zero_shot.py --tif <..._40.tif> --checkpoint <best.pth> \
      --out ../results/zero_shot_sdgsat [--tile 512] [--n_tiles 6] [--p_lo 1 --p_hi 99.9]
"""
import os
import argparse
import numpy as np
import tifffile
import torch
from PIL import Image
from model import UNet


def load_tif(path):
    a = tifffile.imread(path)
    print(f"[tif] shape={a.shape} dtype={a.dtype}")
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, -1)
    if a.ndim == 3:
        if a.shape[0] in (3, 4):  # bands first
            a = np.moveaxis(a, 0, -1)
        if a.shape[-1] == 4:
            a = a[..., :3]
        return a
    raise ValueError(f"unexpected ndim {a.ndim}")


def normalize(rgb, p_lo=1.0, p_hi=99.9):
    rgb = rgb.astype(np.float64)
    lo = np.percentile(rgb, p_lo)
    hi = np.percentile(rgb, p_hi)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    return np.clip((rgb - lo) / (hi - lo), 0, 1).astype(np.float32), lo, hi


def gray_world_wb(lin):
    ok = (lin.max(2) < 0.95) & (lin.mean(2) > 0.01)
    if ok.sum() < 100:
        return np.ones(3, np.float32)
    cm = lin[ok].mean(0)
    return (cm.mean() / np.maximum(cm, 1e-6)).astype(np.float32)


def prepare_input(rgb, gain, linearize):
    if linearize:
        lin = rgb ** 2.2
        wb = gray_world_wb(lin)
        wb4 = np.array([wb[0], wb[1], wb[1], wb[2]], np.float32)
        b4 = np.stack([lin[..., 0], lin[..., 1], lin[..., 1], lin[..., 2]], -1)
        return np.clip(b4 * wb4[None, None, :] * gain, 0, 1)
    b4 = np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]], -1)
    return np.clip(b4 * gain, 0, 1)


def auto_gain(rgb, target=0.5, q=99.0):
    return float(target / max(np.percentile(rgb, q), 1e-6))


def pick_tiles(rgb, tile, n):
    """在亮度最高的区域附近取 n 个非重叠 tile（夜光信号主要在城区）。"""
    H, W = rgb.shape[:2]
    lum = rgb.mean(2)
    k = 32
    kh, kw = H // k, W // k
    g = lum[:kh * k, :kw * k].reshape(kh, k, kw, k).mean((1, 3))
    idx = np.argsort(g.ravel())[::-1]  # 亮度降序
    tiles = []
    seen = set()
    for i in idx:
        r, c = divmod(int(i), kw)
        y, x = r * k, c * k
        if (y // tile, x // tile) in seen:
            continue
        seen.add((y // tile, x // tile))
        y = min(y, H - tile); x = min(x, W - tile)
        tiles.append((y, x))
        if len(tiles) >= n:
            break
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tif', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', default='../results/zero_shot_sdgsat')
    ap.add_argument('--tile', type=int, default=512)
    ap.add_argument('--n_tiles', type=int, default=6)
    ap.add_argument('--p_lo', type=float, default=1.0)
    ap.add_argument('--p_hi', type=float, default=99.9)
    ap.add_argument('--linearize', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = UNet(in_ch=4, out_ch=3, base_ch=ckpt.get('base_ch', 32),
                 bilinear=ckpt.get('bilinear', False), use_se=ckpt.get('se', False))
    model.load_state_dict(ckpt['model'])
    model.eval().to(device)
    print(f"[model] base_ch={ckpt['base_ch']} se={ckpt.get('se')}")

    raw = load_tif(args.tif)
    rgb, lo, hi = normalize(raw, args.p_lo, args.p_hi)
    print(f"[normalize] percentile[{args.p_lo},{args.p_hi}] = [{lo:.4f},{hi:.4f}] -> [0,1]")
    # 全图预览（降采样，log 拉伸便于观察）
    h, w = rgb.shape[:2]
    scale = 2000 / max(h, w)
    prev = np.array(Image.fromarray((rgb * 255).astype(np.uint8)).resize(
        (int(w * scale), int(h * scale)), Image.LANCZOS)) / 255.0
    Image.fromarray((prev * 255).astype(np.uint8)).save(os.path.join(args.out, 'preview.png'))

    tiles = pick_tiles(rgb, args.tile, args.n_tiles)
    for ti, (y, x) in enumerate(tiles):
        tile = rgb[y:y + args.tile, x:x + args.tile]
        gain = auto_gain(tile)
        inp = prepare_input(tile, gain, args.linearize)
        ph = (16 - inp.shape[0] % 16) % 16
        pw = (16 - inp.shape[1] % 16) % 16
        inp_p = np.pad(inp, ((0, ph), (0, pw), (0, 0)), mode='reflect')
        t = torch.from_numpy(inp_p.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(t)
        out = out.squeeze(0).cpu().numpy().transpose(1, 2, 0)[:args.tile, :args.tile]
        out = np.clip(out, 0, 1)
        cmp = np.concatenate([tile, out], axis=1)
        Image.fromarray((cmp * 255).astype(np.uint8)).save(
            os.path.join(args.out, f'tile{ti:02d}_y{y}_x{x}_gain{gain:.1f}.png'))
        print(f"tile{ti:02d} @({y},{x}) gain={gain:.1f} saved")
    print(f"done -> {args.out}")


if __name__ == '__main__':
    main()
