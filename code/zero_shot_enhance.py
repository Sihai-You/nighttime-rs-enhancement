#!/usr/bin/env python3
"""零样本跨域推理：现有 RAW 低光增强模型 -> 夜间/微光遥感影像。

背景
----
模型训练于 4 通道线性 packed Bayer (R,Gr,Gb,B)，流程为：
    去黑电平 -> 除白电平 -> 乘曝光比(ratio) -> 灰度世界白平衡 -> clip[0,1]
输出为 3 通道 sRGB（sigmoid，gamma 域）。

遥感影像通常是 sRGB/gamma 域 RGB 或单波段，与本模型训练域存在三种偏移：
    ① 波段数（RGB/单波段 vs 4 通道 Bayer）
    ② 色彩空间（gamma vs 线性）
    ③ 信号强度/动态范围
本脚本把这些偏移显式化，便于量化"直接迁移"的域偏移程度。

输入适配（两种模式，--linearize 控制）：
    --linearize   : 模拟 RAW 管线（更接近训练域）：x^2.2 转线性 -> 灰世界白平衡 -> 乘增益
    默认          : 直接归一化 RGB -> [R,G,G,B] 伪 Bayer -> 乘增益（最朴素零样本）
--gain           : 放大倍数；'auto' 时按 99 百分位归一化到目标亮度(0.5)

用法
----
python zero_shot_enhance.py --checkpoint <best.pth> --input <img.(png|jpg|tif)> \
    --out <dir> [--gain 100] [--linearize] [--gt <ref.png>]

指标：有 --gt 时算 PSNR/SSIM；否则仅输出，无参考指标(需 pip install niqe/piq)可选。
"""
import os
import argparse
import numpy as np
import torch
from PIL import Image
from model import UNet

try:
    from skimage.metrics import structural_similarity as ssim_fn
    HAS_SSIM = True
except ImportError:
    HAS_SSIM = False


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = UNet(in_ch=4, out_ch=3, base_ch=ckpt.get('base_ch', 32),
             bilinear=ckpt.get('bilinear', False), use_se=ckpt.get('se', False))
    m.load_state_dict(ckpt['model'])
    m.eval().to(device)
    return m, ckpt


def read_image(path):
    """读取任意图像为 float32 RGB [0,1]；单波段复制为 3 通道。"""
    img = Image.open(path)
    if img.mode == 'I;16' or img.mode == 'I':
        arr = np.array(img, dtype=np.float32)
        arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6)
        return np.repeat(arr[..., None], 3, -1)
    img = img.convert('RGB')
    return np.array(img, dtype=np.float32) / 255.0


def gray_world_wb(lin_rgb):
    """灰度世界白平衡系数 [3]（非饱和/非近黑像素）。"""
    ok = (lin_rgb.max(2) < 0.95) & (lin_rgb.mean(2) > 0.01)
    if ok.sum() < 100:
        return np.ones(3, np.float32)
    cm = lin_rgb[ok].mean(0)
    if not np.isfinite(cm).all() or cm.mean() < 1e-6:
        return np.ones(3, np.float32)
    return (cm.mean() / np.maximum(cm, 1e-6)).astype(np.float32)


def auto_gain(rgb, target=0.5, q=99.0):
    """按第 q 百分位亮度归一化到 target，得到放大倍数。"""
    p = np.percentile(rgb, q)
    return float(target / max(p, 1e-6))


def rgb_to_bayer4(rgb):
    return np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]], -1)


def prepare_input(rgb, gain, linearize):
    """rgb[H,W,3][0,1] -> 4 通道输入 [H,W,4][0,1]。"""
    if linearize:
        lin = rgb ** 2.2
        wb = gray_world_wb(lin)
        wb4 = np.array([wb[0], wb[1], wb[1], wb[2]], np.float32)
        bayer = rgb_to_bayer4(lin)
        return np.clip(bayer * wb4[None, None, :] * gain, 0, 1)
    return np.clip(rgb_to_bayer4(rgb) * gain, 0, 1)


def pad_to_multiple(x, m=16):
    h, w = x.shape[:2]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    if ph or pw:
        x = np.pad(x, ((0, ph), (0, pw), (0, 0)), mode='reflect')
    return x, h, w


def psnr(a, b):
    mse = ((a - b) ** 2).mean()
    return 99.0 if mse <= 1e-12 else 10.0 * np.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', default='./results/zero_shot')
    ap.add_argument('--gt', default=None, help='可选参考图，用于 PSNR/SSIM')
    ap.add_argument('--gain', default='auto', help='放大倍数或 auto')
    ap.add_argument('--linearize', action='store_true')
    ap.add_argument('--no_save_compare', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt = load_model(args.checkpoint, device)
    print(f"[model] base_ch={ckpt.get('base_ch')} bilinear={ckpt.get('bilinear')} "
          f"se={ckpt.get('se')} gt_mode={ckpt.get('gt_mode')} epoch={ckpt.get('epoch')}")

    rgb = read_image(args.input)
    H, W = rgb.shape[:2]
    gain = auto_gain(rgb) if args.gain == 'auto' else float(args.gain)
    inp = prepare_input(rgb, gain, args.linearize)
    inp_pad, _, _ = pad_to_multiple(inp, 16)

    t = torch.from_numpy(inp_pad.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(t)
    out = out.squeeze(0).cpu().numpy().transpose(1, 2, 0)[:H, :W]
    out = np.clip(out, 0, 1)

    name = os.path.splitext(os.path.basename(args.input))[0]
    Image.fromarray((out * 255).astype(np.uint8)).save(os.path.join(args.out, f'{name}_enhanced.png'))

    report = [f"input: {os.path.basename(args.input)}  {H}x{W}"]
    report.append(f"gain={gain:.2f}  linearize={args.linearize}")
    if args.gt:
        ref = read_image(args.gt)
        ref = np.array(Image.open(args.gt).convert('RGB').resize((W, H)), dtype=np.float32) / 255.0
        report.append(f"PSNR={psnr(out, ref):.2f}dB")
        if HAS_SSIM:
            report.append(f"SSIM={ssim_fn(ref, out, channel_axis=2, data_range=1.0):.4f}")

    if not args.no_save_compare:
        cmp = np.concatenate([rgb, out], axis=1)
        Image.fromarray((cmp * 255).astype(np.uint8)).save(os.path.join(args.out, f'{name}_compare.png'))
    print(' | '.join(report))
    print(f"saved -> {args.out}/{name}_enhanced.png")


if __name__ == '__main__':
    main()
