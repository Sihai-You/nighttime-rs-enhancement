#!/usr/bin/env python3
"""W3 统一重评：VEDAI 域五组变体（clean/low/unet/zerodce/dge）统一检测器 + 统一 low 基线。

问题：w3_vedai_benchmark.py 的 prepare 先生成 train_low(874) 再 test_low(186)，导致 test_low
的 rng 序列与 detect_benchmark.py（只对 test 从 seed=0 开始）不一致，low 基线偏差
（0.0864 vs 0.0990）。本脚本统一：
  - 检测器：best.pt（VEDAI clean 训练）
  - low 基线：复用 detect_gain/variants/low（detect_benchmark 的 seed=0 test low）
  - zerodce/dge：用已训练好的 zerodce.pt / dge.pt 对【detect_gain low】重新增强
  - unet：复用 detect_gain/variants/enh
输出 results/w3_benchmark/benchmark.json
"""
import os
import sys
import json
import shutil
import argparse
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class DCE(nn.Module):
    def __init__(self):
        super().__init__()
        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True))
        self.l1 = conv(3, 32); self.l2 = conv(32, 32); self.l3 = conv(32, 32)
        self.l4 = conv(32, 32); self.l5 = conv(32, 32); self.l6 = conv(32, 32)
        self.l7 = nn.Conv2d(32, 3, 3, 1, 1)

    def forward(self, x):
        x = self.l1(x); x = self.l2(x); x = self.l3(x)
        x = self.l4(x); x = self.l5(x); x = self.l6(x)
        return torch.tanh(self.l7(x))

    def enhance(self, x, n_iter=8):
        A = self.forward(x)
        y = x
        for _ in range(n_iter):
            y = y + A * y * (1.0 - y)
        return torch.clamp(y, 0, 1)


class ResEnh(nn.Module):
    def __init__(self):
        super().__init__()
        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True))
        self.l1 = conv(3, 32); self.l2 = conv(32, 32); self.l3 = conv(32, 32)
        self.l4 = conv(32, 32); self.l5 = conv(32, 32); self.l6 = conv(32, 32)
        self.l7 = nn.Conv2d(32, 3, 3, 1, 1)

    def forward(self, x):
        x = self.l1(x); x = self.l2(x); x = self.l3(x)
        x = self.l4(x); x = self.l5(x); x = self.l6(x)
        return self.l7(x)

    def enhance(self, x):
        return torch.clamp(x + self.forward(x), 0, 1)


def enhance_dir(model, device, src_img, src_lbl, dst_img):
    os.makedirs(dst_img, exist_ok=True)
    lbl_dir = os.path.join(os.path.dirname(dst_img), 'labels')
    os.makedirs(lbl_dir, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for f in sorted(os.listdir(src_img)):
            im = Image.open(os.path.join(src_img, f)).convert('RGB')
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            y = model.enhance(x).squeeze(0).cpu().permute(1, 2, 0).numpy()
            Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).save(os.path.join(dst_img, f))
            stem = os.path.splitext(f)[0]
            shutil.copy(os.path.join(src_lbl, stem + '.txt'), os.path.join(lbl_dir, stem + '.txt'))
    return len(sorted(os.listdir(dst_img)))


def eval_img_dir(det, img_dir, args, name):
    yaml = os.path.join(os.path.dirname(img_dir), 'data.yaml')
    with open(yaml, 'w') as f:
        f.write(f"path: {os.path.dirname(img_dir)}\ntrain: images\nval: images\n"
                f"nc: 1\nnames: ['vehicle']\n")
    m = det.val(data=yaml, imgsz=args.imgsz, batch=args.eval_batch, device=args.device,
                split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                name=name, exist_ok=True)
    return round(float(m.box.map50), 4), round(float(m.box.map), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det_ckpt', required=True)
    ap.add_argument('--det_gain_variants', required=True)  # detect_gain/variants
    ap.add_argument('--zerodce_ckpt', required=True)
    ap.add_argument('--dge_ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='5')
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--eval_batch', type=int, default=32)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    low_img = os.path.join(args.det_gain_variants, 'low', 'images')
    low_lbl = os.path.join(args.det_gain_variants, 'low', 'labels')

    # zerodce/dge 增强（基于统一 low）
    z = DCE().to(device)
    z.load_state_dict(torch.load(args.zerodce_ckpt, map_location=device)['model'])
    enhance_dir(z, device, low_img, low_lbl,
                os.path.join(args.out, 'variants', 'zerodce', 'images'))

    d = ResEnh().to(device)
    d.load_state_dict(torch.load(args.dge_ckpt, map_location=device)['model'])
    enhance_dir(d, device, low_img, low_lbl,
                os.path.join(args.out, 'variants', 'dge', 'images'))

    from ultralytics import YOLO
    det = YOLO(args.det_ckpt)

    groups = [
        ('clean', os.path.join(args.det_gain_variants, 'clean', 'images')),
        ('low', low_img),
        ('unet', os.path.join(args.det_gain_variants, 'enh', 'images')),
        ('zerodce', os.path.join(args.out, 'variants', 'zerodce', 'images')),
        ('dge', os.path.join(args.out, 'variants', 'dge', 'images')),
    ]
    results = {}
    for name, img_dir in groups:
        m50, m5095 = eval_img_dir(det, img_dir, args, name)
        results[name] = {'mAP50': m50, 'mAP50-95': m5095}
        print(f'[eval] {name}: mAP50={m50:.4f}  mAP50-95={m5095:.4f}', flush=True)

    base50 = results['low']['mAP50']
    summary = {
        'detector': 'VEDAI clean-trained YOLOv8n (best.pt)',
        'low_baseline': base50,
        'results': results,
        'gain_vs_low_mAP50': {
            k: round(results[k]['mAP50'] - base50, 4) for k in ('unet', 'zerodce', 'dge')
        },
        'gain_vs_low_rel_%': {
            k: round((results[k]['mAP50'] - base50) / max(base50, 1e-6) * 100, 1)
            for k in ('unet', 'zerodce', 'dge')
        },
    }
    out_json = os.path.join(args.out, 'benchmark.json')
    print('\n===== W3 VEDAI benchmark =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    json.dump(summary, open(out_json, 'w'), indent=2, ensure_ascii=False)
    print(f'[done] -> {out_json}')


if __name__ == '__main__':
    main()
