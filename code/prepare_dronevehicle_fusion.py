#!/usr/bin/env python3
"""构建 W4 多光谱融合数据集：IR-only（3ch 裁剪）+ 融合（4ch RGB+IR）。多进程版。

数据源:
  - IR 原始:  {root}/{split}/{split}imgr/{stem}.jpg  (712x840x3, 四周 100px 白边, 内容灰度)
  - RGB 已裁: {yolo}/images/{split}/{stem}.jpg       (512x640x3, 已裁 100px 白边)
  - 标签:     复用 {yolo}/labels（RGB/IR 配对同一场景，GT 一致）

输出:
  {out}/dv_ir/images/{split}/{stem}.png       (3ch, 512x640, 灰度内容)
  {out}/dv_fusion/images/{split}/{stem}.png   (4ch, 512x640, 通道顺序 [R,G,B,IR])
  {out}/dv_ir/labels, {out}/dv_fusion/labels  -> symlink 到 {yolo}/labels
  {out}/dv_ir/data.yaml (channels:3), {out}/dv_fusion/data.yaml (channels:4)

用法:
  python prepare_dronevehicle_fusion.py --root data/dronevehicle \
      --yolo data/dronevehicle/dv_yolo --luma data/dronevehicle/dv_yolo/luma.json \
      --out data/dronevehicle --workers 40
"""
import os
import json
import argparse
from multiprocessing import Pool

import numpy as np
import cv2

CROP_W, CROP_H = 640, 512
NAMES = ['car', 'truck', 'bus', 'van', 'freight_car']


def luma_of(info, s, metric='median'):
    v = info[s]
    return v[metric] if isinstance(v, dict) else v


def stems(splits, split, lo, hi):
    info = splits.get(split, {})
    return sorted(s for s in info if lo <= luma_of(info, s) < hi)


def worker(task):
    root, yolo, ir_out, fus_out, split, stem = task
    ir_path = os.path.join(root, split, f'{split}imgr', stem + '.jpg')
    ir_out_path = os.path.join(ir_out, 'images', split, stem + '.png')
    fus_path = os.path.join(fus_out, 'images', split, stem + '.png')
    if os.path.exists(fus_path) and os.path.exists(ir_out_path):
        return 'skip'
    ir = cv2.imread(ir_path)
    if ir is None:
        return 'missing_ir'
    h, w = ir.shape[:2]
    left = (w - CROP_W) // 2
    top = (h - CROP_H) // 2
    ir_crop = ir[top:top + CROP_H, left:left + CROP_W]  # 512x640x3 (灰度内容)
    rgb_bgr = cv2.imread(os.path.join(yolo, 'images', split, stem + '.jpg'))
    if rgb_bgr is None:
        return 'missing_rgb'
    rgb = rgb_bgr[..., ::-1]                          # BGR -> RGB
    fused = np.concatenate([rgb, ir_crop[..., 0][..., None]], axis=2)  # [R,G,B,IR]
    cv2.imwrite(ir_out_path, ir_crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cv2.imwrite(fus_path, fused, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--yolo', required=True)
    ap.add_argument('--luma', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=40)
    ap.add_argument('--night_thresh', type=float, default=70.0)
    ap.add_argument('--night_min', type=float, default=5.0)
    ap.add_argument('--day_thresh', type=float, default=110.0)
    args = ap.parse_args()

    splits = json.load(open(args.luma))['splits']
    need = {
        'train': set(stems(splits, 'train', args.day_thresh, 1e9))
        | set(stems(splits, 'train', args.night_min, args.night_thresh)),
        'val': set(stems(splits, 'val', args.day_thresh, 1e9)),
        'test': set(stems(splits, 'test', args.night_min, args.night_thresh)),
    }

    ir_out = os.path.join(args.out, 'dv_ir')
    fus_out = os.path.join(args.out, 'dv_fusion')
    for split, sset in need.items():
        os.makedirs(os.path.join(ir_out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(fus_out, 'images', split), exist_ok=True)

    tasks = []
    for split, sset in need.items():
        for stem in sorted(sset):
            tasks.append((args.root, args.yolo, ir_out, fus_out, split, stem))
    print(f'[tasks] total={len(tasks)}', flush=True)

    from collections import Counter
    cnt = Counter()
    with Pool(args.workers) as p:
        for i, r in enumerate(p.imap_unordered(worker, tasks, chunksize=32)):
            cnt[r] += 1
            if (i + 1) % 3000 == 0:
                print(f'[progress] {i + 1}/{len(tasks)}  {dict(cnt)}', flush=True)
    print(f'[result] {dict(cnt)}', flush=True)

    for d in (ir_out, fus_out):
        lbl = os.path.join(d, 'labels')
        if not (os.path.islink(lbl) or os.path.exists(lbl)):
            os.symlink(os.path.abspath(os.path.join(args.yolo, 'labels')), lbl)

    for d, ch in ((ir_out, 3), (fus_out, 4)):
        with open(os.path.join(d, 'data.yaml'), 'w') as f:
            f.write(f'path: {os.path.abspath(d)}\n'
                    f'train: images/train\nval: images/val\ntest: images/test\n'
                    f'nc: {len(NAMES)}\nnames: {NAMES}\nchannels: {ch}\n')

    print(f'[done] IR={ir_out}  FUSION={fus_out}')


if __name__ == '__main__':
    main()
