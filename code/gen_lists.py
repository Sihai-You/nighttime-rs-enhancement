#!/usr/bin/env python3
"""按亮度阈值为指定 split 生成 day/night 图像路径列表（供 YOLO 训练/评测）。
用法:
  python gen_lists.py --luma dv_yolo/luma.json --dv_root dv_yolo --out lists \
      --split val --mode day --thresh 55 \
      --split test --mode night --thresh 55
输出: {out}/{split}_{mode}.txt，每行一张绝对图像路径。
"""
import os, json, argparse

ap = argparse.ArgumentParser()
ap.add_argument('--luma', required=True)
ap.add_argument('--dv_root', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--split', action='append', required=True)
ap.add_argument('--mode', action='append', required=True)
ap.add_argument('--thresh', type=float, action='append', required=True)
ap.add_argument('--metric', default='median', choices=['mean', 'median'])
args = ap.parse_args()

with open(args.luma) as f:
    splits = json.load(f)['splits']
os.makedirs(args.out, exist_ok=True)


def luma_of(info, stem):
    v = info[stem]
    return v[args.metric] if isinstance(v, dict) else v


for sp, mode, thr in zip(args.split, args.mode, args.thresh):
    info = splits.get(sp, {})
    if mode == 'night':
        stems = sorted(s for s in info if luma_of(info, s) < thr)
    else:
        stems = sorted(s for s in info if luma_of(info, s) >= thr)
    out = os.path.join(args.out, f'{sp}_{mode}.txt')
    with open(out, 'w') as f:
        f.write('\n'.join(os.path.join(os.path.abspath(args.dv_root), 'images', sp, s + '.jpg')
                          for s in stems) + '\n')
    print(f'[list] {sp}_{mode}: {len(stems)} images (thresh={thr}) -> {out}')
