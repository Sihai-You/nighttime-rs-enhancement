#!/usr/bin/env python3
"""VEDAI-512 -> YOLO 格式转换（单类 vehicle）。

VEDAI 结构：
  Annotations512/Annotations512/%08d.txt   每行: cx cy angle cat f1 f2 x1 y1 x2 y2 x3 y3 x4 y4
  Vehicules512/Vehicules512/*.png           图像（RGB 与 IR 不同命名）

本脚本：
  1. 自动识别 RGB（可见光）图像命名（排除 IR）；
  2. 解析旋转框四角点 -> 轴对齐 AABB -> YOLO 归一化框；
  3. 随机划分 train/val/test（或按 fold01 划分）；
  4. 输出 YOLO 目录结构 + data.yaml。

用法:
  python prepare_vedai.py --ann_dir <.../Annotations512/Annotations512> \
      --img_dir <.../Vehicules512/Vehicules512> --out_dir <.../vedai_yolo>
"""
import os
import shutil
import argparse
import numpy as np
from PIL import Image


def parse_ann_line(line):
    """返回 (cls, xmin, ymin, xmax, ymax) 像素坐标。全部归为单类 0。

    VEDAI 单图标注格式（14 字段）：
        cx cy angle cat flag1 flag2 x1 x2 x3 x4 y1 y2 y3 y4
    注意：角点是「4 个 x 坐标」后接「4 个 y 坐标」，并非 x,y 交替。
    """
    p = line.strip().split()
    if len(p) < 14:
        return None
    xs = [float(p[6]), float(p[7]), float(p[8]), float(p[9])]
    ys = [float(p[10]), float(p[11]), float(p[12]), float(p[13])]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax - xmin < 2 or ymax - ymin < 2:
        return None
    return 0, xmin, ymin, xmax, ymax


def discover_rgb_images(img_dir):
    """列出所有 png，按 VEDAI 命名识别 RGB 与 IR。返回 {id: 文件名}。

    VEDAI 命名：`%08d_co.png`（RGB 可见光）与 `%08d_ir.png`（红外）。
    id 为去掉 `_co`/`_ir` 后缀的 8 位数字（与标注文件名 `%08d.txt` 对应）。
    """
    files = sorted(os.listdir(img_dir))
    pngs = [f for f in files if f.lower().endswith('.png')]
    rgb, ir = {}, {}
    for f in pngs:
        stem = os.path.splitext(f)[0]
        low = stem.lower()
        if low.endswith('_co'):
            rgb[stem[:-3]] = f
        elif low.endswith('_ir'):
            ir[stem[:-3]] = f
        else:
            rgb[stem] = f  # 回退：无后缀视为 RGB
    return rgb, ir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann_dir', required=True)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--val_ratio', type=float, default=0.15)
    ap.add_argument('--test_ratio', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    rgb, ir = discover_rgb_images(args.img_dir)
    print(f"[discover] RGB images: {len(rgb)}, IR images: {len(ir)}")
    if not rgb:
        # 回退：若没有 ir 命名区分，则所有 png 都是 RGB
        rgb = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.img_dir)) if f.lower().endswith('.png')}
        print(f"[discover] fallback: treating all {len(rgb)} png as RGB")

    # 只保留有标注的 RGB 图像
    ids = []
    for i, fname in rgb.items():
        ann = os.path.join(args.ann_dir, i + '.txt')
        if os.path.exists(ann):
            ids.append(i)
    ids = sorted(ids)
    print(f"[data] RGB images with annotations: {len(ids)}")

    # 解析标注，统计
    boxes = {}  # id -> list of (cls, x1,y1,x2,y2)
    n_obj = 0
    empty = 0
    for i in ids:
        objs = []
        with open(os.path.join(args.ann_dir, i + '.txt')) as f:
            for line in f:
                r = parse_ann_line(line)
                if r is None:
                    continue
                objs.append(r)
        boxes[i] = objs
        n_obj += len(objs)
        if not objs:
            empty += 1
    print(f"[data] total objects: {n_obj}, images w/o objects: {empty}")

    # 划分
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ids))
    n_val = int(len(ids) * args.val_ratio)
    n_test = int(len(ids) * args.test_ratio)
    test_idx = set(perm[:n_test].tolist())
    val_idx = set(perm[n_test:n_test + n_val].tolist())
    splits = {}
    for k, i in enumerate(ids):
        if k in test_idx:
            splits[i] = 'test'
        elif k in val_idx:
            splits[i] = 'val'
        else:
            splits[i] = 'train'
    print(f"[split] train={sum(1 for v in splits.values() if v=='train')} "
          f"val={sum(1 for v in splits.values() if v=='val')} "
          f"test={sum(1 for v in splits.values() if v=='test')}")

    # 写入 YOLO 目录
    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(args.out_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out_dir, 'labels', split), exist_ok=True)

    for i in ids:
        split = splits[i]
        src = os.path.join(args.img_dir, rgb[i])
        dst = os.path.join(args.out_dir, 'images', split, i + '.png')
        shutil.copy(src, dst)
        # 读取尺寸（转 RGB 确保可被 YOLO 读取）
        im = Image.open(dst)
        W, H = im.size
        lines = []
        for (cls, x1, y1, x2, y2) in boxes[i]:
            cx = (x1 + x2) / 2 / W
            cy = (y1 + y2) / 2 / H
            w = (x2 - x1) / W
            h = (y2 - y1) / H
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        with open(os.path.join(args.out_dir, 'labels', split, i + '.txt'), 'w') as f:
            f.write('\n'.join(lines))

    # data.yaml
    yaml = (
        f"path: {os.path.abspath(args.out_dir)}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 1\n"
        f"names: ['vehicle']\n"
    )
    with open(os.path.join(args.out_dir, 'data.yaml'), 'w') as f:
        f.write(yaml)
    print(f"[done] YOLO dataset -> {args.out_dir}")


if __name__ == '__main__':
    main()
