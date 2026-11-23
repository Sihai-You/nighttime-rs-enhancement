#!/usr/bin/env python3
"""DroneVehicle -> YOLO 格式（RGB 模态，5 类，裁掉 100px 白边到 640x512）。

DroneVehicle 每个 split 的 zip 结构:
  {split}/{split}img/      IR 图像  (00001.jpg ...)
  {split}/{split}imgr/     RGB 图像
  {split}/{split}label/    IR 标注 (xml)
  {split}/{split}labelr/   RGB 标注 (xml)

图像原始 840x712，四周各有 100px 白边 -> 裁成 640x512，标注坐标减 100。
标注: PASCAL VOC XML，<object> 含 <name> 与 <polygon>(x1..x4,y1..y4 旋转框四角)。
取四角 AABB，裁剪平移后归一化。

类别归一化 (数据集有拼写错误):
  car, truck, bus, van, freight_car
  'feright car' / 'feright_car' / 'freight car' -> freight_car

额外输出: {out_dir}/night_luma.json  记录 test 集每张图的平均亮度，供筛选夜间子集。

用法:
  python prepare_dronevehicle.py --root <解压后的 DroneVehicle 根目录> \
      --out <输出 YOLO 目录> [--splits train val test] [--night_thresh 55]
"""
import os
import re
import json
import shutil
import argparse
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image

# 5 个标准类别（顺序即 class id）
CLASSES = ['car', 'truck', 'bus', 'van', 'freight_car']

# 数据集中出现的拼写 -> 标准名
NAME_MAP = {
    'car': 'car',
    'truck': 'truck',
    'bus': 'bus',
    'van': 'van',
    'feright car': 'freight_car',
    'feright_car': 'freight_car',
    'freight car': 'freight_car',
    'freight_car': 'freight_car',
}

BORDER = 100           # 四周白边宽度
CROP_W, CROP_H = 640, 512   # 840-200, 712-200


def parse_xml(path):
    """解析一个 XML，返回 [(cls_idx, x1, y1, x2, y2), ...]，坐标为裁剪后 640x512 像素。"""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return []
    objs = []
    for o in root.findall('object'):
        name = (o.findtext('name') or '').strip().lower()
        cls = NAME_MAP.get(name)
        if cls is None:
            continue
        poly = o.find('polygon')
        if poly is not None:
            try:
                xs = [float(poly.find(f'x{i}').text) for i in (1, 2, 3, 4)]
                ys = [float(poly.find(f'y{i}').text) for i in (1, 2, 3, 4)]
            except (AttributeError, TypeError, ValueError):
                continue
        else:
            bb = o.find('bndbox')
            if bb is None:
                continue
            try:
                xs = [float(bb.find(t).text) for t in ('xmin', 'xmax')]
                ys = [float(bb.find(t).text) for t in ('ymin', 'ymax')]
            except (AttributeError, TypeError, ValueError):
                continue
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        # 裁剪白边：坐标平移
        x1 -= BORDER; x2 -= BORDER
        y1 -= BORDER; y2 -= BORDER
        # 裁剪到画面内
        x1 = max(0.0, x1); y1 = max(0.0, y1)
        x2 = min(float(CROP_W), x2); y2 = min(float(CROP_H), y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        objs.append((CLASSES.index(cls), x1, y1, x2, y2))
    return objs


def split_dirs(root, split, modality='rgb'):
    """返回该 split 的 (img_dir, lbl_dir)。
    modality='rgb' -> {split}img / {split}label   （彩色可见光，增强模型用这个）
    modality='ir'  -> {split}imgr / {split}labelr （灰度红外）
    注意：DroneVehicle 中带 'r' 后缀的是 IR，不是 RGB！
    """
    suf = '' if modality == 'rgb' else 'r'
    candidates = [
        os.path.join(root, split, f'{split}img{suf}'),
        os.path.join(root, f'{split}img{suf}'),
    ]
    img_dir = next((d for d in candidates if os.path.isdir(d)), None)
    lbl_candidates = [
        os.path.join(root, split, f'{split}label{suf}'),
        os.path.join(root, f'{split}label{suf}'),
    ]
    lbl_dir = next((d for d in lbl_candidates if os.path.isdir(d)), None)
    return img_dir, lbl_dir


def process_split(root, split, out_dir, night_thresh, modality='rgb'):
    """处理一个 split，返回 {stem: {'mean':..,'median':..}}（亮度 0-255）。"""
    img_dir, lbl_dir = split_dirs(root, split, modality)
    if img_dir is None or lbl_dir is None:
        print(f'[skip] split={split} modality={modality}: cannot find img/label under {root}')
        return None
    imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    print(f'[{split}] {modality} images={len(imgs)}  img_dir={img_dir}')

    os.makedirs(os.path.join(out_dir, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'labels', split), exist_ok=True)

    n_obj = 0
    n_empty = 0
    luma_info = {}
    for f in imgs:
        stem = os.path.splitext(f)[0]
        lbl_path = os.path.join(lbl_dir, stem + '.xml')
        objs = parse_xml(lbl_path) if os.path.exists(lbl_path) else []
        # 裁剪白边并保存
        src = os.path.join(img_dir, f)
        im = Image.open(src).convert('RGB')
        w, h = im.size
        if w != CROP_W + 2 * BORDER or h != CROP_H + 2 * BORDER:
            left = (w - CROP_W) // 2; top = (h - CROP_H) // 2
            im = im.crop((left, top, left + CROP_W, top + CROP_H))
        else:
            im = im.crop((BORDER, BORDER, BORDER + CROP_W, BORDER + CROP_H))
        dst_img = os.path.join(out_dir, 'images', split, stem + '.jpg')
        im.save(dst_img, quality=95)

        # 亮度统计（所有 split 都算）：mean 易被车灯/眩光拉高，median 更适合判夜间
        arr = np.asarray(im, dtype=np.float32)
        gray = arr.mean(axis=2)
        luma_info[stem] = {'mean': round(float(gray.mean()), 3),
                           'median': round(float(np.median(gray)), 3)}

        # 写 YOLO 标签
        lines = []
        for (cls, x1, y1, x2, y2) in objs:
            cx = (x1 + x2) / 2 / CROP_W
            cy = (y1 + y2) / 2 / CROP_H
            bw = (x2 - x1) / CROP_W
            bh = (y2 - y1) / CROP_H
            lines.append(f'{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
        with open(os.path.join(out_dir, 'labels', split, stem + '.txt'), 'w') as fp:
            fp.write('\n'.join(lines))
        n_obj += len(objs)
        if not objs:
            n_empty += 1
    print(f'[{split}] objects={n_obj}  empty_images={n_empty}')
    return luma_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='解压后的 DroneVehicle 根目录（含 train/val/test 子目录）')
    ap.add_argument('--out', required=True, help='输出 YOLO 数据集目录')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--modality', default='rgb', choices=['rgb', 'ir'],
                    help='rgb=彩色可见光(*img/*label), ir=灰度红外(*imgr/*labelr)')
    ap.add_argument('--night_thresh', type=float, default=70.0,
                    help='median 亮度(0-255)低于该值判为夜间（仅打印统计，阈值以下游为准）')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    # 增量合并：保留已有 split 的亮度记录，避免重复处理
    all_luma = {}
    existing = os.path.join(args.out, 'luma.json')
    if os.path.exists(existing):
        try:
            all_luma = json.load(open(existing)).get('splits', {})
            print(f'[luma] loaded existing splits: {list(all_luma)}')
        except Exception:
            pass
    for split in args.splits:
        info = process_split(args.root, split, args.out, args.night_thresh, args.modality)
        if info is not None:
            all_luma[split] = info

    # data.yaml
    yaml = (
        f"path: {os.path.abspath(args.out)}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    with open(os.path.join(args.out, 'data.yaml'), 'w') as f:
        f.write(yaml)

    # 各 split 亮度分布 + 夜间统计（用 median 判夜间）
    for split, info in all_luma.items():
        vals = np.array([v['median'] if isinstance(v, dict) else v for v in info.values()])
        n_night = int((vals < args.night_thresh).sum())
        print(f'[luma] {split}: n={len(vals)} night(median<{args.night_thresh})={n_night} '
              f'p10={np.percentile(vals,10):.1f} p50={np.percentile(vals,50):.1f} '
              f'p90={np.percentile(vals,90):.1f}')
    with open(os.path.join(args.out, 'luma.json'), 'w') as f:
        json.dump({'thresh': args.night_thresh, 'splits': all_luma}, f, indent=1)
    print(f'[done] YOLO dataset -> {args.out}  (luma saved to luma.json)')


if __name__ == '__main__':
    main()
