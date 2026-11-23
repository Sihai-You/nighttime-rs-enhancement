#!/usr/bin/env python3
"""复用已训练 YOLO 与已构建变体，仅做评测 + 增益表 + 可视化（不重训）。"""
import os
import json
import argparse
import numpy as np
from PIL import Image

from ultralytics import YOLO


def write_yaml(path, img_dir):
    """ultralytics 要求 train/val 键都存在。"""
    with open(path, 'w') as f:
        f.write(f"path: {os.path.dirname(img_dir)}\n"
                f"train: {os.path.basename(img_dir)}\n"
                f"val: {os.path.basename(img_dir)}\n"
                f"nc: 1\nnames: ['vehicle']\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--best', required=True)
    ap.add_argument('--variants_dir', required=True)
    ap.add_argument('--test_img_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--n_vis', type=int, default=8)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    os.makedirs(args.out, exist_ok=True)
    det = YOLO(args.best)

    results = {}
    for name in ('clean', 'low', 'enh'):
        img_dir = os.path.join(args.variants_dir, name, 'images')
        yaml = os.path.join(args.variants_dir, name, 'data.yaml')
        write_yaml(yaml, img_dir)
        m = det.val(data=yaml, imgsz=args.imgsz, batch=args.batch, device=args.device,
                    split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                    name=name, exist_ok=True)
        results[name] = {
            'mAP50': round(float(m.box.map50), 4),
            'mAP50-95': round(float(m.box.map), 4),
            'precision': round(float(m.box.mp), 4),
            'recall': round(float(m.box.mr), 4),
        }
        print(f"[eval] {name}: mAP50={results[name]['mAP50']:.4f} "
              f"mAP50-95={results[name]['mAP50-95']:.4f} P={results[name]['precision']:.4f} "
              f"R={results[name]['recall']:.4f}")

    gain50 = results['enh']['mAP50'] - results['low']['mAP50']
    gain5095 = results['enh']['mAP50-95'] - results['low']['mAP50-95']
    summary = {
        'clean(bright)': results['clean'],
        'low(light)': results['low'],
        'enhanced': results['enh'],
        'gain(enh-low)': {'mAP50': round(gain50, 4), 'mAP50-95': round(gain5095, 4)},
    }
    print('\n===== 增益表 =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(os.path.join(args.out, 'gain.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] gain.json -> {args.out}/gain.json")

    # 可视化：low vs enh 检测框对比
    from ultralytics.utils.plotting import Annotator
    vis_dir = os.path.join(args.out, 'vis')
    os.makedirs(vis_dir, exist_ok=True)
    imgs = sorted(os.listdir(args.test_img_dir))[:args.n_vis]
    for f in imgs:
        stem = os.path.splitext(f)[0]
        panels = []
        for name in ('low', 'enh'):
            p = os.path.join(args.variants_dir, name, 'images', f)
            arr = np.array(Image.open(p).convert('RGB'))
            r = det.predict(p, imgsz=args.imgsz, verbose=False)[0]
            ann = Annotator(arr.copy(), line_width=2)
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                ann.box_label(b, f'{c:.2f}', color=(0, 255, 0))
            panels.append(ann.result())
        panel = np.concatenate(panels, axis=1)
        Image.fromarray(panel).save(os.path.join(vis_dir, f'{stem}_low_vs_enh.png'))
    print(f"[vis] saved {len(imgs)} -> {vis_dir}")


if __name__ == '__main__':
    main()
