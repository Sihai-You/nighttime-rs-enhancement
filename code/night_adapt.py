#!/usr/bin/env python3
"""检测器夜间域自适应（day+night 联合微调）→ 夜间检测增益评测。

动机：增强（SDGSAT 源域 U-Net 与目标域 Zero-DCE）都无法提升真实夜间检测，Zero-DCE 甚至
因过度提亮放大噪声而崩塌（mAP50 0.214→0.0）。根因是检测器只在白天训练，对夜间域无适配。
本脚本把白天训练的 YOLOv8n 在 train_day ∪ train_night 上微调，使其适配夜间域，再评测
test_night 上的检测增益（对照白天专用检测器的 0.2136）。

用法：
  python night_adapt.py --data dv_yolo/data.yaml --luma dv_yolo/luma.json \
      --base_ckpt <day best.pt> --out <abs out> --epochs 30 --batch 16 --device 3 \
      --night_thresh 70 --night_min 5 --day_thresh 110
"""
import os
import json
import argparse
import re

IMG = lambda root, split, s: os.path.join(root, 'images', split, s + '.jpg')


def luma_of(info, s, metric='median'):
    v = info[s]
    return v[metric] if isinstance(v, dict) else v


def stems(splits, split, lo, hi):
    info = splits.get(split, {})
    return sorted(s for s in info if lo <= luma_of(info, s) < hi)


def write_list(path, entries):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(entries) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--luma', required=True)
    ap.add_argument('--base_ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='3')
    ap.add_argument('--night_thresh', type=float, default=70.0)
    ap.add_argument('--night_min', type=float, default=5.0)
    ap.add_argument('--day_thresh', type=float, default=110.0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    os.makedirs(args.out, exist_ok=True)

    dv_root = os.path.dirname(os.path.abspath(args.data))
    splits = json.load(open(args.luma))['splits']

    train_day = stems(splits, 'train', args.day_thresh, 1e9)
    train_night = stems(splits, 'train', args.night_min, args.night_thresh)
    val_day = stems(splits, 'val', args.day_thresh, 1e9)
    test_night = stems(splits, 'test', args.night_min, args.night_thresh)

    print(f'[subset] train_day={len(train_day)} train_night={len(train_night)} '
          f'val_day={len(val_day)} test_night={len(test_night)}', flush=True)

    train_list = [IMG(dv_root, 'train', s) for s in train_day + train_night]
    val_list = [IMG(dv_root, 'val', s) for s in val_day]
    test_list = [IMG(dv_root, 'test', s) for s in test_night]

    lp = os.path.join(args.out, 'lists')
    train_txt = os.path.join(lp, 'train_daynight.txt')
    val_txt = os.path.join(lp, 'val_day.txt')
    test_txt = os.path.join(lp, 'test_night.txt')
    write_list(train_txt, train_list)
    write_list(val_txt, val_list)
    write_list(test_txt, test_list)

    head = open(args.data).read()
    nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
    names = re.search(r'names:\s*(\[.*\])', head).group(1)

    train_yaml = os.path.join(args.out, 'train_daynight.yaml')
    with open(train_yaml, 'w') as f:
        f.write(f"path: {os.path.dirname(train_txt)}\n"
                f"train: {train_txt}\nval: {val_txt}\n"
                f"nc: {nc}\nnames: {names}\n")

    from ultralytics import YOLO
    print(f'[train] fine-tune {args.base_ckpt} on day+night, {args.epochs} epochs', flush=True)
    model = YOLO(args.base_ckpt)
    model.train(data=train_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=0, project=os.path.join(args.out, 'run'), name='adapt',
                exist_ok=True, verbose=True, plots=False, seed=args.seed)

    best = os.path.join(args.out, 'run', 'adapt', 'weights', 'best.pt')
    if not os.path.exists(best):
        # 兼容可能的嵌套
        import glob
        cands = glob.glob(os.path.join(args.out, 'run', '**', 'weights', 'best.pt'), recursive=True)
        best = cands[0] if cands else best
    print(f'[train] best={best}', flush=True)

    # 评测 test_night（raw）
    test_yaml = os.path.join(args.out, 'eval_test_night.yaml')
    with open(test_yaml, 'w') as f:
        f.write(f"path: {os.path.dirname(test_txt)}\n"
                f"train: {test_txt}\nval: {test_txt}\n"
                f"nc: {nc}\nnames: {names}\n")

    det = YOLO(best)
    m = det.val(data=test_yaml, imgsz=args.imgsz, batch=args.batch, device=0,
                split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                name='test_night', exist_ok=True)
    res = {
        'train': f'train_day({len(train_day)}) + train_night({len(train_night)})',
        'val_day': len(val_day), 'test_night': len(test_night),
        'mAP50': round(float(m.box.map50), 4),
        'mAP50-95': round(float(m.box.map), 4),
        'baseline_day_only_detector_mAP50': 0.2136,
        'gain': round(float(m.box.map50) - 0.2136, 4),
    }
    print('\n===== 检测器夜间域自适应增益 =====')
    print(json.dumps(res, indent=2, ensure_ascii=False))
    json.dump(res, open(os.path.join(args.out, 'gain.json'), 'w'), indent=2, ensure_ascii=False)
    print(f'[done] -> {args.out}/gain.json')


if __name__ == '__main__':
    main()
