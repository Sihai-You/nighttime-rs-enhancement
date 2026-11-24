#!/usr/bin/env python3
"""W4 多光谱融合检测训练+评测（早期融合 4 通道 vs RGB-only vs IR-only）。

单阶段协议（三模态一致，隔离"输入模态"这一变量）:
  YOLOv8n (COCO 预训练) -> 在 train_day ∪ train_night 上微调 30 epoch -> 评测 test_night。

三组:
  rgb    3ch  RGB 可见光（dv_yolo, 对照基线）
  ir     3ch  红外灰度（dv_ir）
  fusion 4ch  [R,G,B,IR]（dv_fusion, W4 目标）

用法:
  python w4_fusion_train.py --mode fusion --root data/dronevehicle/dv_fusion \
      --ext .png --channels 4 --luma data/dronevehicle/dv_yolo/luma.json \
      --out <abs> --epochs 30 --batch 16 --device 4 \
      --ckpt /data/lowlight_research/nighttime_remote_sensing/yolov8n.pt
"""
import os
import json
import glob
import argparse

NAMES = ['car', 'truck', 'bus', 'van', 'freight_car']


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
    ap.add_argument('--mode', choices=['rgb', 'ir', 'fusion'], required=True)
    ap.add_argument('--root', required=True, help='dv_yolo / dv_ir / dv_fusion 目录')
    ap.add_argument('--ext', required=True, help='图像后缀 .jpg / .png')
    ap.add_argument('--channels', type=int, required=True)
    ap.add_argument('--luma', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    ap.add_argument('--ckpt', required=True, help='yolov8n.pt 绝对路径')
    ap.add_argument('--night_thresh', type=float, default=70.0)
    ap.add_argument('--night_min', type=float, default=5.0)
    ap.add_argument('--day_thresh', type=float, default=110.0)
    args = ap.parse_args()

    args.out = os.path.abspath(args.out)
    args.root = os.path.abspath(args.root)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    os.makedirs(args.out, exist_ok=True)

    splits = json.load(open(args.luma))['splits']
    train_day = stems(splits, 'train', args.day_thresh, 1e9)
    train_night = stems(splits, 'train', args.night_min, args.night_thresh)
    val_day = stems(splits, 'val', args.day_thresh, 1e9)
    test_night = stems(splits, 'test', args.night_min, args.night_thresh)

    print(f'[mode={args.mode}] train_day={len(train_day)} train_night={len(train_night)} '
          f'val_day={len(val_day)} test_night={len(test_night)}', flush=True)

    img = lambda split, s: os.path.join(args.root, 'images', split, s + args.ext)
    train_list = [img('train', s) for s in train_day + train_night]
    val_list = [img('val', s) for s in val_day]
    test_list = [img('test', s) for s in test_night]

    lp = os.path.join(args.out, 'lists')
    train_txt = os.path.join(lp, 'train_daynight.txt')
    val_txt = os.path.join(lp, 'val_day.txt')
    test_txt = os.path.join(lp, 'test_night.txt')
    write_list(train_txt, train_list)
    write_list(val_txt, val_list)
    write_list(test_txt, test_list)

    train_yaml = os.path.join(args.out, 'train_daynight.yaml')
    with open(train_yaml, 'w') as f:
        f.write(f'path: {os.path.dirname(train_txt)}\n'
                f'train: {train_txt}\nval: {val_txt}\n'
                f'nc: {len(NAMES)}\nnames: {NAMES}\nchannels: {args.channels}\n')

    from ultralytics import YOLO
    model = YOLO(args.ckpt)
    model.train(data=train_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, cache=True, workers=16,
                project=os.path.join(args.out, 'run'), name='train',
                exist_ok=True, verbose=True, plots=False)

    best = glob.glob(os.path.join(args.out, 'run', '**', 'weights', 'best.pt'), recursive=True)
    best = best[0] if best else None
    print(f'[train] best={best}', flush=True)

    test_yaml = os.path.join(args.out, 'eval_test_night.yaml')
    with open(test_yaml, 'w') as f:
        f.write(f'path: {os.path.dirname(test_txt)}\n'
                f'train: {test_txt}\nval: {test_txt}\n'
                f'nc: {len(NAMES)}\nnames: {NAMES}\nchannels: {args.channels}\n')

    det = YOLO(best)
    m = det.val(data=test_yaml, imgsz=args.imgsz, batch=args.batch, device=args.device,
                split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                name='test_night', exist_ok=True)
    res = {
        'mode': args.mode, 'channels': args.channels,
        'train': f'train_day({len(train_day)}) + train_night({len(train_night)})',
        'val_day': len(val_day), 'test_night': len(test_night),
        'mAP50': round(float(m.box.map50), 4),
        'mAP50-95': round(float(m.box.map), 4),
    }
    print('\n===== W4 结果 =====')
    print(json.dumps(res, indent=2, ensure_ascii=False))
    json.dump(res, open(os.path.join(args.out, 'gain.json'), 'w'), indent=2, ensure_ascii=False)
    print(f'[done] -> {args.out}/gain.json')


if __name__ == '__main__':
    main()
