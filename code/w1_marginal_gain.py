#!/usr/bin/env python3
"""W1：增强对夜间自适应检测器的边际价值评测。

用夜间自适应检测器（day+night 微调，test_night mAP50=0.6565）评测三组：
  raw（基线） / U-Net 增强(SDGSAT 域) / Zero-DCE 增强(目标域自监督)
每组确保标签正确（增强不改变框，复用 raw 标签），输出 marginal gain。

注意：修正 Zero-DCE 此前评测缺失标签导致的 mAP50=0.0 假象。
"""
import os
import json
import shutil
import argparse
import re

IMG = lambda root, split, s: os.path.join(root, 'images', split, s + '.jpg')
LBL = lambda root, split, s: os.path.join(root, 'labels', split, s + '.txt')


def luma_of(info, s, metric='median'):
    v = info[s]
    return v[metric] if isinstance(v, dict) else v


def write_list(path, entries):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(entries) + '\n')


def write_yaml(path, lst, nc, names):
    with open(path, 'w') as f:
        f.write(f"path: {os.path.dirname(os.path.abspath(lst))}\n"
                f"train: {lst}\nval: {lst}\n"
                f"nc: {nc}\nnames: {names}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--luma', required=True)
    ap.add_argument('--det_ckpt', required=True)
    ap.add_argument('--unet_dir', required=True)
    ap.add_argument('--zdc_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--device', default='3')
    ap.add_argument('--night_thresh', type=float, default=70.0)
    ap.add_argument('--night_min', type=float, default=5.0)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    os.makedirs(args.out, exist_ok=True)

    dv_root = os.path.dirname(os.path.abspath(args.data))
    splits = json.load(open(args.luma))['splits']
    test_night = sorted(s for s in splits['test']
                        if args.night_min <= luma_of(splits['test'], s) < args.night_thresh)
    print(f'[subset] test_night={len(test_night)}', flush=True)

    # 确保 Zero-DCE 标签（复用 raw 标签，复制到增强图同目录）
    zdc_label_dir = args.zdc_dir
    copied = 0
    for s in test_night:
        src = LBL(dv_root, 'test', s)
        dst = os.path.join(zdc_label_dir, s + '.txt')
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst); copied += 1
    print(f'[labels] copied {copied} raw labels into zerodce dir', flush=True)

    # 三组图像列表
    raw_list = [IMG(dv_root, 'test', s) for s in test_night]
    unet_list = [os.path.join(args.unet_dir, s + '.jpg') for s in test_night]
    zdc_list = [os.path.join(args.zdc_dir, s + '.jpg') for s in test_night]

    head = open(args.data).read()
    nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
    names = re.search(r'names:\s*(\[.*\])', head).group(1)

    from ultralytics import YOLO
    det = YOLO(args.det_ckpt)
    results = {}
    for name, lst in [('night_raw', raw_list), ('night_unet_enh', unet_list),
                      ('night_zerodce_enh', zdc_list)]:
        lst_file = os.path.join(args.out, f'{name}.txt')
        write_list(lst_file, lst)
        yaml = os.path.join(args.out, f'{name}.yaml')
        write_yaml(yaml, lst_file, nc, names)
        m = det.val(data=yaml, imgsz=args.imgsz, batch=args.batch, device=args.device,
                    split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                    name=name, exist_ok=True)
        results[name] = {'n': len(test_night),
                         'mAP50': round(float(m.box.map50), 4),
                         'mAP50-95': round(float(m.box.map), 4)}
        print(f'[eval] {name}: mAP50={results[name]["mAP50"]:.4f} '
              f'mAP50-95={results[name]["mAP50-95"]:.4f}', flush=True)

    base = results['night_raw']['mAP50']
    summary = {
        'detector': 'night-adapted (day+night fine-tuned)',
        'results': results,
        'marginal_gain_vs_raw': {
            'unet_enh': round(results['night_unet_enh']['mAP50'] - base, 4),
            'zerodce_enh': round(results['night_zerodce_enh']['mAP50'] - base, 4),
        },
        'marginal_gain_rel_%': {
            'unet_enh': round((results['night_unet_enh']['mAP50'] - base) / base * 100, 1),
            'zerodce_enh': round((results['night_zerodce_enh']['mAP50'] - base) / base * 100, 1),
        },
    }
    print('\n===== W1：增强对夜间自适应检测器的边际价值 =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    json.dump(summary, open(os.path.join(args.out, 'w1_gain.json'), 'w'), indent=2, ensure_ascii=False)
    print(f'[done] -> {args.out}/w1_gain.json')


if __name__ == '__main__':
    main()
