#!/usr/bin/env python3
"""DroneVehicle 真实夜间数据：增强 -> 检测增益评测。

协议（与 VEDAI 闭环对齐，但用真实夜间而非合成退化）:
  1. 用 DroneVehicle train 中的「白天」子集训练 YOLOv8n 车辆检测器（5 类）；
  2. test 集按亮度拆成「白天 / 夜间」子集；
  3. 夜间子集分别评测：
       night_raw = 原始夜间图像（低光输入）
       night_enh = 微调增强模型增强后的夜间图像
     白天子集作为 clean 参考上限；
  4. 增益 = mAP(night_enh) - mAP(night_raw)，并与 VEDAI 合成结果对比。

亮度阈值：luma < night_thresh 判为夜间；train/val 用 luma >= day_thresh 筛白天。

用法:
  python detect_benchmark_dv.py --data <dv_yolo/data.yaml> --luma <dv_yolo/luma.json> \
      --enhance_ckpt checkpoints/ft_sdgsat/best.pth --out results/detect_gain_dv \
      --epochs 40 --imgsz 640 --batch 16 --device 0 \
      --night_thresh 55 --day_thresh 55
"""
import os
import sys
import json
import shutil
import argparse
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import UNet


# ---------------- 增强模型（与 fine-tune / VEDAI 评测同口径） ----------------
def load_enhancer(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = UNet(in_ch=4, out_ch=3, base_ch=ckpt['base_ch'], bilinear=ckpt['bilinear'],
             use_se=ckpt['se']).to(device)
    m.load_state_dict(ckpt['model'])
    m.eval()
    return m


def rgb_to_bayer4(rgb):
    return np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]], -1)


@torch.no_grad()
def enhance(model, rgb, device):
    """rgb [0,1] float32 [H,W,3] -> enhanced [0,1] [H,W,3]。"""
    gain = float(0.5 / max(np.percentile(rgb, 99), 1e-6))
    x4 = np.clip(rgb_to_bayer4(rgb) * gain, 0, 1)
    t = torch.from_numpy(x4.transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = model(t)
    return np.clip(out.squeeze(0).cpu().numpy().transpose(1, 2, 0), 0, 1)


def save_img(arr, path):
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


# ---------------- 子集列表构建 ----------------
def img_path(dv_root, split, stem):
    return os.path.join(dv_root, 'images', split, stem + '.jpg')


def lbl_path(dv_root, split, stem):
    return os.path.join(dv_root, 'labels', split, stem + '.txt')


def write_list(path, entries):
    with open(path, 'w') as f:
        f.write('\n'.join(entries) + '\n')


def write_yaml(path, val_list, nc, names):
    with open(path, 'w') as f:
        f.write(f"path: {os.path.dirname(os.path.abspath(val_list))}\n"
                f"train: {val_list}\n"      # ultralytics 要求 train+val 键同时存在；val 模式不使用 train
                f"val: {val_list}\n"
                f"nc: {nc}\nnames: {names}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='dv_yolo/data.yaml')
    ap.add_argument('--luma', required=True, help='dv_yolo/luma.json')
    ap.add_argument('--enhance_ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--night_thresh', type=float, default=55.0)
    ap.add_argument('--night_min', type=float, default=0.0,
                    help='排除 median < night_min 的近纯黑夜间图（无内容）；夜间=night_min<=median<night_thresh')
    ap.add_argument('--day_thresh', type=float, default=55.0)
    ap.add_argument('--n_vis', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--det_ckpt', default='',
                    help='已有检测器权重；提供则跳过训练，直接加载评测')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dv_root = os.path.dirname(os.path.abspath(args.data))
    with open(args.luma) as f:
        luma = json.load(f)
    thresh = luma.get('thresh', args.night_thresh)
    splits = luma['splits']

    def luma_of(info, stem, metric='median'):
        v = info[stem]
        return v[metric] if isinstance(v, dict) else v

    def subset(split, mode):
        """mode: 'day' -> median>=thresh; 'night' -> median<thresh。返回 stem 列表。"""
        info = splits.get(split, {})
        if mode == 'night':
            return sorted(s for s in info
                          if args.night_min <= luma_of(info, s) < args.night_thresh)
        return sorted(s for s in info if luma_of(info, s) >= args.day_thresh)

    train_day = subset('train', 'day')
    val_day = subset('val', 'day')
    test_day = subset('test', 'day')
    test_night = subset('test', 'night')
    print(f'[subset] train_day={len(train_day)} val_day={len(val_day)} '
          f'test_day={len(test_day)} test_night={len(test_night)}')
    if not train_day:
        sys.exit('[error] no day train images; lower --day_thresh')
    if not test_night:
        sys.exit('[error] no night test images; raise --night_thresh')

    # 列表文件
    list_dir = os.path.join(args.out, 'lists')
    os.makedirs(list_dir, exist_ok=True)
    write_list(os.path.join(list_dir, 'train_day.txt'),
               [img_path(dv_root, 'train', s) for s in train_day])
    write_list(os.path.join(list_dir, 'val_day.txt'),
               [img_path(dv_root, 'val', s) for s in val_day])
    write_list(os.path.join(list_dir, 'test_day.txt'),
               [img_path(dv_root, 'test', s) for s in test_day])
    write_list(os.path.join(list_dir, 'test_night.txt'),
               [img_path(dv_root, 'test', s) for s in test_night])

    # 训练 yaml：train=train_day.txt, val=val_day.txt
    with open(args.data) as f:
        head = f.read()
    # 解析 nc / names
    import re
    nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
    names = re.search(r'names:\s*(\[.*\])', head).group(1)
    train_yaml = os.path.join(args.out, 'train.yaml')
    with open(train_yaml, 'w') as f:
        f.write(f"path: {list_dir}\n"
                f"train: {os.path.join(list_dir, 'train_day.txt')}\n"
                f"val: {os.path.join(list_dir, 'val_day.txt')}\n"
                f"nc: {nc}\nnames: {names}\n")
    print(f'[yaml] train -> {train_yaml}')

    # 1. 训练或加载 YOLOv8n（白天 train）
    from ultralytics import YOLO
    if args.det_ckpt:
        det = YOLO(args.det_ckpt)
        print(f'[detector] skip training, loaded {args.det_ckpt}')
    else:
        det = YOLO('yolov8n.pt')
        det.train(data=train_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                  project=os.path.join(args.out, 'yolo_run'), name='train', device=args.device,
                  verbose=False, exist_ok=True, seed=args.seed)
        best = os.path.join(args.out, 'yolo_run', 'train', 'weights', 'best.pt')
        print(f'[train] best weight -> {best}')
        det = YOLO(best)

    # 2. 生成夜间增强变体
    enh_dir = os.path.join(args.out, 'variants', 'night_enh')
    os.makedirs(os.path.join(enh_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(enh_dir, 'labels'), exist_ok=True)
    model = load_enhancer(args.enhance_ckpt, device)
    print(f'[enhancer] loaded {args.enhance_ckpt}')
    for i, s in enumerate(test_night):
        src = img_path(dv_root, 'test', s)
        arr = np.array(Image.open(src).convert('RGB'), dtype=np.float32) / 255.0
        en = enhance(model, arr, device)
        save_img(en, os.path.join(enh_dir, 'images', s + '.jpg'))
        shutil.copy(lbl_path(dv_root, 'test', s),
                    os.path.join(enh_dir, 'labels', s + '.txt'))
        if (i + 1) % 200 == 0:
            print(f'[enhance] {i+1}/{len(test_night)}')
    enh_list = os.path.join(list_dir, 'test_night_enh.txt')
    write_list(enh_list, [os.path.join(enh_dir, 'images', s + '.jpg') for s in test_night])
    print(f'[variants] night_enh built for {len(test_night)} images')

    # 3. 评测三组
    evals = {
        'day_clean': os.path.join(list_dir, 'test_day.txt'),
        'night_raw': os.path.join(list_dir, 'test_night.txt'),
        'night_enh': enh_list,
    }
    results = {}
    for name, lst in evals.items():
        yaml = os.path.join(args.out, f'eval_{name}.yaml')
        write_yaml(yaml, lst, nc, names)
        m = det.val(data=yaml, imgsz=args.imgsz, batch=args.batch, device=args.device,
                    split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                    name=name, exist_ok=True)
        results[name] = {
            'n_images': len(open(lst).read().split()),
            'mAP50': round(float(m.box.map50), 4),
            'mAP50-95': round(float(m.box.map), 4),
        }
        print(f'[eval] {name}: n={results[name]["n_images"]} '
              f'mAP50={results[name]["mAP50"]:.4f} mAP50-95={results[name]["mAP50-95"]:.4f}')

    # 4. 增益
    gain50 = results['night_enh']['mAP50'] - results['night_raw']['mAP50']
    gain5095 = results['night_enh']['mAP50-95'] - results['night_raw']['mAP50-95']
    rel50 = gain50 / max(results['night_raw']['mAP50'], 1e-6)
    summary = {
        'dataset': 'DroneVehicle (real nighttime)',
        'night_thresh': args.night_thresh,
        'night_min': args.night_min,
        'day_thresh': args.day_thresh,
        'counts': {'train_day': len(train_day), 'val_day': len(val_day),
                   'test_day': len(test_day), 'test_night': len(test_night)},
        'clean_day_reference': results['day_clean'],
        'night_raw': results['night_raw'],
        'night_enhanced': results['night_enh'],
        'gain(enh-raw)': {'mAP50': round(gain50, 4),
                          'mAP50-95': round(gain5095, 4),
                          'rel_mAP50_%': round(rel50 * 100, 1)},
    }
    print('\n===== DroneVehicle 真实夜间增益表 =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(os.path.join(args.out, 'gain.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'[done] results -> {args.out}/gain.json')

    # 5. 可视化：夜间 raw vs enh 检测框对比
    from ultralytics.utils.plotting import Annotator
    vis_dir = os.path.join(args.out, 'vis')
    os.makedirs(vis_dir, exist_ok=True)
    for s in test_night[:args.n_vis]:
        panels = []
        for tag, p in [('RAW', img_path(dv_root, 'test', s)),
                       ('ENH', os.path.join(enh_dir, 'images', s + '.jpg'))]:
            arr = np.array(Image.open(p).convert('RGB'))
            r = det.predict(p, imgsz=args.imgsz, verbose=False, conf=0.25)[0]
            ann = Annotator(arr, line_width=2)
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                ann.box_label(b, f'{c:.2f}', color=(0, 255, 0))
            panels.append(ann.result())
        Image.fromarray(np.concatenate(panels, axis=1)).save(
            os.path.join(vis_dir, f'{s}_raw_vs_enh.png'))
    print(f'[vis] saved {min(args.n_vis, len(test_night))} comparisons -> {vis_dir}')


if __name__ == '__main__':
    main()
