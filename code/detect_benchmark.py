#!/usr/bin/env python3
"""夜间遥感增强 -> 目标检测增益闭环评测。

协议：
  1. 在 VEDAI-512 clean（白昼可见光）train 上训练 YOLOv8n 车辆检测器；
  2. 对 test 集做合成低光退化（×0.30 压暗 + σ=0.06 噪声，与 fine-tune 口径一致）；
  3. 用微调后的遥感增强模型对退化图像做增强；
  4. 分别在 clean / low-light / enhanced 三种 test 集上评测 mAP，输出增益表。

指标：mAP50、mAP50-95；增益 = mAP(enhanced) - mAP(low)。

用法:
  python detect_benchmark.py --data <vedai_yolo/data.yaml> \
      --enhance_ckpt <checkpoints/ft_sdgsat/best.pth> --out <results/detect_gain> \
      --epochs 60 --imgsz 512 --batch 16 --n_vis 6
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


# ---------------- 增强模型 ----------------
def load_enhancer(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = UNet(in_ch=4, out_ch=3, base_ch=ckpt['base_ch'], bilinear=ckpt['bilinear'],
             use_se=ckpt['se']).to(device)
    m.load_state_dict(ckpt['model'])
    m.eval()
    return m


def rgb_to_bayer4(rgb):
    return np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]], -1)


def degrade(rgb, dark=0.30, noise=0.06, rng=None):
    x = rgb * dark + rng.normal(0, noise, rgb.shape).astype(np.float32)
    return np.clip(x, 0, 1)


@torch.no_grad()
def enhance(model, rgb, device):
    """rgb [0,1] float32 [H,W,3] -> enhanced sRGB [0,1] [H,W,3]。输入口径同 fine-tune。"""
    gain = float(0.5 / max(np.percentile(rgb, 99), 1e-6))
    x4 = np.clip(rgb_to_bayer4(rgb) * gain, 0, 1)
    t = torch.from_numpy(x4.transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = model(t)
    return np.clip(out.squeeze(0).cpu().numpy().transpose(1, 2, 0), 0, 1)


def save_img(arr, path):
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


# ---------------- 数据集变体构建 ----------------
def build_variants(test_img_dir, test_lbl_dir, out_dir, model, device, rng):
    """复制 clean 测试集；生成 low（退化）与 enh（退化->增强）两种图像变体。"""
    imgs = sorted(os.listdir(test_img_dir))
    for name in ('clean', 'low', 'enh'):
        os.makedirs(os.path.join(out_dir, name, 'images'), exist_ok=True)
        os.makedirs(os.path.join(out_dir, name, 'labels'), exist_ok=True)
    for f in imgs:
        arr = np.array(Image.open(os.path.join(test_img_dir, f)).convert('RGB'),
                       dtype=np.float32) / 255.0
        # clean
        shutil.copy(os.path.join(test_img_dir, f), os.path.join(out_dir, 'clean', 'images', f))
        # low
        low = degrade(arr, rng=rng)
        save_img(low, os.path.join(out_dir, 'low', 'images', f))
        # enh
        en = enhance(model, low, device)
        save_img(en, os.path.join(out_dir, 'enh', 'images', f))
        # labels (三套共用同一份标注)
        lbl = os.path.join(test_lbl_dir, os.path.splitext(f)[0] + '.txt')
        for name in ('clean', 'low', 'enh'):
            shutil.copy(lbl, os.path.join(out_dir, name, 'labels',
                                          os.path.splitext(f)[0] + '.txt'))
    print(f"[variants] built clean/low/enh for {len(imgs)} test images")
    return imgs


def write_yaml(path, img_dir):
    with open(path, 'w') as f:
        f.write(f"path: {os.path.dirname(img_dir)}\ntrain: {os.path.basename(img_dir)}\nval: {os.path.basename(img_dir)}\n"
                f"nc: 1\nnames: ['vehicle']\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--enhance_ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--n_vis', type=int, default=6)
    ap.add_argument('--device', default='0')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 路径解析（data.yaml 位于 vedai_yolo/，train 在 images/train）
    root = os.path.dirname(os.path.abspath(args.data))
    test_img_dir = os.path.join(root, 'images', 'test')
    test_lbl_dir = os.path.join(root, 'labels', 'test')
    print(f"[paths] root={root} test_img={test_img_dir}")

    # 增强模型
    model = load_enhancer(args.enhance_ckpt, device)
    print(f"[enhancer] loaded {args.enhance_ckpt}")

    # 1. 训练 YOLOv8n（clean train）
    from ultralytics import YOLO
    det = YOLO('yolov8n.pt')
    det.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
              project=os.path.join(args.out, 'yolo_run'), name='train', device=args.device,
              verbose=False, exist_ok=True)
    best = os.path.join(args.out, 'yolo_run', 'train', 'weights', 'best.pt')
    print(f"[train] best weight -> {best}")

    # 2. 构建测试变体
    build_variants(test_img_dir, test_lbl_dir, os.path.join(args.out, 'variants'),
                   model, device, rng)

    # 3. 评测三种变体
    results = {}
    for name in ('clean', 'low', 'enh'):
        img_dir = os.path.join(args.out, 'variants', name, 'images')
        yaml = os.path.join(args.out, 'variants', name, 'data.yaml')
        write_yaml(yaml, img_dir)
        m = det.val(data=yaml, imgsz=args.imgsz, batch=args.batch, device=args.device,
                    split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                    name=name, exist_ok=True)
        results[name] = {
            'mAP50': round(float(m.box.map50), 4),
            'mAP50-95': round(float(m.box.map), 4),
        }
        print(f"[eval] {name}: mAP50={results[name]['mAP50']:.4f} "
              f"mAP50-95={results[name]['mAP50-95']:.4f}")

    # 4. 增益
    gain50 = results['enh']['mAP50'] - results['low']['mAP50']
    gain5095 = results['enh']['mAP50-95'] - results['low']['mAP50-95']
    results['gain'] = {'mAP50': round(gain50, 4), 'mAP50-95': round(gain5095, 4)}
    summary = {
        'clean': results['clean'],
        'low': results['low'],
        'enhanced': results['enh'],
        'gain(enh-low)': results['gain'],
    }
    print('\n===== 增益表 =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(os.path.join(args.out, 'gain.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] results -> {args.out}/gain.json")

    # 5. 可视化对比图（n_vis 张）
    from ultralytics.utils.plotting import Annotator
    vis_dir = os.path.join(args.out, 'vis')
    os.makedirs(vis_dir, exist_ok=True)
    # 取 clean test 图，绘制 low/enh 检测框对比
    imgs = sorted(os.listdir(test_img_dir))[:args.n_vis]
    # 用增强后的检测结果做可视化（简化：直接调用 predict 取框）
    for f in imgs:
        stem = os.path.splitext(f)[0]
        panels = []
        for name in ('low', 'enh'):
            p = os.path.join(args.out, 'variants', name, 'images', f)
            arr = Image.open(p).convert('RGB')
            arr_np = np.array(arr)
            r = det.predict(p, imgsz=args.imgsz, verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            ann = Annotator(arr_np, line_width=2)
            for b, c in zip(boxes, confs):
                ann.box_label(b, f'{c:.2f}', color=(0, 255, 0))
            panels.append(ann.result())
        panel = np.concatenate(panels, axis=1)
        Image.fromarray(panel).save(os.path.join(vis_dir, f'{stem}_low_vs_enh.png'))
    print(f"[vis] saved {len(imgs)} comparison images -> {vis_dir}")


if __name__ == '__main__':
    main()
