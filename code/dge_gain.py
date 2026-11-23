#!/usr/bin/env python3
"""W2：检测感知增强（Detection-Guided Enhancement, DGE）。

动机：W1 显示"画质导向"的 Zero-DCE 增强对夜间自适应检测器是负边际价值（mAP50 -78.6%），
因为其曝光控制(E=0.6)等零参考损失把图像拉向过曝/噪声。本脚本改为"检测导向"：冻结夜间自适应
YOLOv8n 检测器，把 v8DetectionLoss 反传回增强网络（复用 DCE 曲线网络），并用温和结构先验
（光照平滑 + 曝光锚点）防止崩溃，训练后在 test_night 上评测边际增益。

关键 API（已验证，ultralytics 8.4.215）：
  m = YOLO(ck).model;  m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
  criterion = m.init_criterion()   # v8DetectionLoss
  m.train() + 冻结 BN/Dropout + p.requires_grad_(False)  # 冻结检测器
  raw = m._predict_once(x)         # 返回 dict {boxes,scores,feats}（train 模式）
  det_loss, _ = criterion(raw, batch)  # batch 只需 batch_idx/cls/bboxes(归一化 xywh)
"""
import os
import sys
import json
import shutil
import argparse
import re
from types import SimpleNamespace

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------- DCE 增强网络（复用 Zero-DCE） ----------------
class DCE(nn.Module):
    """DCE-Net：7 层 3x3 卷积，输出 3 通道曲线参数图 A ∈ (-1,1)。"""
    def __init__(self):
        super().__init__()
        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True))
        self.l1 = conv(3, 32)
        self.l2 = conv(32, 32)
        self.l3 = conv(32, 32)
        self.l4 = conv(32, 32)
        self.l5 = conv(32, 32)
        self.l6 = conv(32, 32)
        self.l7 = nn.Conv2d(32, 3, 3, 1, 1)

    def forward(self, x):
        x = self.l1(x); x = self.l2(x); x = self.l3(x)
        x = self.l4(x); x = self.l5(x); x = self.l6(x)
        return torch.tanh(self.l7(x))

    def enhance(self, x, n_iter=8):
        A = self.forward(x)
        y = x
        for _ in range(n_iter):
            y = y + A * y * (1.0 - y)
        return torch.clamp(y, 0, 1)


class ResEnh(nn.Module):
    """残差增强网络：7 层 3x3 卷积输出残差 R，enh = clip(x + R)。"""
    def __init__(self):
        super().__init__()
        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True))
        self.l1 = conv(3, 32)
        self.l2 = conv(32, 32)
        self.l3 = conv(32, 32)
        self.l4 = conv(32, 32)
        self.l5 = conv(32, 32)
        self.l6 = conv(32, 32)
        self.l7 = nn.Conv2d(32, 3, 3, 1, 1)

    def forward(self, x):
        x = self.l1(x); x = self.l2(x); x = self.l3(x)
        x = self.l4(x); x = self.l5(x); x = self.l6(x)
        return self.l7(x)  # 残差 R

    def enhance(self, x):
        return torch.clamp(x + self.forward(x), 0, 1)


# ---------------- 温和结构先验 ----------------
def illumination_smoothness_loss(A, img):
    gax = A[:, :, :, 1:] - A[:, :, :, :-1]
    gay = A[:, :, 1:, :] - A[:, :, :-1, :]
    gix = img[:, :, :, 1:] - img[:, :, :, :-1]
    giy = img[:, :, 1:, :] - img[:, :, :-1, :]
    wx = torch.exp(-torch.mean(torch.abs(gix), dim=1, keepdim=True))
    wy = torch.exp(-torch.mean(torch.abs(giy), dim=1, keepdim=True))
    return torch.mean(torch.abs(gax) * wx) + torch.mean(torch.abs(gay) * wy)


def exposure_control_loss(enh, E=0.3, patch=16):
    p = F.avg_pool2d(enh, patch)
    return torch.mean(torch.abs(p - E))


# ---------------- 工具 ----------------
def img_path(root, split, s):
    return os.path.join(root, 'images', split, s + '.jpg')


def lbl_path(root, split, s):
    return os.path.join(root, 'labels', split, s + '.txt')


def luma_of(info, s, metric='median'):
    v = info[s]
    return v[metric] if isinstance(v, dict) else v


def night_stems(splits, split, night_min, night_thresh):
    info = splits.get(split, {})
    return sorted(s for s in info if night_min <= luma_of(info, s) < night_thresh)


def load_labels(path):
    boxes = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                boxes.append([float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])])
    return torch.tensor(boxes, dtype=torch.float32) if boxes else torch.empty((0, 5))


# ---------------- 数据集 ----------------
class DGESet(Dataset):
    def __init__(self, img_paths, lbl_paths):
        self.img_paths = img_paths
        self.lbl_paths = lbl_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        im = cv2.imread(self.img_paths[i]).astype(np.float32) / 255.0  # H,W,3 BGR
        x = torch.from_numpy(im).permute(2, 0, 1)  # 3,H,W
        boxes = load_labels(self.lbl_paths[i])      # N,5 (cls,x,y,w,h)
        return x, boxes


def collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    idx_list, cls_list, box_list = [], [], []
    for i, (_, boxes) in enumerate(batch):
        if boxes.shape[0] > 0:
            idx_list.append(torch.full((boxes.shape[0],), i, dtype=torch.float32))
            cls_list.append(boxes[:, 0:1])
            box_list.append(boxes[:, 1:5])
    if idx_list:
        bd = {'batch_idx': torch.cat(idx_list),
              'cls': torch.cat(cls_list),
              'bboxes': torch.cat(box_list)}
    else:
        bd = {'batch_idx': torch.empty(0), 'cls': torch.empty(0, 1), 'bboxes': torch.empty(0, 4)}
    return imgs, bd


def write_list(path, entries):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(entries) + '\n')


def write_yaml(path, lst, nc, names):
    with open(path, 'w') as f:
        f.write(f"path: {os.path.dirname(os.path.abspath(lst))}\n"
                f"train: {lst}\nval: {lst}\n"
                f"nc: {nc}\nnames: {names}\n")


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--luma', required=True)
    ap.add_argument('--det_ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='3')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--n_iter', type=int, default=8)
    ap.add_argument('--lam_det', type=float, default=1.0)
    ap.add_argument('--lam_tv', type=float, default=1.0)
    ap.add_argument('--lam_exp', type=float, default=0.1)
    ap.add_argument('--lam_id', type=float, default=0.0)
    ap.add_argument('--warm_bias', type=float, default=0.0, help='残差增强网络末层 bias 初始化（热启动到目标提亮量）')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--eval_batch', type=int, default=32)
    ap.add_argument('--max_images', type=int, default=None, help='限制训练图数量(子集)')
    ap.add_argument('--dry_run', type=int, default=0, help='只跑 N 步观察损失量级后退出')
    ap.add_argument('--night_thresh', type=float, default=70.0)
    ap.add_argument('--night_min', type=float, default=5.0)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dv_root = os.path.dirname(os.path.abspath(args.data))
    splits = json.load(open(args.luma))['splits']

    # 训练集：train_night + val_night，仅保留有 GT 框的图像
    adapt = night_stems(splits, 'train', args.night_min, args.night_thresh) + \
            night_stems(splits, 'val', args.night_min, args.night_thresh)
    test_night = night_stems(splits, 'test', args.night_min, args.night_thresh)

    tr_imgs, tr_lbls = [], []
    for sp, stems in [('train', night_stems(splits, 'train', args.night_min, args.night_thresh)),
                      ('val', night_stems(splits, 'val', args.night_min, args.night_thresh))]:
        for s in stems:
            lp = lbl_path(dv_root, sp, s)
            if os.path.exists(lp) and load_labels(lp).shape[0] > 0:
                tr_imgs.append(img_path(dv_root, sp, s))
                tr_lbls.append(lp)
    if args.max_images:
        tr_imgs, tr_lbls = tr_imgs[:args.max_images], tr_lbls[:args.max_images]
    print(f'[subset] adapt_night={len(adapt)}  with_boxes={len(tr_imgs)}  test_night={len(test_night)}', flush=True)

    ds = DGESet(tr_imgs, tr_lbls)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4,
                    drop_last=True, collate_fn=collate)

    # 冻结检测器
    from ultralytics import YOLO
    det = YOLO(args.det_ckpt).model
    det.to(device)
    det.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    criterion = det.init_criterion()
    det.train()
    for mod in det.modules():
        if isinstance(mod, (nn.BatchNorm2d, nn.Dropout)):
            mod.eval()
    for p in det.parameters():
        p.requires_grad_(False)

    enhancer = ResEnh().to(device)
    if args.warm_bias != 0.0:
        with torch.no_grad():
            enhancer.l7.bias.data.fill_(args.warm_bias)
        print(f'[init] warm-start residual bias = {args.warm_bias}', flush=True)
    opt = torch.optim.Adam(enhancer.parameters(), lr=args.lr)

    def enhance_with_R(x):
        R = enhancer(x)
        return torch.clamp(x + R, 0, 1), R

    print(f'[train] DGE on {len(tr_imgs)} night images, {args.epochs} epochs, batch {args.batch}', flush=True)

    if args.dry_run:
        print(f'[dry_run] {args.dry_run} steps, observing magnitudes...', flush=True)
        enhancer.train()
        it = iter(dl)
        for step in range(args.dry_run):
            try:
                x, batch = next(it)
            except StopIteration:
                it = iter(dl); x, batch = next(it)
            x = x.to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            enh, R = enhance_with_R(x)
            raw = det._predict_once(enh)
            det_loss, _ = criterion(raw, batch)
            l_det = det_loss.sum() / x.size(0)
            l_tv = illumination_smoothness_loss(R, x)
            l_exp = exposure_control_loss(enh)
            l_id = F.l1_loss(enh, x)
            print(f'[dry_run] step {step}: det={l_det.item():.4f} tv={l_tv.item():.5f} '
                  f'exp={l_exp.item():.4f} id={l_id.item():.4f}', flush=True)
        print('[dry_run] done (no training, no save)', flush=True)
        return

    enhancer.train()
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        run_det = run_tv = run_exp = run_id = 0.0
        for x, batch in dl:
            x = x.to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            enh, R = enhance_with_R(x)
            raw = det._predict_once(enh)
            det_loss, _ = criterion(raw, batch)
            l_det = det_loss.sum() / x.size(0)
            l_tv = illumination_smoothness_loss(R, x)
            l_exp = exposure_control_loss(enh)
            l_id = F.l1_loss(enh, x) if args.lam_id > 0 else torch.zeros((), device=device)
            total = (args.lam_det * l_det + args.lam_tv * l_tv +
                     args.lam_exp * l_exp + args.lam_id * l_id)
            opt.zero_grad()
            total.backward()
            opt.step()
            tot += total.item(); n += 1
            run_det += l_det.item(); run_tv += l_tv.item()
            run_exp += l_exp.item(); run_id += l_id.item()
        print(f'[train] ep {ep}/{args.epochs} loss={tot/n:.4f} '
              f'(det={run_det/n:.4f} tv={run_tv/n:.5f} exp={run_exp/n:.4f} id={run_id/n:.4f})', flush=True)

    ckpt = os.path.join(args.out, 'dge.pt')
    torch.save({'model': enhancer.state_dict()}, ckpt)
    print(f'[train] saved {ckpt}', flush=True)

    # 增强 test_night
    enhancer.eval()
    enh_dir = os.path.join(args.out, 'variants', 'test_night_dge')
    os.makedirs(enh_dir, exist_ok=True)
    with torch.no_grad():
        for i, s in enumerate(test_night):
            im = cv2.imread(img_path(dv_root, 'test', s)).astype(np.float32) / 255.0
            x = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).to(device)
            y = enhancer.enhance(x).squeeze(0).permute(1, 2, 0).cpu().numpy()
            cv2.imwrite(os.path.join(enh_dir, s + '.jpg'), (np.clip(y, 0, 1) * 255).astype(np.uint8))
            if (i + 1) % 1000 == 0:
                print(f'[enhance] {i+1}/{len(test_night)}', flush=True)
    print(f'[enhance] done -> {enh_dir}', flush=True)

    # 复制标签到增强图目录（增强图路径不含 images，ultralytics 无法自动推导标签）
    for s in test_night:
        src = lbl_path(dv_root, 'test', s)
        dst = os.path.join(enh_dir, s + '.txt')
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)

    # 评测 raw vs dge
    head = open(args.data).read()
    nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
    names = re.search(r'names:\s*(\[.*\])', head).group(1)

    raw_list = [img_path(dv_root, 'test', s) for s in test_night]
    dge_list = [os.path.join(enh_dir, s + '.jpg') for s in test_night]

    detv = YOLO(args.det_ckpt)
    results = {}
    for name, lst in [('night_raw', raw_list), ('night_dge', dge_list)]:
        lst_file = os.path.join(args.out, f'{name}.txt')
        write_list(lst_file, lst)
        yaml = os.path.join(args.out, f'{name}.yaml')
        write_yaml(yaml, lst_file, nc, names)
        m = detv.val(data=yaml, imgsz=args.imgsz, batch=args.eval_batch, device=args.device,
                     split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                     name=name, exist_ok=True)
        results[name] = {'n': len(test_night),
                         'mAP50': round(float(m.box.map50), 4),
                         'mAP50-95': round(float(m.box.map), 4)}
        print(f'[eval] {name}: mAP50={results[name]["mAP50"]:.4f} '
              f'mAP50-95={results[name]["mAP50-95"]:.4f}', flush=True)

    base = results['night_raw']['mAP50']
    summary = {
        'method': 'Detection-Guided Enhancement (DGE)',
        'detector': 'night-adapted YOLOv8n',
        'train_images': len(tr_imgs), 'epochs': args.epochs,
        'loss_weights': {'det': args.lam_det, 'tv': args.lam_tv, 'exp': args.lam_exp, 'id': args.lam_id},
        'results': results,
        'gain(dge-raw)': {
            'mAP50': round(results['night_dge']['mAP50'] - base, 4),
            'mAP50-95': round(results['night_dge']['mAP50-95'] - results['night_raw']['mAP50-95'], 4),
            'rel_mAP50_%': round((results['night_dge']['mAP50'] - base) / max(base, 1e-6) * 100, 1),
        },
    }
    print('\n===== W2：检测感知增强边际增益 =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    json.dump(summary, open(os.path.join(args.out, 'dge_gain.json'), 'w'), indent=2, ensure_ascii=False)
    print(f'[done] -> {args.out}/dge_gain.json')


if __name__ == '__main__':
    main()
