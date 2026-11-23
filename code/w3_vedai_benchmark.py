#!/usr/bin/env python3
"""W3：VEDAI 合成低光域的增强方法 benchmark（Zero-DCE + DGE）。

目标：把 DroneVehicle 真实夜间域上验证的增强方法（Zero-DCE 画质导向 / DGE 检测导向）
迁移到 VEDAI 合成低光域，与真实夜间域做统一对比，量化"合成 vs 真实"的域差距。

VEDAI 域协议：
  - 检测器：VEDAI clean 白天训练的 YOLOv8n（nc=1, imgsz=512），同 DroneVehicle"白天专用"口径。
  - 合成低光退化：×0.30 压暗 + σ=0.06 高斯噪声（seed=0），与 detect_benchmark.py 一致。
  - 基线 low mAP50=0.0990（已评测）。
  - 方法：Zero-DCE（4 个零参考画质损失，E=0.6）/ DGE（冻结检测器反传 v8DetectionLoss + 温和先验）。

用法（先 prepare，再并行 zerodce / dge）：
  python w3_vedai_benchmark.py --method prepare --data data/vedai/vedai_yolo/data.yaml \
      --out <abs out> --device 5
  python w3_vedai_benchmark.py --method zerodce --data ... --det_ckpt .../best.pt --out ... --device 5
  python w3_vedai_benchmark.py --method dge     --data ... --det_ckpt .../best.pt --out ... --device 7
"""
import os
import sys
import json
import shutil
import argparse
import re
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DARK = 0.30
NOISE = 0.06


# ---------------- 增强网络 ----------------
class DCE(nn.Module):
    """Zero-DCE：7 层 3x3 卷积，输出曲线参数图 A ∈ (-1,1)。"""
    def __init__(self):
        super().__init__()
        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True))
        self.l1 = conv(3, 32); self.l2 = conv(32, 32); self.l3 = conv(32, 32)
        self.l4 = conv(32, 32); self.l5 = conv(32, 32); self.l6 = conv(32, 32)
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
    """残差增强网络：输出残差 R，enh = clip(x + R)。"""
    def __init__(self):
        super().__init__()
        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True))
        self.l1 = conv(3, 32); self.l2 = conv(32, 32); self.l3 = conv(32, 32)
        self.l4 = conv(32, 32); self.l5 = conv(32, 32); self.l6 = conv(32, 32)
        self.l7 = nn.Conv2d(32, 3, 3, 1, 1)

    def forward(self, x):
        x = self.l1(x); x = self.l2(x); x = self.l3(x)
        x = self.l4(x); x = self.l5(x); x = self.l6(x)
        return self.l7(x)

    def enhance(self, x):
        return torch.clamp(x + self.forward(x), 0, 1)


# ---------------- 损失 ----------------
def spatial_consistency_loss(enh, img):
    ig = F.avg_pool2d(img.mean(1, keepdim=True), 4)
    eg = F.avg_pool2d(enh.mean(1, keepdim=True), 4)
    ks = [[[0, 0, 0], [-1, 1, 0], [0, 0, 0]],
          [[0, 0, 0], [0, 1, -1], [0, 0, 0]],
          [[0, -1, 0], [0, 1, 0], [0, 0, 0]],
          [[0, 0, 0], [0, 1, 0], [0, -1, 0]]]
    loss = 0.0
    for k in ks:
        w = torch.tensor(k, dtype=img.dtype, device=img.device).reshape(1, 1, 3, 3)
        di = F.conv2d(ig, w, padding=1)
        de = F.conv2d(eg, w, padding=1)
        loss += torch.mean((de - di).pow(2))
    return loss


def exposure_control_loss(enh, E=0.6, patch=16):
    return torch.mean(torch.abs(F.avg_pool2d(enh, patch) - E))


def color_constancy_loss(enh):
    m = enh.mean(dim=(2, 3))
    mr, mg, mb = m[:, 0], m[:, 1], m[:, 2]
    return (mr - mg).pow(2).mean() + (mg - mb).pow(2).mean() + (mr - mb).pow(2).mean()


def illumination_smoothness_loss(A, img):
    gax = A[:, :, :, 1:] - A[:, :, :, :-1]
    gay = A[:, :, 1:, :] - A[:, :, :-1, :]
    gix = img[:, :, :, 1:] - img[:, :, :, :-1]
    giy = img[:, :, 1:, :] - img[:, :, :-1, :]
    wx = torch.exp(-torch.mean(torch.abs(gix), dim=1, keepdim=True))
    wy = torch.exp(-torch.mean(torch.abs(giy), dim=1, keepdim=True))
    return torch.mean(torch.abs(gax) * wx) + torch.mean(torch.abs(gay) * wy)


# ---------------- 数据 ----------------
def degrade(rgb, rng):
    x = rgb * DARK + rng.normal(0, NOISE, rgb.shape).astype(np.float32)
    return np.clip(x, 0, 1)


def load_labels(path):
    boxes = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                boxes.append([float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])])
    return torch.tensor(boxes, dtype=torch.float32) if boxes else torch.empty((0, 5))


class NightSet(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert('RGB')
        x = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(x.transpose(2, 0, 1))


class DGESet(Dataset):
    def __init__(self, img_paths, lbl_paths):
        self.img_paths = img_paths
        self.lbl_paths = lbl_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        im = Image.open(self.img_paths[i]).convert('RGB')
        x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)
        boxes = load_labels(self.lbl_paths[i])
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
        bd = {'batch_idx': torch.cat(idx_list), 'cls': torch.cat(cls_list),
              'bboxes': torch.cat(box_list)}
    else:
        bd = {'batch_idx': torch.empty(0), 'cls': torch.empty(0, 1), 'bboxes': torch.empty(0, 4)}
    return imgs, bd


# ---------------- prepare：生成合成 low 图像 + 复制标签 ----------------
def make_low_split(src_img, src_lbl, dst_img, dst_lbl, rng):
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)
    files = sorted(os.listdir(src_img))
    for f in files:
        stem = os.path.splitext(f)[0]
        arr = np.array(Image.open(os.path.join(src_img, f)).convert('RGB'), dtype=np.float32) / 255.0
        low = degrade(arr, rng)
        Image.fromarray((low * 255).astype(np.uint8)).save(os.path.join(dst_img, f))
        shutil.copy(os.path.join(src_lbl, stem + '.txt'), os.path.join(dst_lbl, stem + '.txt'))
    return len(files)


def read_nc_names(data_yaml):
    head = open(data_yaml).read()
    nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
    names = re.search(r'names:\s*(\[.*\])', head).group(1)
    return nc, names


# ---------------- 评测 ----------------
def eval_img_dir(det, img_dir, nc, names, args, name):
    yaml = os.path.join(os.path.dirname(img_dir), 'data.yaml')
    with open(yaml, 'w') as f:
        f.write(f"path: {os.path.dirname(img_dir)}\ntrain: images\nval: images\n"
                f"nc: {nc}\nnames: {names}\n")
    m = det.val(data=yaml, imgsz=args.imgsz, batch=args.eval_batch, device=args.device,
                split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                name=name, exist_ok=True)
    return round(float(m.box.map50), 4), round(float(m.box.map), 4)


# ---------------- Zero-DCE ----------------
def run_zerodce(args, device, rng):
    train_img = os.path.join(args.out, 'train_low', 'images')
    train_paths = [os.path.join(train_img, f) for f in sorted(os.listdir(train_img))]
    ds = NightSet(train_paths)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)

    model = DCE().to(device)
    w = {'spa': 1.0, 'exp': 10.0, 'col': 0.5, 'tv': 20.0}
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    print(f'[zerodce] train on {len(train_paths)} low images, {args.epochs} epochs', flush=True)
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for x in dl:
            x = x.to(device)
            A = model(x)
            enh = model.enhance(x)
            l_spa = spatial_consistency_loss(enh, x)
            l_exp = exposure_control_loss(enh)
            l_col = color_constancy_loss(enh)
            l_tv = illumination_smoothness_loss(A, x)
            loss = w['spa'] * l_spa + w['exp'] * l_exp + w['col'] * l_col + w['tv'] * l_tv
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        if ep % 10 == 0 or ep == args.epochs:
            print(f'[zerodce] ep {ep}/{args.epochs} loss={tot/n:.5f} '
                  f'(spa={l_spa.item():.4f} exp={l_exp.item():.4f} '
                  f'col={l_col.item():.4f} tv={l_tv.item():.4f})', flush=True)
    torch.save({'model': model.state_dict()}, os.path.join(args.out, 'zerodce.pt'))

    # 增强 test_low
    model.eval()
    src = os.path.join(args.out, 'variants', 'low', 'images')
    dst = os.path.join(args.out, 'variants', 'zerodce', 'images')
    os.makedirs(dst, exist_ok=True)
    with torch.no_grad():
        for f in sorted(os.listdir(src)):
            im = Image.open(os.path.join(src, f)).convert('RGB')
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            y = model.enhance(x).squeeze(0).cpu().permute(1, 2, 0).numpy()
            Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).save(os.path.join(dst, f))
    # 复制标签
    dst_lbl = os.path.join(args.out, 'variants', 'zerodce', 'labels')
    os.makedirs(dst_lbl, exist_ok=True)
    src_lbl = os.path.join(args.out, 'variants', 'low', 'labels')
    for f in sorted(os.listdir(dst)):
        shutil.copy(os.path.join(src_lbl, os.path.splitext(f)[0] + '.txt'),
                    os.path.join(dst_lbl, os.path.splitext(f)[0] + '.txt'))
    print(f'[zerodce] enhanced -> {dst}', flush=True)


# ---------------- DGE ----------------
def run_dge(args, device):
    train_img = os.path.join(args.out, 'train_low', 'images')
    train_lbl = os.path.join(args.out, 'train_low', 'labels')
    files = sorted(os.listdir(train_img))
    tr_imgs = [os.path.join(train_img, f) for f in files]
    tr_lbls = [os.path.join(train_lbl, os.path.splitext(f)[0] + '.txt') for f in files]

    ds = DGESet(tr_imgs, tr_lbls)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4,
                    drop_last=True, collate_fn=collate)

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
        print(f'[dge] warm-start residual bias = {args.warm_bias}', flush=True)
    opt = torch.optim.Adam(enhancer.parameters(), lr=args.lr)

    print(f'[dge] train on {len(tr_imgs)} low images, {args.epochs} epochs', flush=True)
    enhancer.train()
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        run_det = run_tv = run_exp = 0.0
        for x, batch in dl:
            x = x.to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            R = enhancer(x)
            enh = torch.clamp(x + R, 0, 1)
            raw = det._predict_once(enh)
            det_loss, _ = criterion(raw, batch)
            l_det = det_loss.sum() / x.size(0)
            l_tv = illumination_smoothness_loss(R, x)
            l_exp = exposure_control_loss(enh, E=args.exp_E)
            total = args.lam_det * l_det + args.lam_tv * l_tv + args.lam_exp * l_exp
            opt.zero_grad(); total.backward(); opt.step()
            tot += total.item(); n += 1
            run_det += l_det.item(); run_tv += l_tv.item(); run_exp += l_exp.item()
        print(f'[dge] ep {ep}/{args.epochs} loss={tot/n:.4f} '
              f'(det={run_det/n:.4f} tv={run_tv/n:.5f} exp={run_exp/n:.4f})', flush=True)
    torch.save({'model': enhancer.state_dict()}, os.path.join(args.out, 'dge.pt'))

    # 增强 test_low
    enhancer.eval()
    src = os.path.join(args.out, 'variants', 'low', 'images')
    dst = os.path.join(args.out, 'variants', 'dge', 'images')
    os.makedirs(dst, exist_ok=True)
    with torch.no_grad():
        for f in sorted(os.listdir(src)):
            im = Image.open(os.path.join(src, f)).convert('RGB')
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            y = enhancer.enhance(x).squeeze(0).cpu().permute(1, 2, 0).numpy()
            Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).save(os.path.join(dst, f))
    dst_lbl = os.path.join(args.out, 'variants', 'dge', 'labels')
    os.makedirs(dst_lbl, exist_ok=True)
    src_lbl = os.path.join(args.out, 'variants', 'low', 'labels')
    for f in sorted(os.listdir(dst)):
        shutil.copy(os.path.join(src_lbl, os.path.splitext(f)[0] + '.txt'),
                    os.path.join(dst_lbl, os.path.splitext(f)[0] + '.txt'))
    print(f'[dge] enhanced -> {dst}', flush=True)


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['prepare', 'zerodce', 'dge'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--det_ckpt', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='5')
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--eval_batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--warm_bias', type=float, default=0.15)
    ap.add_argument('--lam_det', type=float, default=1.0)
    ap.add_argument('--lam_tv', type=float, default=5.0)
    ap.add_argument('--lam_exp', type=float, default=1.0)
    ap.add_argument('--exp_E', type=float, default=0.3)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(0)

    root = os.path.dirname(os.path.abspath(args.data))
    nc, names = read_nc_names(args.data)

    if args.method == 'prepare':
        # 生成 train_low（训练 Zero-DCE/DGE 用）
        n_tr = make_low_split(os.path.join(root, 'images', 'train'),
                              os.path.join(root, 'labels', 'train'),
                              os.path.join(args.out, 'train_low', 'images'),
                              os.path.join(args.out, 'train_low', 'labels'), rng)
        # 生成 test_low（评测基线）
        n_te = make_low_split(os.path.join(root, 'images', 'test'),
                              os.path.join(root, 'labels', 'test'),
                              os.path.join(args.out, 'variants', 'low', 'images'),
                              os.path.join(args.out, 'variants', 'low', 'labels'), rng)
        print(f'[prepare] train_low={n_tr}  test_low={n_te}  -> {args.out}', flush=True)
        return

    from ultralytics import YOLO
    det = YOLO(args.det_ckpt)

    if args.method == 'zerodce':
        run_zerodce(args, device, rng)
        variant = 'zerodce'
    else:
        run_dge(args, device)
        variant = 'dge'

    # 评测 low 基线 + 该方法增强
    results = {}
    for name, sub in [('low', 'low'), (variant, variant)]:
        img_dir = os.path.join(args.out, 'variants', sub, 'images')
        m50, m5095 = eval_img_dir(det, img_dir, nc, names, args, name)
        results[name] = {'n': len(sorted(os.listdir(img_dir))), 'mAP50': m50, 'mAP50-95': m5095}
        print(f'[eval] {name}: mAP50={m50:.4f}  mAP50-95={m5095:.4f}', flush=True)

    base = results['low']['mAP50']
    summary = {
        'method': 'Zero-DCE (quality-guided)' if variant == 'zerodce' else 'DGE (detection-guided)',
        'detector': 'VEDAI clean-trained YOLOv8n',
        'results': results,
        'gain(vs-low)': {
            'mAP50': round(results[variant]['mAP50'] - base, 4),
            'mAP50-95': round(results[variant]['mAP50-95'] - results['low']['mAP50-95'], 4),
            'rel_mAP50_%': round((results[variant]['mAP50'] - base) / max(base, 1e-6) * 100, 1),
        },
    }
    out_json = os.path.join(args.out, f'w3_vedai_{variant}.json')
    print('\n===== W3 VEDAI ' + variant + ' =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    json.dump(summary, open(out_json, 'w'), indent=2, ensure_ascii=False)
    print(f'[done] -> {out_json}')


if __name__ == '__main__':
    main()
