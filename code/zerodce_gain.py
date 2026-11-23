#!/usr/bin/env python3
"""目标域零参考自监督增强适配（Zero-DCE）→ 检测增益评测。

动机：现有 U-Net 增强器在 SDGSAT 夜光源域微调，迁移到 DroneVehicle 真实夜间(机载 RGB)
时增强净增益约零（域差距）。本脚本在 DroneVehicle 夜间无配对数据上从头训练 Zero-DCE 曲线
增强网络，使增强适配目标域，再评测检测 mAP 增益。

协议：
  1. 从 luma.json 取夜间子集（median 在 [night_min, night_thresh)）：
     - 适配集 = train_night + val_night（不泄露 test）
     - 评测集 = test_night
  2. 训练 Zero-DCE（DCE-Net + 4 个零参考损失：空间一致性/曝光控制/颜色恒常/光照平滑）。
  3. 增强 test_night，用已有 RGB 白天训练的 YOLOv8n 检测器评测 raw vs zerodce。
  4. 写出 gain.json。

用法：
  python zerodce_gain.py --data dv_yolo/data.yaml --luma dv_yolo/luma.json \
      --det_ckpt <best.pt> --out <abs out> --epochs 100 --batch 16 --device 0 \
      --night_thresh 70 --night_min 5
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ---------------- Zero-DCE 模型 ----------------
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
        """x∈[0,1] BCHW -> 增强图∈[0,1]。同一 A 迭代 n 次。"""
        A = self.forward(x)
        y = x
        for _ in range(n_iter):
            y = y + A * y * (1.0 - y)
        return torch.clamp(y, 0, 1)


# ---------------- 四个零参考损失 ----------------
def spatial_consistency_loss(enh, img):
    """保持相邻像素差异与输入一致（4 方向，先均值+下采样）。"""
    ig = F.avg_pool2d(img.mean(1, keepdim=True), 4)
    eg = F.avg_pool2d(enh.mean(1, keepdim=True), 4)
    ks = [[[0, 0, 0], [-1, 1, 0], [0, 0, 0]],   # left
          [[0, 0, 0], [0, 1, -1], [0, 0, 0]],   # right
          [[0, -1, 0], [0, 1, 0], [0, 0, 0]],   # up
          [[0, 0, 0], [0, 1, 0], [0, -1, 0]]]   # down
    loss = 0.0
    for k in ks:
        w = torch.tensor(k, dtype=img.dtype, device=img.device).reshape(1, 1, 3, 3)
        di = F.conv2d(ig, w, padding=1)
        de = F.conv2d(eg, w, padding=1)
        loss += torch.mean((de - di).pow(2))
    return loss


def exposure_control_loss(enh, E=0.6, patch=16):
    p = F.avg_pool2d(enh, patch)
    return torch.mean(torch.abs(p - E))


def color_constancy_loss(enh):
    m = enh.mean(dim=(2, 3))            # [B,3]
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


# ---------------- 数据集 ----------------
class NightSet(Dataset):
    def __init__(self, paths, size=None):
        self.paths = paths
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert('RGB')
        if self.size is not None:
            im = im.resize(self.size)
        x = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(x.transpose(2, 0, 1))


# ---------------- 工具 ----------------
def img_path(dv_root, split, stem):
    return os.path.join(dv_root, 'images', split, stem + '.jpg')


def luma_of(info, stem, metric='median'):
    v = info[stem]
    return v[metric] if isinstance(v, dict) else v


def night_stems(splits, split, night_min, night_thresh):
    info = splits.get(split, {})
    return sorted(s for s in info if night_min <= luma_of(info, s) < night_thresh)


def write_list(path, entries):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(entries) + '\n')


def write_eval_yaml(path, lst, nc, names):
    with open(path, 'w') as f:
        f.write(f"path: {os.path.dirname(os.path.abspath(lst))}\n"
                f"train: {lst}\n"
                f"val: {lst}\n"
                f"nc: {nc}\nnames: {names}\n")


# ---------------- 训练 ----------------
def train(model, loader, device, epochs, weights):
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    for ep in range(1, epochs + 1):
        tot = 0.0; n = 0
        for x in loader:
            x = x.to(device)
            A = model(x)
            enh = model.enhance(x)
            l_spa = spatial_consistency_loss(enh, x)
            l_exp = exposure_control_loss(enh)
            l_col = color_constancy_loss(enh)
            l_tv = illumination_smoothness_loss(A, x)
            loss = (weights['spa'] * l_spa + weights['exp'] * l_exp +
                    weights['col'] * l_col + weights['tv'] * l_tv)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        if ep % 10 == 0 or ep == epochs:
            print(f'[train] ep {ep}/{epochs} loss={tot/n:.5f} '
                  f'(spa={l_spa.item():.4f} exp={l_exp.item():.4f} '
                  f'col={l_col.item():.4f} tv={l_tv.item():.4f})', flush=True)


# ---------------- 增强 ----------------
@torch.no_grad()
def enhance_dir(model, device, stems, src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for i, s in enumerate(stems):
        im = Image.open(os.path.join(src_dir, s + '.jpg')).convert('RGB')
        x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = model.enhance(x).squeeze(0).cpu().permute(1, 2, 0).numpy()
        Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).save(os.path.join(dst_dir, s + '.jpg'))
        if (i + 1) % 500 == 0:
            print(f'[enhance] {i+1}/{len(stems)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--luma', required=True)
    ap.add_argument('--det_ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--night_thresh', type=float, default=70.0)
    ap.add_argument('--night_min', type=float, default=5.0)
    ap.add_argument('--train_size', type=int, default=None, help='训练分辨率，默认原图')
    ap.add_argument('--n_iter', type=int, default=8)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dv_root = os.path.dirname(os.path.abspath(args.data))
    splits = json.load(open(args.luma))['splits']

    adapt = night_stems(splits, 'train', args.night_min, args.night_thresh) + \
            night_stems(splits, 'val', args.night_min, args.night_thresh)
    test_night = night_stems(splits, 'test', args.night_min, args.night_thresh)
    print(f'[subset] adapt(train+val night)={len(adapt)}  test_night={len(test_night)}', flush=True)

    # 训练数据路径
    train_paths = [img_path(dv_root, 'train', s) for s in
                   night_stems(splits, 'train', args.night_min, args.night_thresh)]
    train_paths += [img_path(dv_root, 'val', s) for s in
                    night_stems(splits, 'val', args.night_min, args.night_thresh)]
    size = (args.train_size, args.train_size) if args.train_size else None
    ds = NightSet(train_paths, size=size)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)

    model = DCE().to(device)
    weights = {'spa': 1.0, 'exp': 10.0, 'col': 0.5, 'tv': 20.0}
    print(f'[train] start Zero-DCE on {len(train_paths)} night images, {args.epochs} epochs', flush=True)
    train(model, dl, device, args.epochs, weights)
    ckpt_path = os.path.join(args.out, 'zerodce.pt')
    torch.save({'model': model.state_dict()}, ckpt_path)
    print(f'[train] saved {ckpt_path}', flush=True)

    # 增强 test_night
    model.eval()
    src_dir = os.path.join(dv_root, 'images', 'test')
    enh_dir = os.path.join(args.out, 'variants', 'test_night_zerodce')
    enhance_dir(model, device, test_night, src_dir, enh_dir)
    print(f'[enhance] done -> {enh_dir}', flush=True)

    # 评测：raw vs zerodce
    import re
    head = open(args.data).read()
    nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
    names = re.search(r'names:\s*(\[.*\])', head).group(1)

    raw_list = os.path.join(args.out, 'lists', 'test_night_raw.txt')
    zdc_list = os.path.join(args.out, 'lists', 'test_night_zerodce.txt')
    write_list(raw_list, [img_path(dv_root, 'test', s) for s in test_night])
    write_list(zdc_list, [os.path.join(enh_dir, s + '.jpg') for s in test_night])

    from ultralytics import YOLO
    det = YOLO(args.det_ckpt)
    results = {}
    for name, lst in [('night_raw', raw_list), ('night_zerodce', zdc_list)]:
        yaml = os.path.join(args.out, f'eval_{name}.yaml')
        write_eval_yaml(yaml, lst, nc, names)
        m = det.val(data=yaml, imgsz=args.imgsz, batch=args.batch, device=args.device,
                    split='val', verbose=False, project=os.path.join(args.out, 'eval'),
                    name=name, exist_ok=True)
        results[name] = {'n_images': len(test_night),
                         'mAP50': round(float(m.box.map50), 4),
                         'mAP50-95': round(float(m.box.map), 4)}
        print(f'[eval] {name}: mAP50={results[name]["mAP50"]:.4f} '
              f'mAP50-95={results[name]["mAP50-95"]:.4f}', flush=True)

    gain50 = results['night_zerodce']['mAP50'] - results['night_raw']['mAP50']
    gain5095 = results['night_zerodce']['mAP50-95'] - results['night_raw']['mAP50-95']
    summary = {
        'method': 'Zero-DCE target-domain self-supervised adaptation',
        'adapt_images': len(train_paths), 'test_night': len(test_night),
        'night_raw': results['night_raw'], 'night_zerodce': results['night_zerodce'],
        'gain(zerodce-raw)': {'mAP50': round(gain50, 4),
                              'mAP50-95': round(gain5095, 4),
                              'rel_mAP50_%': round(gain50 / max(results['night_raw']['mAP50'], 1e-6) * 100, 1)},
    }
    print('\n===== Zero-DCE 目标域适配增益表 =====')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    json.dump(summary, open(os.path.join(args.out, 'gain.json'), 'w'), indent=2, ensure_ascii=False)
    print(f'[done] -> {args.out}/gain.json')


if __name__ == '__main__':
    main()
