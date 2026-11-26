#!/usr/bin/env python3
"""优化实验①（检测域）：VEDAI 合成低光域 DGE vs Zero-DCE 多 seed 统计鲁棒性。

复用 w3_vedai_benchmark 的网络/损失/数据类，对 (method ∈ {zerodce, dge}) 跑 N 个 seed，
输出每个 seed 的 mAP50，用于 mean±std + 配对 t-test。

用法（并行）：
  python opt1_det.py --method zerodce --seeds 0 1 2 --device 4 --out results/opt1_det/zerodce
  python opt1_det.py --method dge --seeds 0 1 2 --device 5 --out results/opt1_det/dge
"""
import os, sys, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from types import SimpleNamespace
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w3_vedai_benchmark as W

DATA_YAML = "/data/lowlight_research/nighttime_remote_sensing/data/vedai/vedai_yolo/data.yaml"
DET_CKPT = "/data/lowlight_research/nighttime_remote_sensing/results/detect_gain/yolo_run/train/weights/best.pt"
PREP = "/data/lowlight_research/nighttime_remote_sensing/results/w3_vedai"


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def enhance_dir(model, device, src, dst, mode):
    os.makedirs(dst, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for f in sorted(os.listdir(src)):
            im = Image.open(os.path.join(src, f)).convert('RGB')
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            if mode == "zerodce":
                y = model.enhance(x)
            else:
                y = torch.clamp(x + model(x), 0, 1)
            y = y.squeeze(0).cpu().permute(1, 2, 0).numpy()
            Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).save(os.path.join(dst, f))


def eval_mAP50(det, img_dir, nc, names, args, name):
    return W.eval_img_dir(det, img_dir, nc, names, args, name)


def run_zerodce_seed(seed, args, device):
    set_seed(seed)
    train_img = os.path.join(PREP, 'train_low', 'images')
    paths = [os.path.join(train_img, f) for f in sorted(os.listdir(train_img))]
    ds = W.NightSet(paths)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)

    model = W.DCE().to(device)
    w = {'spa': 1.0, 'exp': 10.0, 'col': 0.5, 'tv': 20.0}
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for x in dl:
            x = x.to(device)
            A = model(x)
            enh = model.enhance(x)
            l = (w['spa'] * W.spatial_consistency_loss(enh, x)
                 + w['exp'] * W.exposure_control_loss(enh)
                 + w['col'] * W.color_constancy_loss(enh)
                 + w['tv'] * W.illumination_smoothness_loss(A, x))
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item(); n += 1
        if ep % 50 == 0 or ep == args.epochs:
            print(f"[zerodce/seed{seed}] ep {ep}/{args.epochs} loss={tot/n:.5f}", flush=True)
    torch.save({'model': model.state_dict()}, os.path.join(args.out, f'zerodce_seed{seed}.pt'))

    dst = os.path.join(args.out, f'enhanced_seed{seed}', 'images')
    enhance_dir(model, device, os.path.join(PREP, 'variants', 'low', 'images'), dst, 'zerodce')
    # 复制标签
    src_lbl = os.path.join(PREP, 'variants', 'low', 'labels')
    dst_lbl = os.path.join(args.out, f'enhanced_seed{seed}', 'labels')
    os.makedirs(dst_lbl, exist_ok=True)
    for f in sorted(os.listdir(dst)):
        stem = os.path.splitext(f)[0] + '.txt'
        import shutil
        shutil.copy(os.path.join(src_lbl, stem), os.path.join(dst_lbl, stem))
    return dst


def run_dge_seed(seed, args, device):
    set_seed(seed)
    train_img = os.path.join(PREP, 'train_low', 'images')
    train_lbl = os.path.join(PREP, 'train_low', 'labels')
    files = sorted(os.listdir(train_img))
    tr_imgs = [os.path.join(train_img, f) for f in files]
    tr_lbls = [os.path.join(train_lbl, os.path.splitext(f)[0] + '.txt') for f in files]
    ds = W.DGESet(tr_imgs, tr_lbls)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4,
                    drop_last=True, collate_fn=W.collate)

    from ultralytics import YOLO
    det = YOLO(DET_CKPT).model
    det.to(device)
    det.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    criterion = det.init_criterion()
    det.train()
    for mod in det.modules():
        if isinstance(mod, (nn.BatchNorm2d, nn.Dropout)):
            mod.eval()
    for p in det.parameters():
        p.requires_grad_(False)

    enh = W.ResEnh().to(device)
    with torch.no_grad():
        enh.l7.bias.data.fill_(0.15)
    opt = torch.optim.Adam(enh.parameters(), lr=1e-3)
    enh.train()
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for x, batch in dl:
            x = x.to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            R = enh(x)
            enh_img = torch.clamp(x + R, 0, 1)
            raw = det._predict_once(enh_img)
            det_loss, _ = criterion(raw, batch)
            l_det = det_loss.sum() / x.size(0)
            l_tv = W.illumination_smoothness_loss(R, x)
            l_exp = W.exposure_control_loss(enh_img, E=0.3)
            total = 1.0 * l_det + 5.0 * l_tv + 1.0 * l_exp
            opt.zero_grad(); total.backward(); opt.step()
            tot += total.item(); n += 1
        if ep % 50 == 0 or ep == args.epochs:
            print(f"[dge/seed{seed}] ep {ep}/{args.epochs} loss={tot/n:.4f}", flush=True)
    torch.save({'model': enh.state_dict()}, os.path.join(args.out, f'dge_seed{seed}.pt'))

    dst = os.path.join(args.out, f'enhanced_seed{seed}', 'images')
    enhance_dir(enh, device, os.path.join(PREP, 'variants', 'low', 'images'), dst, 'dge')
    src_lbl = os.path.join(PREP, 'variants', 'low', 'labels')
    dst_lbl = os.path.join(args.out, f'enhanced_seed{seed}', 'labels')
    os.makedirs(dst_lbl, exist_ok=True)
    import shutil
    for f in sorted(os.listdir(dst)):
        stem = os.path.splitext(f)[0] + '.txt'
        shutil.copy(os.path.join(src_lbl, stem), os.path.join(dst_lbl, stem))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['zerodce', 'dge'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', type=int, default=4)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    nc, names = W.read_nc_names(DATA_YAML)
    # 统一评测参数
    evargs = SimpleNamespace(out=args.out, imgsz=512, eval_batch=32, device=str(args.device))

    results = []
    for seed in args.seeds:
        if args.method == 'zerodce':
            dst = run_zerodce_seed(seed, args, device)
        else:
            dst = run_dge_seed(seed, args, device)
        from ultralytics import YOLO
        det = YOLO(DET_CKPT)
        m50, m5095 = W.eval_img_dir(det, dst, nc, names, evargs, f'{args.method}_seed{seed}')
        results.append({'seed': seed, 'mAP50': m50, 'mAP50-95': m5095})
        print(f"[{args.method}/seed{seed}] mAP50={m50:.4f} mAP50-95={m5095:.4f}", flush=True)

    with open(os.path.join(args.out, 'seeds.json'), 'w') as f:
        json.dump({'method': args.method, 'seeds': args.seeds, 'results': results},
                  f, indent=2, ensure_ascii=False)
    print('[done]', os.path.join(args.out, 'seeds.json'), flush=True)


if __name__ == '__main__':
    main()
