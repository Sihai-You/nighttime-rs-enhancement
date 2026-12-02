#!/usr/bin/env python3
"""DroneVehicle 真实夜间域 DGE（检测导向增强）→ 夜间检测增益评测。

复用 w3_vedai_benchmark 的 ResEnh / DGESet / collate / 损失 / read_nc_names / eval_img_dir，
把 opt1_det.run_dge_seed 的 DGE 机制从 VEDAI 合成低光域迁移到 DroneVehicle 真实夜间域：

  - 用 luma.json 按 night_adapt.py 口径划分 train_night / test_night（night: night_min<=median<night_thresh）。
  - DGE 训练集 = train_night 中带 GT 框的图像（检测损失直接驱动 ResEnh 学习提亮残差）。
  - 冻结白天 RGB 检测器（best.pt）：det._predict_once(enh) + criterion 算检测损失；
    总损失 = 1.0*det + 5.0*TV(R) + 1.0*exposure(enh, E=0.3)。
  - 增强 test_night → results/dge_gain_dv/variants/dge/images（复制 labels），
    用白天检测器评测 mAP50 / mAP50-95，写入 dge_result.json。

用法：
  python dge_dv.py --epochs 100 --batch 16 --device 0
  （冒烟）python dge_dv.py --epochs 1 --batch 4 --limit_train 8 --limit_test 8 \
      --out results/dge_gain_dv/_smoke --device 0
"""
import os
import sys
import json
import shutil
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from types import SimpleNamespace
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w3_vedai_benchmark as W

ROOT = "/data/lowlight_research/nighttime_remote_sensing"
DATA_YAML = os.path.join(ROOT, "data/dronevehicle/dv_yolo/data.yaml")
LUMA = os.path.join(ROOT, "data/dronevehicle/dv_yolo/luma.json")
DET_CKPT = os.path.join(ROOT, "results/detect_gain_dv/yolo_run/train/weights/best.pt")
DV_ROOT = os.path.dirname(DATA_YAML)

IMG = lambda split, s: os.path.join(DV_ROOT, "images", split, s + ".jpg")
LBL = lambda split, s: os.path.join(DV_ROOT, "labels", split, s + ".txt")


def luma_of(v):
    return v["median"] if isinstance(v, dict) else v


def night_stems(splits, split, night_min, night_thresh):
    info = splits.get(split, {})
    return sorted(s for s in info if night_min <= luma_of(info[s]) < night_thresh)


def enhance_dir(model, device, stems, split, dst):
    os.makedirs(dst, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for s in stems:
            im = Image.open(IMG(split, s)).convert("RGB")
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            y = torch.clamp(x + model(x), 0, 1)
            y = y.squeeze(0).cpu().permute(1, 2, 0).numpy()
            Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).save(os.path.join(dst, s + ".jpg"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results/dge_gain_dv"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--night_min", type=float, default=5.0)
    ap.add_argument("--night_thresh", type=float, default=70.0)
    ap.add_argument("--warm_bias", type=float, default=0.15)
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_test", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = json.load(open(LUMA))["splits"]
    train_night = night_stems(splits, "train", args.night_min, args.night_thresh)
    test_night = night_stems(splits, "test", args.night_min, args.night_thresh)
    print(f"[subset] train_night={len(train_night)} test_night={len(test_night)}", flush=True)

    # DGE 训练集：train_night 中带 GT 框的图像（检测损失需要 GT，过滤纯背景图）
    tr_imgs, tr_lbls = [], []
    for s in train_night:
        lp = LBL("train", s)
        if os.path.getsize(lp) > 0:
            tr_imgs.append(IMG("train", s))
            tr_lbls.append(lp)
    print(f"[dge] train images (with GT) = {len(tr_imgs)}", flush=True)

    if args.limit_train > 0:
        tr_imgs = tr_imgs[:args.limit_train]
        tr_lbls = tr_lbls[:args.limit_train]
        test_night = test_night[:args.limit_test]
    print(f"[dge] after limit: train={len(tr_imgs)} test={len(test_night)}", flush=True)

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
        enh.l7.bias.data.fill_(args.warm_bias)
    opt = torch.optim.Adam(enh.parameters(), lr=args.lr)
    enh.train()
    print(f"[dge] train on {len(tr_imgs)} night images, {args.epochs} epochs, batch {args.batch}, lr {args.lr}", flush=True)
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
        print(f"[dge] ep {ep}/{args.epochs} loss={tot/n:.4f} "
              f"(det={l_det.item():.4f} tv={l_tv.item():.5f} exp={l_exp.item():.4f})", flush=True)
    torch.save({"model": enh.state_dict()}, os.path.join(args.out, "dge.pt"))

    # 增强 test_night
    dst_img = os.path.join(args.out, "variants", "dge", "images")
    dst_lbl = os.path.join(args.out, "variants", "dge", "labels")
    os.makedirs(dst_lbl, exist_ok=True)
    enhance_dir(enh, device, test_night, "test", dst_img)
    for s in test_night:
        shutil.copy(LBL("test", s), os.path.join(dst_lbl, s + ".txt"))
    print(f"[dge] enhanced {len(test_night)} test_night -> {dst_img}", flush=True)

    # 评测（白天检测器）
    nc, names = W.read_nc_names(DATA_YAML)
    evargs = SimpleNamespace(out=args.out, imgsz=args.imgsz, eval_batch=args.eval_batch, device=str(args.device))
    det2 = YOLO(DET_CKPT)
    m50, m5095 = W.eval_img_dir(det2, dst_img, nc, names, evargs, "dge")
    res = {
        "method": "DGE (detection-guided enhancement)",
        "dataset": "DroneVehicle (real nighttime)",
        "detector": DET_CKPT,
        "train_night": len(tr_imgs),
        "test_night": len(test_night),
        "mAP50": m50,
        "mAP50-95": m5095,
        "baseline_raw_mAP50": 0.2136,
        "baseline_zerodce_mAP50": 0.2112,
        "baseline_ir_mAP50": 0.738,
        "baseline_fusion_mAP50": 0.7485,
        "gain_vs_raw": round(m50 - 0.2136, 4),
    }
    out_json = os.path.join(args.out, "dge_result.json")
    print("\n===== DroneVehicle DGE 夜间检测增益 =====")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    json.dump(res, open(out_json, "w"), indent=2, ensure_ascii=False)
    print(f"[done] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
