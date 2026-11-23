#!/usr/bin/env python3
"""训练 YOLOv8n on DroneVehicle 指定 day 子集列表，保存 best.pt。
用法: python train_dv.py --train_list <txt> --val_list <txt> --out <dir> --epochs N --data_yaml <dv_yolo/data.yaml>
"""
import os, re, argparse
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--train_list', required=True)
ap.add_argument('--val_list', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--data_yaml', required=True)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--imgsz', type=int, default=640)
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--device', default='0')
args = ap.parse_args()

with open(args.data_yaml) as f:
    head = f.read()
nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
names = re.search(r'names:\s*(\[.*\])', head).group(1)
list_dir = os.path.dirname(os.path.abspath(args.train_list))
yaml = os.path.join(args.out, 'train.yaml')
os.makedirs(args.out, exist_ok=True)
with open(yaml, 'w') as f:
    f.write(f"path: {list_dir}\ntrain: {os.path.abspath(args.train_list)}\n"
            f"val: {os.path.abspath(args.val_list)}\nnc: {nc}\nnames: {names}\n")
print(f'[train] yaml={yaml} nc={nc}')
ntr = len(open(args.train_list).read().split())
nva = len(open(args.val_list).read().split())
print(f'[train] train_imgs={ntr} val_imgs={nva} epochs={args.epochs}')

det = YOLO('yolov8n.pt')
det.train(data=yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
          project=os.path.join(args.out, 'yolo_run'), name='train', device=args.device,
          verbose=False, exist_ok=True, seed=0)
best = os.path.join(args.out, 'yolo_run', 'train', 'weights', 'best.pt')
m = det.val(data=yaml, imgsz=args.imgsz, batch=args.batch, device=args.device,
            split='val', verbose=False)
print(f'[train] DONE best={best}  val_mAP50={float(m.box.map50):.4f} mAP50-95={float(m.box.map):.4f}')
