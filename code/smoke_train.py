#!/usr/bin/env python3
"""冒烟测试：用 val_day 训练 YOLOv8n 2 个 epoch，验证 list 数据管线 + 5 类。"""
import os, sys, json, re
import numpy as np

DV = '/data/lowlight_research/nighttime_remote_sensing/data/dronevehicle/dv_yolo'
LUMA = os.path.join(DV, 'luma.json')
OUT = '/data/lowlight_research/nighttime_remote_sensing/results/smoke_dv'
os.makedirs(OUT, exist_ok=True)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

with open(LUMA) as f:
    splits = json.load(f)['splits']
val = splits['val']
# val 全白天，取前 400 张做训练集，后 100 张做 val（仅验证管线）
keys = sorted(val)
tr, va = keys[:400], keys[400:500]
def ip(s): return os.path.join(DV, 'images', 'val', s + '.jpg')

list_dir = os.path.join(OUT, 'lists'); os.makedirs(list_dir, exist_ok=True)
open(f'{list_dir}/tr.txt', 'w').write('\n'.join(ip(s) for s in tr) + '\n')
open(f'{list_dir}/va.txt', 'w').write('\n'.join(ip(s) for s in va) + '\n')

with open(os.path.join(DV, 'data.yaml')) as f:
    head = f.read()
nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
names = re.search(r'names:\s*(\[.*\])', head).group(1)
with open(f'{OUT}/smoke.yaml', 'w') as f:
    f.write(f"path: {list_dir}\ntrain: {list_dir}/tr.txt\nval: {list_dir}/va.txt\n"
            f"nc: {nc}\nnames: {names}\n")
print(f'[smoke] train={len(tr)} val={len(va)} nc={nc} names={names}')

from ultralytics import YOLO
det = YOLO('yolov8n.pt')
det.train(data=f'{OUT}/smoke.yaml', epochs=2, imgsz=640, batch=16,
          project=f'{OUT}/yolo_run', name='train', device='0',
          verbose=True, exist_ok=True, seed=0)
print('[smoke] TRAIN OK ->', f'{OUT}/yolo_run/train/weights/best.pt')
# 快速 val 确认能出 mAP
m = det.val(data=f'{OUT}/smoke.yaml', imgsz=640, batch=16, device='0', split='val', verbose=False)
print('[smoke] VAL mAP50=', round(float(m.box.map50), 4), 'mAP50-95=', round(float(m.box.map), 4))
print('[smoke] ALL GOOD')
