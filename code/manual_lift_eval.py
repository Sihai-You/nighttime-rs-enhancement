import os, json, re, shutil, sys
import numpy as np, cv2

# 手动加性提亮基线：验证 headroom 分析（加性提亮降低检测损失）能否转化为 mAP 增益
root = '/data/lowlight_research/nighttime_remote_sensing/data/dronevehicle/dv_yolo'
splits = json.load(open(root + '/luma.json'))['splits']
out = '/data/lowlight_research/nighttime_remote_sensing/results/manual_lift_dv'
os.makedirs(out, exist_ok=True)
det_ckpt = '/data/lowlight_research/nighttime_remote_sensing/results/detect_gain_dv/yolo_run/train/weights/best.pt'

test_night = sorted(s for s in splits['test'] if 5 <= splits['test'][s]['median'] < 70)
print('test_night', len(test_night))

head = open(root + '/data.yaml').read()
nc = int(re.search(r'nc:\s*(\d+)', head).group(1))
names = re.search(r'names:\s*(\[.*\])', head).group(1)

lifts = {'raw': 0.0, 'lift_015': 0.15, 'lift_020': 0.20, 'lift_025': 0.25}

for name, b in lifts.items():
    d = os.path.join(out, 'variants', f'test_night_{name}')
    os.makedirs(d, exist_ok=True)
    for i, s in enumerate(test_night):
        im = cv2.imread(f'{root}/images/test/{s}.jpg').astype(np.float32) / 255.0
        y = np.clip(im + b, 0, 1)
        cv2.imwrite(os.path.join(d, s + '.jpg'), (y * 255).astype(np.uint8))
        lp = f'{root}/labels/test/{s}.txt'
        if os.path.exists(lp):
            shutil.copy(lp, os.path.join(d, s + '.txt'))
    print('built', name, flush=True)

from ultralytics import YOLO
detv = YOLO(det_ckpt)
res = {}
for name in lifts:
    lst = os.path.join(out, f'{name}.txt')
    with open(lst, 'w') as f:
        d = os.path.join(out, 'variants', f'test_night_{name}')
        f.write('\n'.join(os.path.join(d, s + '.jpg') for s in test_night) + '\n')
    yaml = os.path.join(out, f'{name}.yaml')
    with open(yaml, 'w') as f:
        f.write(f'path: {out}\ntrain: {lst}\nval: {lst}\nnc: {nc}\nnames: {names}\n')
    m = detv.val(data=yaml, imgsz=640, batch=32, device='6', split='val', verbose=False,
                 project=os.path.join(out, 'eval'), name=name, exist_ok=True)
    res[name] = {'mAP50': round(float(m.box.map50), 4), 'mAP50-95': round(float(m.box.map), 4)}
    print(f'{name}: mAP50={res[name]["mAP50"]:.4f}', flush=True)

json.dump({'results': res}, open(os.path.join(out, 'manual_lift.json'), 'w'), indent=2)
print(json.dumps(res, indent=2))
