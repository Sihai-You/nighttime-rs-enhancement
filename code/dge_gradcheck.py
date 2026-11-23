import os, json, torch, cv2, numpy as np
from types import SimpleNamespace
from ultralytics import YOLO
import torch.nn as nn

DEV = 'cuda:6'
root = '/data/lowlight_research/nighttime_remote_sensing/data/dronevehicle/dv_yolo'
splits = json.load(open(root + '/luma.json'))['splits']

def load_labels(p):
    out = []
    for line in open(p):
        a = line.split()
        if len(a) >= 5:
            out.append([float(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4])])
    return out

class DCE(nn.Module):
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

ck = '/data/lowlight_research/nighttime_remote_sensing/results/detect_gain_dv/yolo_run/train/weights/best.pt'
m = YOLO(ck).model.to(DEV)
torch.cuda.set_device(DEV)
m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
crit = m.init_criterion()
m.train()
for mod in m.modules():
    if isinstance(mod, (nn.BatchNorm2d, nn.Dropout)):
        mod.eval()
for p in m.parameters():
    p.requires_grad_(False)

# build a batch of 4 night images with boxes
stems = sorted(s for s in splits['train'] if 5 <= splits['train'][s]['median'] < 70)
sel = []
for s in stems:
    b = load_labels(f'{root}/labels/train/{s}.txt')
    if b:
        sel.append((s, b))
    if len(sel) >= 4:
        break

enh = DCE().to(DEV)
imgs, batch_idx, cls, bbox = [], [], [], []
for i, (s, boxes) in enumerate(sel):
    im = cv2.imread(f'{root}/images/train/{s}.jpg').astype(np.float32) / 255.0
    imgs.append(torch.from_numpy(im).permute(2, 0, 1))
    for b in boxes:
        cls.append([b[0]]); bbox.append(b[1:5]); batch_idx.append(i)

x = torch.stack(imgs).to(DEV)
bd = {'batch_idx': torch.tensor(batch_idx, device=DEV, dtype=torch.float32),
      'cls': torch.tensor(cls, device=DEV),
      'bboxes': torch.tensor(bbox, device=DEV)}

A = enh(x)
y = x
for _ in range(8):
    y = y + A * y * (1 - y)
y = torch.clamp(y, 0, 1)

raw = m._predict_once(y)
det_loss, _ = crit(raw, bd)
l_det = det_loss.sum() / x.size(0)
l_det.backward()

# grad stats
tot = 0.0
n = 0
for p in enh.parameters():
    if p.grad is not None:
        tot += p.grad.abs().sum().item(); n += p.numel()
print('det loss (per-image):', round(l_det.item(), 4))
print('A mean/std:', round(A.mean().item(), 4), round(A.std().item(), 4))
print('enh mean (vs raw):', round(y.mean().item(), 4), '(raw)', round(x.mean().item(), 4))
print('total grad abs sum:', round(tot, 6), ' mean per param:', round(tot / max(n, 1), 8))
# check gradient on A (output of enhancer)
print('A.grad mean abs:', round(A.grad.abs().mean().item(), 8))
