import os, json, sys, torch, cv2, numpy as np
from types import SimpleNamespace
from ultralytics import YOLO

DEV = 'cuda:5'
root = '/data/lowlight_research/nighttime_remote_sensing/data/dronevehicle/dv_yolo'
splits = json.load(open(root + '/luma.json'))['splits']

def night_stems(sp):
    info = splits[sp]
    return sorted(s for s in info if 5 <= info[s]['median'] < 70)

def load_labels(p):
    out = []
    for line in open(p):
        a = line.split()
        if len(a) >= 5:
            out.append([float(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4])])
    return out

ck = sys.argv[1] if len(sys.argv) > 1 else '/data/lowlight_research/nighttime_remote_sensing/results/night_adapt_dv/run/adapt/weights/best.pt'
m = YOLO(ck).model.to(DEV)
torch.cuda.set_device(DEV)
m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
crit = m.init_criterion()
m.train()
for mod in m.modules():
    if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Dropout)):
        mod.eval()
for p in m.parameters():
    p.requires_grad_(False)

stems = night_stems('test')
print('n test night', len(stems))
# sample 200 images with boxes
sel = []
for s in stems:
    boxes = load_labels(f'{root}/labels/test/{s}.txt')
    if boxes:
        sel.append((s, boxes))
    if len(sel) >= 200:
        break

def det_loss_of(imgs):
    # imgs: list of (3,H,W) tensors
    xs = []
    batch_idx, cls, bbox = [], [], []
    for i, im in enumerate(imgs):
        xs.append(im)
        for b in sel_boxes[i]:
            cls.append([b[0]]); bbox.append(b[1:5]); batch_idx.append(i)
    x = torch.stack(xs).to(DEV)
    bd = {'batch_idx': torch.tensor(batch_idx, device=DEV, dtype=torch.float32),
          'cls': torch.tensor(cls, device=DEV),
          'bboxes': torch.tensor(bbox, device=DEV)}
    with torch.no_grad():
        raw = m._predict_once(x)
        loss, _ = crit(raw, bd)
    return loss.sum().item() / len(imgs)

sel_boxes = [b for _, b in sel]
paths = [f'{root}/images/test/{s}.jpg' for s, _ in sel]

def load_norm(p):
    im = cv2.imread(p).astype(np.float32) / 255.0
    return torch.from_numpy(im).permute(2, 0, 1)

imgs = [load_norm(p) for p in paths]
print('raw det loss:', round(det_loss_of(imgs), 4))
for name, fn in [('x*1.5', lambda t: torch.clamp(t*1.5, 0, 1)),
                 ('x*2.0', lambda t: torch.clamp(t*2.0, 0, 1)),
                 ('x+0.15', lambda t: torch.clamp(t+0.15, 0, 1)),
                 ('x+0.25', lambda t: torch.clamp(t+0.25, 0, 1)),
                 ('gamma(x,0.5)', lambda t: t**0.5)]:
    print(name, 'det loss:', round(det_loss_of([fn(t) for t in imgs]), 4))
