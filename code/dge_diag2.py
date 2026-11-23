import torch, inspect
from types import SimpleNamespace
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

DEV = 'cuda:5'
ck = '/data/lowlight_research/nighttime_remote_sensing/results/night_adapt_dv/run/adapt/weights/best.pt'
m = YOLO(ck).model
m.to(DEV)
torch.cuda.set_device(DEV)

print('=== parse_output source ===')
print(inspect.getsource(v8DetectionLoss.parse_output))
print('=== loss source ===')
print(inspect.getsource(v8DetectionLoss.loss))
print('=== preprocess source ===')
print(inspect.getsource(v8DetectionLoss.preprocess))

# fix hyp
m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
criterion = m.init_criterion()
print('criterion.hyp:', criterion.hyp)

# freeze BN/dropout, set train mode (Detect head must be in training mode to output dict)
m.train()
for mod in m.modules():
    if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Dropout)):
        mod.eval()

x = torch.randn(1, 3, 640, 512, device=DEV, requires_grad=True)
raw = m._predict_once(x)
print('raw type:', type(raw), 'keys:', list(raw.keys()))
print('boxes', raw['boxes'].shape, 'scores', raw['scores'].shape, 'feats len', len(raw['feats']))

# build a fake batch: one image, one box (class 0, center box)
batch = {
    'batch_idx': torch.tensor([0], device=DEV),
    'cls': torch.tensor([[0.0]], device=DEV),
    'bboxes': torch.tensor([[0.5, 0.5, 0.4, 0.4]], device=DEV),  # xywh normalized
}
loss, loss_items = criterion(raw, batch)
print('loss (3-elem):', loss.detach().cpu().tolist(), 'loss_items:', loss_items)
total = loss.sum()
total.backward()
print('x.grad is None?', x.grad is None)
if x.grad is not None:
    print('x.grad abs sum:', x.grad.abs().sum().item())
