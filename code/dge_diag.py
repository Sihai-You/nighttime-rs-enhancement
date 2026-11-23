import torch, inspect, json
import ultralytics
print('ultralytics', ultralytics.__version__)
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG, DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss

DEV = 'cuda:5'
ck = '/data/lowlight_research/nighttime_remote_sensing/results/night_adapt_dv/run/adapt/weights/best.pt'
m = YOLO(ck).model
m.to(DEV)
torch.cuda.set_device(DEV)

print('=== m.args ===')
print('type(m.args):', type(m.args))
if isinstance(m.args, dict):
    print('m.args keys:', list(m.args.keys()))
else:
    print('hasattr box:', hasattr(m.args, 'box'))
    print('box/cls/dfl:', getattr(m.args,'box',None), getattr(m.args,'cls',None), getattr(m.args,'dfl',None))

print()
print('=== v8DetectionLoss.__init__ source ===')
print(inspect.getsource(v8DetectionLoss.__init__))

print()
print('=== v8DetectionLoss.__call__ source ===')
print(inspect.getsource(v8DetectionLoss.__call__))

print()
print('=== init_criterion source ===')
print(inspect.getsource(type(m).init_criterion))

print()
print('=== _predict_once source ===')
print(inspect.getsource(type(m)._predict_once))

x = torch.randn(1,3,640,512, device=DEV)

print('=== eval forward ===')
m.eval()
with torch.no_grad():
    out = m._predict_once(x)
print('type:', type(out))
if isinstance(out, dict):
    print('dict keys:', list(out.keys()))
    for k,v in out.items():
        print(' key', k, type(v), getattr(v,'shape',None))
elif isinstance(out, (tuple,list)):
    print('len', len(out))
    for i,o in enumerate(out):
        print(' elem', i, type(o), getattr(o,'shape',None))
else:
    print('shape', out.shape)

print()
print('=== train forward (freeze BN) ===')
m.train()
for mod in m.modules():
    if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Dropout)):
        mod.eval()
x = torch.randn(1,3,640,512, device=DEV)
raw = m._predict_once(x)
print('type:', type(raw))
if isinstance(raw, dict):
    print('dict keys:', list(raw.keys()))
    for k,v in raw.items():
        print(' key', k, type(v), getattr(v,'shape',None))
elif isinstance(raw, (tuple,list)):
    print('len', len(raw))
    for i,o in enumerate(raw):
        print(' elem', i, type(o), getattr(o,'shape',None))
else:
    print('shape', raw.shape)

print()
print('=== criterion ===')
criterion = m.init_criterion()
print('criterion type:', type(criterion))
print('criterion.hyp type:', type(criterion.hyp))
print('criterion.hyp:', criterion.hyp)
print('hasattr hyp box:', hasattr(criterion.hyp, 'box'))

print()
print('=== DEFAULT_CFG relevant keys ===')
print('type(DEFAULT_CFG):', type(DEFAULT_CFG))
for k in ['box','cls','dfl','cls_pw','obj_pw','tal_topk']:
    print(k, '=', getattr(DEFAULT_CFG, k, 'MISSING'))
