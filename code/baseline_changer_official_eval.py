#!/usr/bin/env python3
"""Changer (open-cd, r18) 官方 LEVIR-CD 权重评测：clean / night / DARE 三列 F1。

官方 checkpoint 结构：DIEncoderDecoder(backbone=IA_ResNetV1c depth=18, decode_head=Changer)。
官方训练归一化：ImageNet mean/std，to_rgb（RGB 顺序），输入 [0,255]。
本脚本复用 open-cd 注册的模型，直接构造 backbone+head 做前向，绕过 data_preprocessor。
"""
import os, sys, json, argparse
import torch
import torch.nn.functional as F

OPENCD = "/data/lowlight_research/nighttime_remote_sensing/baselines/open-cd"
if OPENCD not in sys.path:
    sys.path.insert(0, OPENCD)
import opencd.models  # noqa: F401 注册模型
from opencd.registry import MODELS

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from sota_cd_common import ROOT, load_dare, build_loader

CKPT = os.path.join(OPENCD, "changer_r18_levir.pth")

MEAN = [123.675, 116.28, 103.53]
STD = [58.395, 57.12, 57.375]


def build_model():
    # 用 BN 替代 SyncBN（state_dict key 一致，可直接加载官方权重，单卡可推理）
    norm = dict(type="BN", requires_grad=True)
    backbone = MODELS.build(dict(
        type="IA_ResNetV1c", depth=18, num_stages=4, out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 1, 1), strides=(1, 2, 2, 2), norm_cfg=norm,
        norm_eval=False, style="pytorch", contract_dilation=True,
        interaction_cfg=(None, dict(type="SpatialExchange", p=0.5),
                         dict(type="ChannelExchange", p=0.5),
                         dict(type="ChannelExchange", p=0.5))))
    head = MODELS.build(dict(
        type="Changer", in_channels=[64, 128, 256, 512], in_index=[0, 1, 2, 3],
        channels=128, dropout_ratio=0.1, num_classes=2,
        norm_cfg=norm, align_corners=False))
    return backbone, head


def normalize(x):
    # x: (B,3,H,W) float [0,1] RGB -> [0,255] -> ImageNet 归一化
    x = x * 255.0
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def eval_changer(backbone, head, loader, device, enh=None):
    backbone.eval()
    head.eval()
    if enh is not None:
        enh.eval()
    tp = fp = fn = 0.0
    for a, b, l in loader:
        a, b = a.to(device), b.to(device)
        if enh is not None:
            a = enh(a)[0]
            b = enh(b)[0]
        a, b = normalize(a), normalize(b)
        feat = backbone(a, b)
        logits = head(feat)
        logits = F.interpolate(logits, size=(256, 256), mode="bilinear",
                               align_corners=False)
        pred = (logits.argmax(dim=1) == 1).float().cpu()
        l = l.cpu().squeeze(1)
        tp += (pred * l).sum().item()
        fp += (pred * (1 - l)).sum().item()
        fn += ((1 - pred) * l).sum().item()
    return {"precision": round(tp / (tp + fp + 1e-9), 4),
            "recall": round(tp / (tp + fn + 1e-9), 4),
            "f1": round(2 * tp / (2 * tp + fp + fn + 1e-9), 4),
            "iou": round(tp / (tp + fp + fn + 1e-9), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/sota_changer")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    out_dir = args.out if args.out.startswith("/") else os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)

    backbone, head = build_model()
    backbone, head = backbone.to(device), head.to(device)
    n = sum(p.numel() for p in list(backbone.parameters()) + list(head.parameters()))
    print(f"[changer] params={n/1e6:.2f}M device={device}", flush=True)

    ck = torch.load(CKPT, map_location=device, weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    # 仅取 backbone. / decode_head. 前缀，映射到我们的 backbone/head
    bb_sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    hd_sd = {k[len("decode_head."):]: v for k, v in sd.items() if k.startswith("decode_head.")}
    missing_bb, unexpected_bb = backbone.load_state_dict(bb_sd, strict=False)
    missing_hd, unexpected_hd = head.load_state_dict(hd_sd, strict=False)
    print(f"[changer] load ckpt | bb missing={len(missing_bb)} unexpected={len(unexpected_bb)} "
          f"| head missing={len(missing_hd)} unexpected={len(unexpected_hd)}", flush=True)

    enh = load_dare(device)
    results = {"note": "official ChangerEx r18 LEVIR ckpt (ImageNet 归一化, 256 输入)",
               "clean": eval_changer(backbone, head, build_loader("test", "clean", args.batch, args.workers, limit=args.limit or None), device),
               "night": eval_changer(backbone, head, build_loader("test", "low", args.batch, args.workers, limit=args.limit or None), device),
               "dare": eval_changer(backbone, head, build_loader("test", "low", args.batch, args.workers, limit=args.limit or None), device, enh=enh)}
    for k, v in results.items():
        print(f"[changer][eval] {k}: {v}", flush=True)
    with open(os.path.join(out_dir, "results_official.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("[done]", os.path.join(out_dir, "results_official.json"), flush=True)


if __name__ == "__main__":
    main()
