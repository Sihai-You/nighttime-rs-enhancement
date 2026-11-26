#!/usr/bin/env python3
"""优化实验①（检测域）聚合：读 zerodce/dge 的 seeds.json，算 mean±std + t-test。

用法：
  python opt1_det_agg.py --base results/opt1_det --out results/opt1_det/summary.json
"""
import os, sys, json, math, argparse

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False


def mean_std(v):
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return m, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/opt1_det")
    ap.add_argument("--out", default="results/opt1_det/summary.json")
    args = ap.parse_args()

    data = {}
    for m in ["zerodce", "dge"]:
        d = json.load(open(os.path.join(args.base, m, "seeds.json")))
        data[m] = [r["mAP50"] for r in d["results"]]

    z, g = data["zerodce"], data["dge"]
    mz, sz = mean_std(z)
    mg, sg = mean_std(g)
    if HAVE_SCIPY:
        t, p = sps.ttest_ind(z, g)
    else:
        t, p = None, None
    summary = {
        "n_seeds": len(z),
        "Zero-DCE mAP50": {"mean": mz, "std": sz, "vals": z},
        "DGE mAP50": {"mean": mg, "std": sg, "vals": g},
        "ttest_ind": {"t": t, "p": p},
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Zero-DCE mAP50: %.4f ± %.4f" % (mz, sz))
    print("DGE      mAP50: %.4f ± %.4f" % (mg, sg))
    if t is not None:
        print(f"t={t:.3f}, p={p:.4g}")
    print("[done]", args.out)


if __name__ == "__main__":
    main()
