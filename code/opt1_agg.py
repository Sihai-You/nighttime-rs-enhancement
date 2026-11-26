#!/usr/bin/env python3
"""优化实验①聚合：读 4 份 seeds.json，算 mean±std 与配对 t-test（T vs Q）。

用法：
  python opt1_agg.py --base results/opt1 --out results/opt1/summary.json
"""
import os, sys, json, math, argparse

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False


def mean_std(vals):
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
    return m, sd


def paired_t(a, b):
    n = len(a)
    diffs = [a[i] - b[i] for i in range(n)]
    md, sd = mean_std(diffs)
    if sd < 1e-12:
        return md, 0.0, None
    t = md / (sd / math.sqrt(n))
    if HAVE_SCIPY:
        p = sps.ttest_rel(a, b).pvalue
    else:
        # 两尾 p 值（正态近似，n 小时仅作参考）
        from math import erfc
        p = erfc(abs(t) / math.sqrt(2.0))
    return md, t, p


def fmt(v):
    return f"{v:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/opt1")
    ap.add_argument("--out", default="results/opt1/summary.json")
    args = ap.parse_args()

    summary = {}
    lines = []
    for domain in ["levir", "s2looking"]:
        rows = {}
        for par in ["q", "t"]:
            p = os.path.join(args.base, f"{domain}_{par}", "seeds.json")
            d = json.load(open(p))
            rows[par] = d["results"]
        # 每个 seed 的 enhanced f1 / iou，以及 clean/low
        keys = ["enhanced", "clean", "low"]
        metrics = ["f1", "iou"]
        dom = {}
        for par in ["q", "t"]:
            dom[par] = {}
            for k in keys:
                dom[par][k] = {}
                for m in metrics:
                    vals = [r[k][m] for r in rows[par]]
                    mm, ss = mean_std(vals)
                    dom[par][k][m] = {"mean": mm, "std": ss, "vals": vals}
        # paired t-test: T vs Q, metric = enhanced f1
        t_vals = [r["enhanced"]["f1"] for r in rows["t"]]
        q_vals = [r["enhanced"]["f1"] for r in rows["q"]]
        md, tstat, p = paired_t(t_vals, q_vals)
        summary[domain] = {
            "n_seeds": len(t_vals),
            "T_enhanced_f1": {"mean": mean_std(t_vals)[0], "std": mean_std(t_vals)[1]},
            "Q_enhanced_f1": {"mean": mean_std(q_vals)[0], "std": mean_std(q_vals)[1]},
            "paired_ttest": {"mean_diff": md, "t": tstat, "p": p},
            "per_paradigm": {
                par: {
                    k: {m: {"mean": round(dom[par][k][m]["mean"], 4),
                            "std": round(dom[par][k][m]["std"], 4)}
                        for m in metrics}
                    for k in keys
                } for par in ["q", "t"]
            },
        }

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印 markdown 表
    print("\n===== 统计鲁棒性汇总（mean±std, n=3）=====\n")
    for domain in ["levir", "s2looking"]:
        s = summary[domain]
        print(f"## {domain}")
        print("| paradigm | clean F1 | low F1 | enhanced F1 | enhanced IoU |")
        print("|---|---|---|---|---|")
        for par in ["q", "t"]:
            d = s["per_paradigm"][par]
            print(f"| {par} | {fmt(d['clean']['f1']['mean'])}±{fmt(d['clean']['f1']['std'])} "
                  f"| {fmt(d['low']['f1']['mean'])}±{fmt(d['low']['f1']['std'])} "
                  f"| {fmt(d['enhanced']['f1']['mean'])}±{fmt(d['enhanced']['f1']['std'])} "
                  f"| {fmt(d['enhanced']['iou']['mean'])}±{fmt(d['enhanced']['iou']['std'])} |")
        tt = s["paired_ttest"]
        print(f"\nT vs Q 配对 t-test (enhanced F1): mean_diff={tt['mean_diff']:.4f}, "
              f"t={tt['t']:.3f}, p={tt['p']:.4g}" if tt['p'] is not None else
              f"t={tt['t']:.3f}")
        print()
    print("[done]", args.out)


if __name__ == "__main__":
    main()
