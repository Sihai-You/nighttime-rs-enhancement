import pandas as pd, os, sys
from pathlib import Path

BASE = "/data/lowlight_research/nighttime_remote_sensing/data/levir"
SPLITS = {
    "train": "train-00000-of-00001-737f96f51caac8cd.parquet",
    "val":   "val-00000-of-00001-d09d88a7419f2427.parquet",
    "test":  "test-00000-of-00001-31d7c3e3444e5b5d.parquet",
}

for split, pf in SPLITS.items():
    df = pd.read_parquet(os.path.join(BASE, pf))
    for sub in ["A", "B", "label"]:
        os.makedirs(os.path.join(BASE, split, sub), exist_ok=True)
    n = 0
    for _, r in df.iterrows():
        ra = r["imageA"]; rb = r["imageB"]; rl = r["label"]
        fa = ra["path"]; fb = rb["path"]; fl = rl["path"]
        with open(os.path.join(BASE, split, "A", fa), "wb") as f: f.write(ra["bytes"])
        with open(os.path.join(BASE, split, "B", fb), "wb") as f: f.write(rb["bytes"])
        with open(os.path.join(BASE, split, "label", fl), "wb") as f: f.write(rl["bytes"])
        n += 1
    print(split, "done", n, "samples")
print("ALL DONE")
