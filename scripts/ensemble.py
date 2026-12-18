"""Stage 5 - seed ensembles.

Runs of the same configuration and the same fold that differ only in the random seed are named
    <model>_<features>_<tag>_s<seed>_<dev|fold><k>        e.g. densenet_full_v2_s43_fold2
This script averages their predicted probabilities (same test subjects, so it is a true ensemble)
and writes new run folders named
    <model>_<features>_<tag>_ens_<dev|fold><k>/test_predictions.csv
so that scripts/summarize.py can treat the ensemble as one more configuration.

  python scripts/ensemble.py --runs /kaggle/working/runs
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROB = ["p_CN", "p_MCI", "p_AD"]
NAME = re.compile(r"^(?P<base>.+)_s(?P<seed>\d+)_(?P<split>dev|fold)(?P<k>\d+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder that contains the run folders")
    ap.add_argument("--min-seeds", type=int, default=2)
    a = ap.parse_args()
    root = Path(a.runs)

    groups = {}
    for d in sorted(root.iterdir()):
        m = NAME.match(d.name)
        if m and (d / "test_predictions.csv").exists():
            groups.setdefault((m["base"], m["split"], m["k"]), []).append(d)

    made = 0
    for (base, split, k), dirs in sorted(groups.items()):
        if len(dirs) < a.min_seeds:
            continue
        dfs = [pd.read_csv(d / "test_predictions.csv").sort_values("PTID").reset_index(drop=True) for d in dirs]
        ids = dfs[0]["PTID"]
        for d, df in zip(dirs, dfs):
            if not df["PTID"].equals(ids):
                raise SystemExit(f"{d.name}: test subjects differ from {dirs[0].name} - cannot ensemble")
            if not (df["label"].to_numpy() == dfs[0]["label"].to_numpy()).all():
                raise SystemExit(f"{d.name}: labels differ from {dirs[0].name}")
        mean = np.mean([df[PROB].to_numpy() for df in dfs], axis=0)
        out = dfs[0][["PTID", "label", "apoe4_carrier"]].copy()
        out["pred"] = mean.argmax(1)
        for i, c in enumerate(PROB):
            out[c] = mean[:, i]
        dst = root / f"{base}_ens_{split}{k}"
        dst.mkdir(exist_ok=True)
        out[["PTID", "label", "pred", "apoe4_carrier", *PROB]].to_csv(dst / "test_predictions.csv", index=False)
        y = out["label"].to_numpy()
        single = [f1_score(y, df["pred"], labels=[0, 1, 2], average="macro", zero_division=0) for df in dfs]
        print("%-34s %d seeds | single F1 %s | ensemble acc %.3f F1 %.3f" % (
            dst.name, len(dirs), "/".join("%.3f" % v for v in single),
            accuracy_score(y, out["pred"]), f1_score(y, out["pred"], labels=[0, 1, 2], average="macro", zero_division=0)))
        made += 1
    if not made:
        print("no ensembles made: need >= %d seeds of the same configuration and fold "
              "(folders named <model>_<features>_<tag>_s<seed>_<dev|fold><k>)" % a.min_seeds)


if __name__ == "__main__":
    main()
