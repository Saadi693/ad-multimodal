"""Stage 5 - pooled results with bootstrap confidence intervals.

Reads every  <run_dir>/test_predictions.csv  under the given folders, groups runs into
configurations (folder name with a trailing _dev0 / _fold3 removed), pools the held-out
predictions, and reports accuracy / macro-F1 / macro-AUC with 95% bootstrap CIs (resampling
subjects), the same split by APOE e4 carrier status, and paired differences vs a reference.

  python scripts/summarize.py --runs outputs --ref tabular_full
  python scripts/summarize.py --runs C:\\kaggle_outputs\\dev --ref tabular_full --boot 2000
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

CLS = ["p_CN", "p_MCI", "p_AD"]


def metrics(y, pred, prob):
    out = {"acc": float((y == pred).mean()),
           "f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))}
    try:
        out["auc"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=[0, 1, 2]))
    except ValueError:
        out["auc"] = np.nan
    return out


def load_configs(roots):
    cfgs = {}
    for root in roots:
        for f in sorted(Path(root).rglob("test_predictions.csv")):
            name = re.sub(r"_(?:dev|fold|cv5_?f?)\d+$", "", f.parent.name)
            if name.endswith("_smoke"):
                continue
            cfgs.setdefault(name, []).append(pd.read_csv(f))
    return {k: pd.concat(v, ignore_index=True).drop_duplicates("PTID") for k, v in cfgs.items()}


def boot_ci(df, n_boot, rng):
    y, pred, prob = df["label"].to_numpy(), df["pred"].to_numpy(), df[CLS].to_numpy()
    pt = metrics(y, pred, prob)
    draws = {k: [] for k in pt}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        m = metrics(y[i], pred[i], prob[i])
        for k in m:
            draws[k].append(m[k])
    return {k: (pt[k], *np.nanpercentile(draws[k], [2.5, 97.5])) for k in pt}


def fmt(t):
    return "%.3f [%.3f, %.3f]" % t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="folders that contain run folders")
    ap.add_argument("--ref", default=None, help="reference configuration for paired differences")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results_summary.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    cfgs = load_configs(a.runs)
    if not cfgs:
        raise SystemExit("no test_predictions.csv found")
    rows = []
    print("\n=== pooled held-out predictions, 95%% bootstrap CI (%d resamples of subjects) ===" % a.boot)
    for name, df in sorted(cfgs.items()):
        r = boot_ci(df, a.boot, rng)
        row = {"config": name, "n": len(df), "acc": fmt(r["acc"]), "macro_f1": fmt(r["f1"]), "auc": fmt(r["auc"])}
        for g, lab in [(1, "carrier"), (0, "noncarrier")]:
            s = df[df["apoe4_carrier"] == g]
            if len(s) >= 20:
                rg = boot_ci(s, a.boot, rng)
                row[f"f1_{lab}"] = fmt(rg["f1"]); row[f"n_{lab}"] = len(s)
        rows.append(row)
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(a.out, index=False)

    if a.ref and a.ref in cfgs:
        print("\n=== paired difference in macro-F1 vs %s (same subjects, same resamples) ===" % a.ref)
        base = cfgs[a.ref].set_index("PTID")
        for name, df in sorted(cfgs.items()):
            if name == a.ref:
                continue
            d = df.set_index("PTID")
            ids = base.index.intersection(d.index)
            if len(ids) < 30:
                continue
            b, c = base.loc[ids], d.loc[ids]
            diffs = []
            for _ in range(a.boot):
                i = rng.integers(0, len(ids), len(ids))
                fb = f1_score(b["label"].to_numpy()[i], b["pred"].to_numpy()[i], labels=[0, 1, 2], average="macro", zero_division=0)
                fc = f1_score(c["label"].to_numpy()[i], c["pred"].to_numpy()[i], labels=[0, 1, 2], average="macro", zero_division=0)
                diffs.append(fc - fb)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            verdict = "difference unclear" if lo <= 0 <= hi else ("better" if lo > 0 else "worse")
            print("%-28s diff %+.3f  [%+.3f, %+.3f]  n=%d  -> %s" % (name, np.mean(diffs), lo, hi, len(ids), verdict))
    print("\nsaved ->", a.out)


if __name__ == "__main__":
    main()
