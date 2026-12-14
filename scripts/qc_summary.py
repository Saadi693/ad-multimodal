"""Check Stage 3 output: every cohort subject has a valid 128^3 volume; list failures and outliers."""
from pathlib import Path
import numpy as np
import pandas as pd

proc = Path("data/processed")
cohort = pd.read_csv("data/metadata/cohort.csv")

logs = [pd.read_csv(p) for p in sorted(proc.glob("preprocess_log_*.csv"))]
log = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(columns=["PTID", "status"])
# keep the latest record per subject
log = log.drop_duplicates("PTID", keep="last")

have = {p.stem for p in proc.glob("*.npy")}
want = set(cohort["PTID"])
print(f"cohort: {len(want)} | .npy files: {len(have & want)} | missing: {len(want - have)} | extra: {len(have - want)}")
if want - have:
    print("missing PTIDs:", sorted(want - have)[:30])
failed = log[log["status"] == "failed"]
print("failed in log:", len(failed))
if len(failed):
    print(failed[["PTID", "error"]].to_string(index=False))

rows = []
for ptid in sorted(have & want):
    a = np.load(proc / f"{ptid}.npy")
    nz = a[a > 0]
    rows.append({"PTID": ptid, "shape_ok": a.shape == (128, 128, 128), "dtype": str(a.dtype),
                 "finite": bool(np.isfinite(a).all()), "min": float(a.min()), "max": float(a.max()),
                 "brain_frac": round(float((a > 0).mean()), 3),
                 "mean_in_brain": round(float(nz.mean()) if nz.size else np.nan, 3)})
chk = pd.DataFrame(rows).merge(log[["PTID", "reg_ncc", "mask_touches_crop_edge", "seconds"]], on="PTID", how="left")
chk = chk.merge(cohort[["PTID", "label", "field_strength"]], on="PTID", how="left")
chk.to_csv(proc / "preprocess_qc_summary.csv", index=False)

print()
print("wrong shape:", int((~chk["shape_ok"]).sum()), "| non-finite:", int((~chk["finite"]).sum()),
      "| range outside [0,1]:", int(((chk["min"] < 0) | (chk["max"] > 1.0001)).sum()))
print("brain fraction of box: min %.3f median %.3f max %.3f" % (chk.brain_frac.min(), chk.brain_frac.median(), chk.brain_frac.max()))
print("touching crop edge:", int(chk["mask_touches_crop_edge"].astype(str).eq("True").sum()))
print("registration ncc: min %.3f median %.3f max %.3f" % (chk.reg_ncc.min(), chk.reg_ncc.median(), chk.reg_ncc.max()))
print("ncc by field strength:")
print(chk.groupby("field_strength")["reg_ncc"].describe()[["count", "mean", "std", "min"]].round(3).to_string())
print("ncc by class:")
print(chk.groupby("label")["reg_ncc"].describe()[["count", "mean", "std", "min"]].round(3).to_string())
print("seconds per scan: median %.0f total hours %.1f" % (chk.seconds.median(), chk.seconds.sum() / 3600))

low = chk.sort_values("reg_ncc").head(8)
print()
print("lowest-ncc subjects (look at these):")
print(low[["PTID", "label", "field_strength", "reg_ncc", "brain_frac"]].to_string(index=False))

# contact sheet: 8 lowest + 4 random, central slices
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = list(low["PTID"]) + list(chk.drop(low.index).sample(min(4, len(chk) - len(low)), random_state=0)["PTID"])
    fig, axes = plt.subplots(len(pick), 3, figsize=(6, 2 * len(pick)))
    for r, ptid in enumerate(pick):
        a = np.load(proc / f"{ptid}.npy").astype(np.float32)
        for c, sl in enumerate((a[64], a[:, 64], a[:, :, 64])):
            axes[r, c].imshow(np.rot90(sl), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[r, 0].set_title(ptid + ("  (low ncc)" if r < len(low) else "  (random)"), fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(proc / "qc_contact_sheet.png", dpi=80)
    print("saved", proc / "qc_contact_sheet.png")
except Exception as e:
    print("no contact sheet:", e)
