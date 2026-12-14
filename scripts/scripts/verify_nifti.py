import pathlib
import json
import nibabel as nib
import numpy as np
import pandas as pd

root = pathlib.Path("data/raw/adni")
nifti = root / "nifti"
meta = pd.read_csv(root / "tables" / "AD_baseline_T1_600.csv")

want = set(meta["Image Data ID"])
have = {p.name[:-7] for p in nifti.glob("*.nii.gz")}
print("missing from nifti:", sorted(want - have))
print("extra (not in selection):", sorted(have - want))

rows = []
for iid in sorted(have & want):
    row = {"Image Data ID": iid}
    try:
        img = nib.load(nifti / f"{iid}.nii.gz")
        data = np.asarray(img.dataobj, dtype=np.float32)
        row.update(
            shape=str(img.shape),
            n_dim=data.ndim,
            voxel=str(tuple(round(float(z), 2) for z in img.header.get_zooms()[:3])),
            zero_frac=round(float((data == 0).mean()), 3),
            has_nan=bool(np.isnan(data).any()),
            ok_load=True,
        )
    except Exception as e:
        row.update(ok_load=False, error=str(e)[:80])
    jp = nifti / f"{iid}.json"
    if jp.exists():
        j = json.loads(jp.read_text())
        row["field_strength"] = j.get("MagneticFieldStrength")
        row["manufacturer"] = j.get("Manufacturer")
    rows.append(row)

qc = pd.DataFrame(rows)
qc.to_csv(root / "tables" / "nifti_qc.csv", index=False)

print("loaded OK:", int(qc["ok_load"].sum()), "of", len(qc))
print("not 3D:", int((qc["n_dim"] != 3).sum()))
print("mostly empty (zero_frac > 0.98):", int((qc["zero_frac"] > 0.98).sum()))
print("has NaN:", int(qc["has_nan"].fillna(False).astype(bool).sum()))
print("field strength:", qc["field_strength"].value_counts(dropna=False).to_dict())
print("shapes:", qc["shape"].value_counts().head(8).to_dict())
bad = qc[(~qc["ok_load"]) | (qc["n_dim"] != 3) | (qc["zero_frac"] > 0.98)
         | qc["has_nan"].fillna(False).astype(bool)]
print("problem scans:")
print(bad.to_string() if len(bad) else "none")