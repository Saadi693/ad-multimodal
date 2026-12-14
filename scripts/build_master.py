from pathlib import Path
import re
import numpy as np
import pandas as pd
T = Path("data/raw/adni/tables")
cs = T / "adnimerge2_csv"
nifti_dir = Path("data/raw/adni/nifti")
def count4(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if re.fullmatch(r"[0-2](\.0)?", s):
        return int(float(s))
    if re.search(r"\d\s*/\s*\d", s) or "E" in s.upper():
        return s.count("4")
    return np.nan
scans = pd.read_csv(T / "AD_baseline_T1_600.csv")
scans = scans.rename(columns={"Subject": "PTID", "Group": "Group_raw"})
scans["DX"] = scans["Group_raw"].replace({"EMCI": "MCI", "LMCI": "MCI"})
have = {p.name[:-7] for p in nifti_dir.glob("*.nii.gz")}
print("scans in CSV:", len(scans), "| with NIfTI:", scans["Image Data ID"].isin(have).sum())
scans = scans[scans["Image Data ID"].isin(have)].copy()
scans["nifti_path"] = scans["Image Data ID"].map(lambda i: f"data/raw/adni/nifti/{i}.nii.gz")
ap = pd.read_csv(cs / "APOERES.csv", low_memory=False)
print("APOERES GENOTYPE values:", ap["GENOTYPE"].value_counts(dropna=False).head(8).to_dict())
ap["apoe_res"] = ap["GENOTYPE"].map(count4)
ap = ap.dropna(subset=["apoe_res"]).drop_duplicates("PTID")[["PTID", "apoe_res"]]
ad = pd.read_csv(cs / "ADSL.csv", low_memory=False)
print("ADSL APOE raw values:", ad["APOE"].astype(str).value_counts().head(8).to_dict())
ad["PTID"] = ad["SUBJID"].astype(str).str.extract(r"(\d{3}_S_\d{4})")[0]
miss = ad["PTID"].isna()
ad.loc[miss, "PTID"] = ad.loc[miss, "USUBJID"].astype(str).str.extract(r"(\d{3}_S_\d{4})")[0]
ad["apoe_adsl"] = ad["APOE"].map(count4)
ad["educ_adsl"] = pd.to_numeric(ad["EDUC"], errors="coerce")
ad = ad.dropna(subset=["PTID"]).drop_duplicates("PTID")[["PTID", "apoe_adsl", "educ_adsl"]]
dm = pd.read_csv(cs / "PTDEMOG.csv", low_memory=False)
dm["PTEDUCAT"] = pd.to_numeric(dm["PTEDUCAT"], errors="coerce")
dm = dm[dm["PTEDUCAT"].between(0, 30)].sort_values("VISDATE")
edu = dm.groupby("PTID")["PTEDUCAT"].first().rename("educ_ptdemog").reset_index()
m = scans.merge(ap, on="PTID", how="left").merge(ad, on="PTID", how="left").merge(edu, on="PTID", how="left")
m["APOE4"] = m["apoe_res"].fillna(m["apoe_adsl"])
m["apoe_source"] = np.where(m["apoe_res"].notna(), "APOERES", np.where(m["apoe_adsl"].notna(), "ADSL", "missing"))
m["education"] = m["educ_ptdemog"].fillna(m["educ_adsl"])
qc = T / "nifti_qc.csv"
if qc.exists():
    q = pd.read_csv(qc)[["Image Data ID", "shape", "field_strength", "manufacturer"]]
    m = m.merge(q, on="Image Data ID", how="left")
    m["field_strength"] = m["field_strength"].replace({1.494: 1.5, 15000.0: 1.5}).round(1)
keep = ["PTID", "Image Data ID", "nifti_path", "DX", "Group_raw", "Sex", "Age", "education",
        "APOE4", "apoe_source", "Visit", "Acq Date", "Description"]
keep += [c for c in ["shape", "field_strength", "manufacturer"] if c in m.columns]
out = m[keep].sort_values("PTID")
out.to_csv(T / "master_metadata.csv", index=False)
print()
print("rows:", len(out), "| unique PTID:", out["PTID"].nunique())
print("class counts:", out["DX"].value_counts().to_dict())
print("missing per column:", out[["Sex", "Age", "education", "APOE4"]].isna().sum().to_dict())
print("APOE source:", out["apoe_source"].value_counts().to_dict())
print("APOE4 by DX:")
print(pd.crosstab(out["DX"], out["APOE4"], dropna=False))
if "field_strength" in out.columns:
    print("field strength by DX:")
    print(pd.crosstab(out["DX"], out["field_strength"], dropna=False))
print("saved:", T / "master_metadata.csv")
