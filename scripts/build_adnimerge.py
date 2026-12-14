from pathlib import Path
import numpy as np
import pandas as pd
T = Path("data/raw/adni/tables")
cs = T / "adnimerge2_csv"
m = pd.read_csv(T / "master_metadata.csv")
m["PTID"] = m["PTID"].astype(str)
dx = pd.read_csv(cs / "DXSUM.csv", low_memory=False)
dx["EXAMDATE"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
dx["VISCODE"] = dx["VISCODE"].astype(str).str.lower().str.strip()
at = dx.dropna(subset=["EXAMDATE"]).drop_duplicates(["PTID", "VISCODE"])
key = dict(zip(zip(at["PTID"], at["VISCODE"]), at["EXAMDATE"]))
earliest = dx.groupby("PTID")["EXAMDATE"].min()
acq = pd.to_datetime(m["Acq Date"], format="%m/%d/%Y", errors="coerce")
at_visit = pd.Series([key.get((p, str(v).lower())) for p, v in zip(m["PTID"], m["Visit"])],
                     index=m.index, dtype="datetime64[ns]")
m["EXAMDATE"] = at_visit.fillna(m["PTID"].map(earliest)).fillna(acq)
orig = dx.groupby("PTID")["ORIGPROT"].first()
m["ORIGPROT"] = m["PTID"].map(orig)
ad = pd.read_csv(cs / "ADSL.csv", low_memory=False)
ad["RID"] = pd.to_numeric(ad["SUBJID"], errors="coerce")
ad = ad.dropna(subset=["RID"]).drop_duplicates("RID").set_index("RID")
posthoc_map = {"MMSE_bl": "MMSCORE", "CDRSB_bl": "CDRSB", "ADAS13_bl": "ADASTT13",
               "MOCA_bl": "MOCA", "FAQ_bl": "FAQTOTAL"}
out = pd.DataFrame({
    "RID": m["PTID"].str[-4:].astype(int),
    "PTID": m["PTID"],
    "VISCODE": "bl",
    "EXAMDATE": m["EXAMDATE"].dt.strftime("%Y-%m-%d"),
    "DX_bl": m["Group_raw"],
    "AGE": m["Age"],
    "PTGENDER": m["Sex"].map({"M": "Male", "F": "Female"}),
    "PTEDUCAT": m["education"],
    "APOE4": m["APOE4"],
    "FLDSTRENG_bl": m["field_strength"].map({1.5: "1.5 Tesla MRI", 3.0: "3 Tesla MRI"}),
    "SITE": m["PTID"].str[:3].astype(int),
    "ORIGPROT": m["ORIGPROT"],
})
for new, old in posthoc_map.items():
    out[new] = pd.to_numeric(out["RID"].map(ad[old]), errors="coerce") if old in ad.columns else np.nan
out.to_csv(T / "ADNIMERGE.csv", index=False)
print("wrote", T / "ADNIMERGE.csv", out.shape)
print("EXAMDATE missing:", int(out["EXAMDATE"].isna().sum()))
print("days scan-vs-exam (abs) > 120:", int(((acq - m["EXAMDATE"]).dt.days.abs() > 120).sum()))
print("ORIGPROT:", out["ORIGPROT"].value_counts(dropna=False).to_dict())
print("DX_bl:", out["DX_bl"].value_counts().to_dict())
print("field strength:", out["FLDSTRENG_bl"].value_counts(dropna=False).to_dict())
print("post-hoc non-null:", {c: int(out[c].notna().sum()) for c in posthoc_map})

