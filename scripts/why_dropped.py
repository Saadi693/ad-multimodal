import pandas as pd
from pathlib import Path
e = pd.read_csv("data/metadata/exclusions.csv")
print("=== exclusion steps ===")
print(e.groupby(["step", "reason"]).size().to_string())
p = Path("data/metadata/rejected_scans.csv")
if p.exists():
    r = pd.read_csv(p)
    print()
    print("=== rejected scans by reason ===")
    print(r["reject_reason"].value_counts().to_string())
    bad = r[r["reject_reason"].str.contains("exclude|days|not T1", na=False)]
    print()
    print(bad[["PTID", "image_description", "days_from_exam", "reject_reason"]].to_string())
else:
    print("no rejected_scans.csv written")
print()
for line in Path("config.yaml").read_text(encoding="utf-8").splitlines():
    if "description_regex" in line or "max_days" in line or "drop_missing_apoe" in line:
        print(line)
