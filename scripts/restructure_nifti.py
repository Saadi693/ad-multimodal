import re
import shutil
import sys
from pathlib import Path
import pandas as pd
root = Path("data/raw/adni/nifti")
meta = pd.read_csv("data/raw/adni/tables/master_metadata.csv")
apply = "--apply" in sys.argv
moved = skipped = missing = 0
for _, r in meta.iterrows():
    iid = r["Image Data ID"]
    ptid = r["PTID"]
    d = pd.to_datetime(r["Acq Date"], format="%m/%d/%Y").strftime("%Y-%m-%d")
    desc = re.sub(r"[^A-Za-z0-9\-]+", "_", str(r["Description"])).strip("_")
    folder = root / "ADNI" / ptid / desc / f"{d}_00_00_00.0" / iid
    stem = f"ADNI_{ptid}_MR_{desc}_br_raw_{d.replace('-', '')}000000000_S0_{iid}"
    src = root / f"{iid}.nii.gz"
    dst = folder / f"{stem}.nii.gz"
    if dst.exists():
        skipped += 1
        continue
    if not src.exists():
        missing += 1
        print("missing source:", src)
        continue
    if moved < 3:
        print("plan:", src, "->", dst)
    if apply:
        folder.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        js = root / f"{iid}.json"
        if js.exists():
            shutil.move(str(js), str(folder / f"{stem}.json"))
    moved += 1
print("DRY RUN" if not apply else "APPLIED")
print("to move/moved:", moved, "| already in place:", skipped, "| missing source:", missing)
