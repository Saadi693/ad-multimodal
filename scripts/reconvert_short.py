"""Re-convert scans whose NIfTI has < 100 slices (truncated first conversion) from the full DICOMs.
Dry run by default. Use --apply to overwrite.   python scripts/reconvert_short.py [--apply]"""
import argparse, shutil, subprocess, sys, tempfile
from pathlib import Path
import nibabel as nib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--dicom-root", default=r"C:\d")
ap.add_argument("--min-slices", type=int, default=100)
a = ap.parse_args()

nifti_root = ROOT / "data/raw/adni/nifti"
q = pd.read_csv(ROOT / "data/raw/adni/tables/master_metadata.csv")
bad = q[q["shape"].astype(str).str.extract(r"\((\d+),")[0].astype(float) < a.min_slices]
print(f"{len(bad)} short scans")
ok = 0
for _, r in bad.iterrows():
    iid, ptid = str(r["Image Data ID"]), r["PTID"]
    dcm = [p for p in Path(a.dicom_root).rglob(iid) if p.is_dir()]
    nii = [p for p in nifti_root.rglob(f"*{iid}.nii.gz")]
    if len(dcm) != 1 or len(nii) != 1:
        print(f"SKIP {ptid} {iid}: dicom folders={len(dcm)} nifti files={len(nii)}"); continue
    n_dcm = sum(1 for f in dcm[0].iterdir() if f.is_file())
    print(f"{ptid} {iid}: {n_dcm} dicoms -> {nii[0].relative_to(nifti_root)}")
    if not a.apply:
        continue
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["dcm2niix", "-z", "y", "-b", "y", "-f", "out", "-o", td, str(dcm[0])],
                       check=True, capture_output=True)
        outs = sorted(Path(td).glob("out*.nii.gz"))
        if len(outs) != 1:
            print(f"  ERROR: dcm2niix produced {len(outs)} files, not touching"); continue
        shape = nib.load(str(outs[0])).shape
        if len(shape) != 3 or min(shape) < a.min_slices:
            print(f"  ERROR: new shape {shape} still short, not touching"); continue
        shutil.copyfile(outs[0], nii[0])
        js = Path(str(outs[0]).replace(".nii.gz", ".json"))
        if js.exists():
            shutil.copyfile(js, Path(str(nii[0]).replace(".nii.gz", ".json")))
        print(f"  replaced, new shape {shape}")
        ok += 1
print(f"done: {ok} replaced" if a.apply else "dry run only - add --apply")
