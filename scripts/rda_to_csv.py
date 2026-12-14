from pathlib import Path
import pyreadr
src = Path("data/raw/adni/tables/adnimerge2")
out = Path("data/raw/adni/tables/adnimerge2_csv")
out.mkdir(exist_ok=True)
for f in src.rglob("*"):
    if f.suffix.lower() in (".rda", ".rdata"):
        try:
            res = pyreadr.read_r(str(f))
            for name, df in res.items():
                df.to_csv(out / f"{name}.csv", index=False)
                print("wrote", name, df.shape)
        except Exception as e:
            print("failed", f.name, str(e)[:80])
