# 03 — OASIS-3 fallback / external validation

Use OASIS-3 (a) to prototype while ADNI approval is pending, or (b) as an external test set.

## Access
1. Request access on **oasis-brains.org** (*Request Access*) and sign the OASIS Data Use Agreement.
2. Register on **NITRC-IR** (nitrc.org/ir) with the same email. OASIS-3 is hosted there.

## Tables
In NITRC-IR → project **OASIS3** → download the non-imaging `OASIS3_data_files` bundle and its **data dictionaries**.
You need:
* a **demographics** table: subject ID, age at entry, sex, education, APOE genotype (e.g. `34`)
* a **clinical / CDR** table (UDS b4): subject ID, days since entry, global CDR, clinician diagnosis

Save them to `data/raw/oasis3/` and put their file names and **column names** in `config.yaml → oasis3`.
The defaults (`OASISID, AgeatEntry, GENDER, EDUC, APOE, days_to_visit, CDRTOT, dx1`) follow the
current release. Check them against your dictionary, because names have changed between releases.

## Scans (official NrgXnat scripts)
```bash
git clone https://github.com/NrgXnat/oasis-scripts.git
# CSV with one column of MR session IDs (e.g. OAS30001_MR_d0129), exported from an
# NITRC-IR MR-session search (Options → Spreadsheet), converted to Unix line endings
tr -d '\r' < sessions.csv > sessions_unix.csv
./oasis-scripts/download_scans/download_oasis_scans.sh sessions_unix.csv data/raw/oasis3/scans <nitrc_user> T1w
```
On Windows, run it in Git Bash or WSL. The README recommends the `_tar` variant if `zip` is missing.
The BIDS variant (`download_oasis_scans_bids.sh`) also works, because the indexer recognises both
`OAS30001_MR_d0129` and `sub-OAS30001_ses-d0129` naming and reads `MagneticFieldStrength` from the JSON sidecar.

## Run
```bash
python -m src.prepare_metadata --dataset oasis3
```
Labels come from the CDR closest to the first MR session (within 365 days):
CN = CDR 0, MCI = CDR 0.5, AD = CDR ≥ 1 with an AD clinical diagnosis.
**State in the thesis that CDR 0.5 is not the same as ADNI's EMCI/LMCI definition.** CDR defines the label only
and is written to `posthoc_cognitive.csv`, never used as an input.
