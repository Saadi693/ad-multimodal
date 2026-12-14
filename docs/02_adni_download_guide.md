# 02 — Downloading ADNI data from LONI IDA

> **Note on the IDA interface:** LONI changes button labels and menu placement from time to time.
> The *filters* below are what matter. If a label looks different, look for the nearest equivalent.
> Each step says what the result should look like so you can confirm it.

---

## Step 0 — Get access (do this first; approval can take 1–2 weeks)

1. Go to **adni.loni.usc.edu** → *Data & Samples → Access Data and Samples* → **Apply for access**.
2. Fill the online application. Each group member applies separately, and the instructor can be listed as PI/supervisor.
   Accept the **ADNI Data Use Agreement**. In short: no redistribution, cite ADNI, and follow the ADNI manuscript
   citation policy.
3. When approved, log in at **ida.loni.usc.edu** → project **ADNI**.

While you wait, prototype with the synthetic generator (`scripts/make_synthetic_adni.py`) or with OASIS-3 (doc 03).

---

## Step 1 — Download the tables (`ADNIMERGE.csv`, `APOERES.csv`)

1. IDA → *ADNI* → **Download → Study Data** (in newer UIs: the **Study Files** tab).
2. **ADNIMERGE**
   * In 2024 it was under *Study Info → "ADNIMERGE – Key ADNI tables merged into one table"*.
   * As of January 2026, ADNI staff reported it **moved to the `_Archive` section** of Study Files,
     archived as of 7 Sep 2023, and an updated version is being developed.
   * Use the search box in Study Files and type `ADNIMERGE`. Download the **CSV** (not the R package).
   * ✅ Check: the file has columns `RID, PTID, VISCODE, EXAMDATE, DX_bl, AGE, PTGENDER, PTEDUCAT, APOE4, FLDSTRENG_bl, SITE, ORIGPROT, MMSE_bl …`
     and around 16,000 rows (many visits per subject).
3. **APOERES**
   * Search Study Files for `APOERES`. It is usually listed under *Genetic*, named something like
     *"ApoE Genotyping – Results [ADNI1,GO,2,3]"*.
   * ✅ Check: columns `RID, VISCODE, APGEN1, APGEN2` (two alleles coded 2/3/4). It has **no PTID**.
     The script links it via `RID` and asserts that every `PTID` ends with its `RID`.
4. Save both files to `data/raw/adni/tables/` with the exact names `ADNIMERGE.csv` and `APOERES.csv`.
   If the date-stamped name differs, rename the file or edit `paths:` in `config.yaml`.

> The 3-class label is taken from `DX_bl`. Its codes are `CN, SMC, EMCI, LMCI, AD`.
> `SMC` exists only from ADNI2 onward and is excluded by the script.

---

## Step 2 — Find the baseline T1 MPRAGE scans

IDA → *ADNI* → **Search → Advanced Image Search**.

| Section | Setting | Why |
|---|---|---|
| Projects | **ADNI** | |
| Phase | ADNI 1, ADNI GO, ADNI 2, ADNI 3 | ADNI1 gives most 1.5T scans and is needed for the field-strength audit |
| Subject → Research Group | **CN, EMCI, LMCI, MCI, AD** (leave SMC unticked) | SMC excluded |
| Study/Visit | Screening and baseline visits only: e.g. *ADNI Screening, ADNI Baseline, ADNIGO Screening MRI, ADNI2 Screening MRI-New Pt, ADNI3 Initial Visit*. Tick every visit name that means *first MRI of a newly enrolled subject* | Baseline only (`bl`/`sc`) |
| Image → Modality | **MRI** | |
| Image Description | contains **MPRAGE**. Run a second search with **IR-SPGR** / **IR-FSPGR** for GE sites | T1 3D. GE scanners use IR-SPGR in ADNI |
| Image Types | **Original** | Your own Stage-3 pipeline does bias correction, skull stripping and registration consistently for all scans |
| Weighting | T1 | |
| Acquisition Plane | Sagittal (3D MPRAGE is sagittal) | |

Click **Search**. Expect a few thousand rows before trimming. Each subject can have
`MPRAGE` plus `MPRAGE Repeat`, and that is fine, because the script keeps exactly one per subject.

**Keeping to ~450–600 subjects.** Download all baseline scans, then let the script trim. The script drops
subjects without APOE or with scans more than 120 days from `EXAMDATE`. If you need a smaller download, sort the
result by *Subject* and add subjects in class-balanced blocks. Don't pick subjects by eye, because that adds
selection bias.

---

## Step 3 — Download as NIfTI

1. Tick the scans (*Select All*) → **Add To Collection** → new collection, e.g. `T1_baseline_CN_MCI_AD`.
2. Open *Data Collections* → your collection → *Select All* → **Advanced Download**.
3. **File format:** choose **NiFTI** if IDA offers conversion. If only *As Archived* (DICOM) is offered,
   download that and convert with `python scripts/convert_dicom_tree.py --root data/raw/adni/nifti`
   (requires `dcm2niix`). The script keeps the folder layout that the indexer expects.
4. Also click **CSV** on the collection page and save it to `data/raw/adni/tables/idaSearch_collection.csv`.
   Then set `paths.ida_collection_csv` to that file. The CSV is optional; it fills in missing descriptions and dates.
5. Unzip **every** zip part into `data/raw/adni/nifti/`. After unzipping you should see:
   ```
   data/raw/adni/nifti/ADNI/002_S_0295/MPRAGE/2006-04-18_08_20_30.0/I45108/
       ADNI_002_S_0295_MR_MPRAGE_br_raw_20060418082030123_S13408_I45108.nii
   ```
   Use 7-Zip on Windows; it handles long paths more reliably than Explorer.

Disk: about 10–25 MB per raw scan, so 600 subjects need roughly 10 GB (plus about 2 GB after Stage 3).

---

## Step 4 — Run Stage 2

```powershell
python -m src.prepare_metadata                       # uses config.yaml
# before scans arrive (tables only):
python -m src.prepare_metadata --no-require-image
```

Read `data/metadata/audit_report.md` first. It holds the exclusion flow, class × field strength, class × site,
class × protocol, χ² / Cramér's V, and split fractions.

| Output | Contents |
|---|---|
| `cohort.csv` | One row per subject: label, raw APOE4/AGE/SEX/PTEDUCAT (NaN kept), field strength, site, scan path (relative), `dev_split`, `cv_test_fold` |
| `splits.csv` | Long format `scheme, fold, PTID, partition` for `dev` (fold 0) and `cv5` (folds 0–4, each with train/val/test) |
| `posthoc_cognitive.csv` | MMSE/CDR-SB/ADAS13/MoCA/FAQ baseline. **Stage-5 correlation only; never a model input** |
| `exclusions.csv`, `rejected_scans.csv` | Every dropped subject or scan and the reason |
| `split_manifest.json` | Counts and SHA-256 fingerprints of every partition, for reproducibility |

### Expected confound to report
In ADNI, **EMCI and SMC were only recruited from ADNIGO/2 onward, which scanned at 3T**, while ADNI1 was mostly 1.5T.
So field strength and protocol are associated with the MCI class. The script quantifies this
(Cramér's V). Mention it in the thesis and report Stage-4 metrics stratified by field strength.
