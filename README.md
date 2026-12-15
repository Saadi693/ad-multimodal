# An Explainable Multimodal 3D Deep Learning Framework Integrating Structural MRI and APOE ε4 Genetic Risk for Alzheimer's Disease Staging

BS Bioinformatics capstone, COMSATS University Islamabad (supervisor: Dr Faisal Najeeb).
3-class staging (CN / MCI / AD) from baseline T1 MRI + APOE ε4, age, sex and education on ADNI. The pipeline is leak-free and audits its own explanations.

## Status
| Stage | Content | State |
|---|---|---|
| 1 | Repo, environment, ADNI/OASIS download guides | ✅ done |
| 2 | `src/prepare_metadata.py`: cohort curation and leak-free splits | ✅ done (18 tests pass) |
| 3 | CPU preprocessing: skull strip → MNI 1.5 mm → fixed 128³ crop → float16 `.npy` | ✅ done (n=546 ADNI T1 volumes) |
| 4 | Models, ablations, Kaggle AMP training loop | ✅ done (dev0 + cv5 pooled 5-fold CV) |
| 5 | Grad-CAM / occlusion, atlas overlap, sanity checks, SHAP, ε4 subgroups | ✅ done (SHAP, 3D Grad-CAM, atlas & sanity audit) |

## Directory tree
```
ad-multimodal/
├── README.md
├── config.yaml                  # every path and hyper-parameter, all stages
├── requirements.txt             # local Windows CPU (pinned)
├── requirements-kaggle.txt      # Kaggle T4 add-ons (torch preinstalled)
├── .gitignore                   # ADNI data is never committed (DUA)
├── docs/
│   ├── 01_setup_windows.md      # venv, long paths, Kaggle notebook setup
│   ├── 02_adni_download_guide.md# LONI IDA: tables + T1 MPRAGE filters + NIfTI download
│   └── 03_oasis3_fallback.md    # OASIS-3 access, NrgXnat scripts, label rules
├── data/                        # git-ignored
│   ├── raw/adni/tables/         # ADNIMERGE.csv, APOERES.csv, (IDA collection CSV)
│   ├── raw/adni/nifti/ADNI/<PTID>/<desc>/<date>/I<id>/*.nii
│   ├── raw/oasis3/              # fallback dataset
│   ├── metadata/                # Stage 2 output: cohort.csv, splits.csv, audit_report.md …
│   └── processed/               # Stage 3 output: <PTID>.npy (float16, 128³)
├── src/
│   ├── prepare_metadata.py      # ★ Stage 2 entry point
│   ├── models/multimodal.py     # Small 3D CNN + tabular fusion smoke-test baseline
│   ├── data/
│   │   ├── nifti_index.py       # parse IDA paths, pick one baseline T1 per subject
│   │   ├── splits.py            # StratifiedGroupKFold dev + CV, leakage assertions
│   │   ├── tabular.py           # train-only median/mode imputer + StandardScaler
│   │   ├── oasis3_adapter.py    # OASIS-3 -> same canonical schema
│   │   ├── preprocess_mri.py    # (Stage 3)
│   │   ├── dataset.py           # (Stage 4) MONAI dataset + train-only augmentation
│   ├── models/                  # (Stage 4) densenet3d, resnet18_medicalnet, fusion, tabular
│   ├── train.py, run_ablations.py, evaluate.py          # (Stage 4)
│   ├── explain/                 # (Stage 5) gradcam3d, occlusion, atlas_overlap, sanity, shap
│   └── utils/  config.py, logging_utils.py
├── scripts/
│   ├── check_environment.py     # version / CUDA check
│   ├── make_synthetic_adni.py   # fake ADNI-shaped data for testing before access
│   └── convert_dicom_tree.py    # DICOM -> NIfTI while keeping the IDA layout (dcm2niix)
├── tests/test_prepare_metadata.py
├── notebooks/                   # 01_cohort_eda, 04_kaggle_train, 05_explainability (later stages)
└── outputs/                     # checkpoints, metrics, figures (Stages 4–5)
```

## Quick start (Windows PowerShell)
```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts\check_environment.py
pytest -q                                   # runs Stage 2 on synthetic data
python scripts\run_dummy_model.py           # one CPU training step on random tensors

# after downloading ADNI (docs/02):
python -m src.prepare_metadata
type data\metadata\audit_report.md
```

## How leakage is prevented (Stage 2)
1. **Subject-level splits.** `StratifiedGroupKFold(groups=PTID)` for the 70/15/15 dev split (20 grouped 5% bins → 14/3/3)
   and for 5-fold CV (an outer test fold plus an inner validation set for early stopping).
   Strata = class × ε4-carrier, so subgroup analysis has carriers in every partition.
2. **Assertions.** `assert_no_leakage` / `assert_cv_valid` fail the run if a PTID is in two partitions,
   is duplicated, or is missing. They also check that every subject is in an outer test fold exactly once.
3. **No cognitive inputs.** MMSE/CDR/ADAS/MoCA/FAQ, DX columns and FreeSurfer volumes are kept out of `cohort.csv`
   (checked by regex). They are stored separately in `posthoc_cognitive.csv`.
4. **Train-only statistics.** `cohort.csv` keeps raw values with NaNs. `TabularPreprocessor` is fit per split on training PTIDs,
   and `assert_not_fitted_on(val/test)` guards against using held-out subjects.
5. **One scan per subject**, within 120 days of the baseline exam. Primary scans are preferred over repeats.
   No image ID may be assigned to two subjects.

## Data citation
Data used in preparation of this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI)
database (adni.loni.usc.edu). Follow the ADNI Data Use Agreement and manuscript citation policy.

