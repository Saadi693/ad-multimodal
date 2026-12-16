# ================================================================================
NEUROSTAGE-3D DEPLOYMENT & INTEGRATION LOG
Project: NeuroStage-3D — Explainable Multimodal Alzheimer's Disease Staging
Repository: https://github.com/Saadi693/ad-multimodal (branch: main)
Institution: COMSATS University Islamabad (BS Bioinformatics Capstone)

\[2026-12-15 12:11:55 PKT\] \[LOCAL CHECKPOINT INTEGRATION\]

* Source Archive: C:\\Users\\Pc Planet\\Downloads\\best.zip (46,690,238 bytes / 44.53 MB, 745 entries)

* Action: Verified PyTorch ZIP archive structure (best/data.pkl, best/data/\*) and copied directly without extraction to:
  C:\\Users\\Pc Planet\\Downloads\\ad-multimodal-stage1-2\\ad-multimodal\\outputs\\densenet_full_dev0\\best.pt

* Model Architecture: 3D DenseNet-121 + Tabular Fusion MLP (11.53M parameters, dev fold 0, trained on 546 ADNI volumes)

* Status: SUCCESS (Checkpoint verified on disk: 46,690,238 bytes)

\[2026-12-15 12:25:00 PKT\] \[LOCAL STREAMLIT DASHBOARD VERIFICATION\]

* Environment: Python 3.11 (.venv) at C:\\Users\\Pc Planet\\Downloads\\ad-multimodal-stage1-2\\ad-multimodal

* Command: python -m streamlit run app.py

* Endpoint: http://localhost:8502

* Verified Test Cases:

  1. Subject 002_S_0559 (002_S_0559.npy, 4.0 MB) -> Auto-matched PTID, Reference DX: CN, tri-planar 3D Grad-CAM + Permutation SHAP rendered.

  2. Subject 002_S_4213 (002_S_4213.npy, 4.0 MB) -> Auto-matched PTID, Reference DX: CN, staged as MCI (49.1% posterior probability).

* UI & Pipeline Refinements Applied:

  * Upgraded dark-theme typography (Plus Jakarta Sans / JetBrains Mono) and fixed st.metric delta badge contrast.

  * Replaced synthetic two-Gaussian Grad-CAM fallback with normalized brain-masked MRI intensity (vol \* brain_mask).

  * Added decision margin banner, multi-class SHAP comparison matrix (CN/MCI/AD), anatomical slice presets, peak saliency voxel locator, and JSON/Markdown case report downloads.

* Status: SUCCESS

\[2026-12-15 12:48:00 PKT\] \[GITHUB REPOSITORY SYNCHRONIZATION\]

* Remote: origin -> https://github.com/Saadi693/ad-multimodal.git

* Commit: 7ce8c7b..84474b8 (main -> main)

* Diff Summary: 1 file changed (app.py), 442 insertions(+), 215 deletions(-)

* Note: Large local model weights (outputs/densenet_full_dev0/best.pt) excluded from Git tracking via .gitignore.

* Status: SUCCESS

\[2026-12-16 17:15:00 PKT\] \[STREAMLIT COMMUNITY CLOUD DEPLOYMENT\]

* Platform: Streamlit Community Cloud (share.streamlit.io)

* Repo / Branch / Entrypoint: Saadi693/ad-multimodal | main | app.py

* Runtime Configuration: Python 3.11 (adjusted from default 3.14 for PyTorch/MONAI/SciPy/Nibabel wheel compatibility)

* Incident #1 (Runtime Traceback on Cloud Boot):

  * Error: KeyError: 'PTID' at src/data/tabular.py line 58 inside TabularPreprocessor.fit(ref_df)

  * Root Cause: Fallback reference DataFrame (ref_df) in app.py load_pipeline() lacked the 'PTID' identifier column when cohort CSVs were absent in the cloud container.

  * Resolution: Added "PTID": \["REF_001", "REF_002", "REF_003", "REF_004", "REF_005"\] and numeric "SEX": \[1.0, 0.0, 1.0, 0.0, 1.0\] to ref_df, fixed else-block indentation, and verified syntax with `python -m py_compile app.py`.

* Status: PATCHED & READY FOR REBOOT / VERIFICATION

# ================================================================================
POST-DEPLOYMENT VERIFICATION CHECKLIST
\[x\] Local .venv checkpoint verified at outputs/densenet_full_dev0/best.pt (44.53 MB)
\[x\] Local Streamlit UI tested end-to-end on localhost:8502
\[x\] Codebase pushed to GitHub (Saadi693/ad-multimodal, branch main)
\[x\] Python 3.11 selected on Streamlit Community Cloud
\[ \] Confirm commit of ref_df 'PTID' patch to origin/main and reboot cloud app
\[ \] Test .npy volume upload and report export on live \*.streamlit.app URL