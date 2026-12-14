# 01 — Environment setup (Windows laptop + Kaggle)

## A. Local Windows machine (Stages 1–3: curation and preprocessing)

1. **Install Python 3.11 (64-bit)** from python.org. Tick *"Add python.exe to PATH"*.
   Python 3.10 and 3.12 also work. Avoid 3.13 because TensorFlow wheels for it lag behind.
2. **Enable long paths.** IDA folder names are deep, and Windows' default 260-character limit breaks unzipping.
   Open PowerShell **as Administrator** and run:
   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
     -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
   ```
   Then restart. Also keep the repo close to the drive root, e.g. `C:\ad\ad-multimodal`.
3. **Create the virtual environment** (normal PowerShell, inside the repo folder):
   ```powershell
   cd C:\ad\ad-multimodal
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   python -m pip install --upgrade pip
   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   python scripts\check_environment.py
   ```
4. **VS Code:** open the folder, then *Ctrl+Shift+P → Python: Select Interpreter → .venv*.
5. **Test Stage 2 without any ADNI data:**
   ```powershell
   pytest -q                         # 18 tests, about 5 s
   ```

> **Why two requirement files?** ANTsPyNet's `brain_extraction` runs on TensorFlow,
> which you only need locally. On Kaggle you need only PyTorch, which is preinstalled, plus MONAI, NiBabel and SHAP.
> Keeping them apart avoids a 2 GB TensorFlow install on Kaggle and CUDA conflicts.

## B. Kaggle (Stages 4–5: training and explainability)

1. Kaggle → *Create → New Notebook* → *Settings → Accelerator: GPU T4 x1*, *Internet: On*.
2. Upload **two private Datasets**. Never make ADNI data public, because the DUA forbids it:
   * `ad-code`: this repo without `data/raw` (`src/`, `config.yaml`, `requirements-kaggle.txt`)
   * `ad-processed`: `data/processed/*.npy` (Stage 3 output) and `data/metadata/*.csv`
3. First cell:
   ```python
   !pip install -q -r /kaggle/input/ad-code/requirements-kaggle.txt
   import torch, monai; print(torch.__version__, torch.version.cuda, monai.__version__)
   ```
   If `torch < 2.8`, MONAI 1.6 still imports but isn't officially supported.
   In that case pin `monai==1.5.1` in `requirements-kaggle.txt`.
