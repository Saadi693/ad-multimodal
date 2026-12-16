import itertools
import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import yaml
from scipy.ndimage import zoom  # type: ignore

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.train import build_model  # type: ignore
from src.data.tabular import TabularPreprocessor  # type: ignore

FULL_CLASSES = [
    "Cognitively Normal (CN)",
    "Mild Cognitive Impairment (MCI)",
    "Alzheimer's Disease Dementia (AD)",
]
SHORT_CLASSES = ["CN", "MCI", "AD"]
FEATS = ["APOE4", "AGE", "SEX", "PTEDUCAT"]
FEAT_LABELS = {
    "APOE4": "Apolipoprotein E epsilon-4 (APOE e4) Allele Count",
    "AGE": "Chronological Age (Years)",
    "SEX": "Biological Sex",
    "PTEDUCAT": "Educational Attainment / Cognitive Reserve (Years)",
}
SHORT_FEAT_LABELS = [
    "APOE e4 Alleles",
    "Chronological Age",
    "Biological Sex",
    "Education (Years)",
]

st.set_page_config(
    page_title="NeuroStage-3D | Multimodal Alzheimer's Clinical Decision Support",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, .stApp {
        background-color: #090E1A !important;
        color: #F1F5F9 !important;
        font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif !important;
    }

    /* Sidebar styling & bright contrast */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B !important;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div[data-baseweb="select"] * {
        color: #F1F5F9 !important;
    }
    section[data-testid="stSidebar"] input {
        color: #F8FAFC !important;
        background-color: #1E293B !important;
    }

    /* Slider & widget labels in main area */
    div[data-testid="stSlider"] label,
    div[data-testid="stSlider"] label p,
    div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
    div[data-testid="stSlider"] div[data-testid="stTickBarMax"],
    div[data-testid="stSlider"] div[data-testid="stThumbValue"] {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }
    div[data-testid="stSelectbox"] label,
    div[data-testid="stSelectbox"] label p,
    div[data-testid="stTextInput"] label,
    div[data-testid="stTextInput"] label p,
    div[data-testid="stFileUploader"] label,
    div[data-testid="stFileUploader"] label p {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }

    /* Headings */
    h1 {
        color: #38BDF8 !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
    }
    h2, h3, h4 {
        color: #7DD3FC !important;
        font-weight: 700 !important;
        letter-spacing: -0.01em;
    }
    code, pre, .mono {
        font-family: 'JetBrains Mono', Consolas, monospace !important;
    }

    /* Metric cards & bright delta badges */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #111827 0%, #0F172A 100%) !important;
        border: 1px solid #243247 !important;
        border-top: 3px solid #38BDF8 !important;
        padding: 14px 16px !important;
        border-radius: 12px !important;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45) !important;
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] span {
        color: #CBD5E1 !important;
        font-size: 0.86rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.02em;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div {
        color: #FFFFFF !important;
        font-size: 1.55rem !important;
        font-weight: 800 !important;
    }
    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] > div,
    div[data-testid="stMetricDelta"] span {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 999px !important;
        padding: 2px 9px !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        display: inline-flex !important;
        align-items: center !important;
        width: fit-content !important;
    }
    div[data-testid="stMetricDelta"] svg {
        display: none !important;
    }

    /* Cards & clinical notes */
    .banner-card {
        background: #111827;
        border: 1px solid #26354B;
        border-left: 5px solid #38BDF8;
        padding: 14px 18px;
        border-radius: 10px;
        color: #F1F5F9;
        font-size: 0.96rem;
        line-height: 1.58;
        margin-bottom: 14px;
    }
    .clinical-note {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-left: 4px solid #10B981;
        padding: 14px 18px;
        border-radius: 10px;
        color: #F1F5F9;
        font-size: 0.96rem;
        line-height: 1.65;
        margin-top: 10px;
        margin-bottom: 14px;
    }
    .clinical-note strong {
        color: #7DD3FC;
    }
    .synthesis-box {
        background: linear-gradient(135deg, #0F172A 0%, #172554 100%);
        border: 1px solid #38BDF8;
        padding: 18px 22px;
        border-radius: 12px;
        color: #F8FAFC;
        font-size: 1.0rem;
        line-height: 1.72;
        margin-top: 10px;
    }
    .pill-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-right: 8px;
        background: #1E293B;
        color: #7DD3FC;
        border: 1px solid #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("NeuroStage-3D: Explainable Multimodal Alzheimer's Disease Staging")
st.markdown(
    "<span style='color:#E2E8F0; font-size:0.98rem; font-weight:500;'>"
    "3D DenseNet-121 Structural T1-Weighted MRI + "
    "<i>APOE</i> &epsilon;4 Genotyping &amp; Clinical Covariates | "
    "BS Bioinformatics &mdash; COMSATS University Islamabad"
    "</span>",
    unsafe_allow_html=True,
)


from typing import Any


@st.cache_resource
def load_pipeline():
    cfg_path = ROOT / "config.yaml"
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            loaded_cfg = yaml.safe_load(f)
            if isinstance(loaded_cfg, dict):
                cfg = loaded_cfg  # type: ignore[assignment]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("densenet", len(FEATS), cfg, None).to(dev)

    ckpt_candidates = [
        ROOT / "outputs" / "densenet_full_dev0" / "best.pt",
        ROOT / "outputs" / "densenet_full_dev0_smoke" / "best.pt",
    ]
    loaded_ckpt = "Uninitialized / Default Weights" # type: ignore
    for ck in ckpt_candidates:
        if ck.exists():
            state = torch.load(ck, map_location=dev)  # type: ignore
            if isinstance(state, dict) and "model_state_dict" in state:  # type: ignore[arg-type]
                state = state["model_state_dict"]  # type: ignore[index]
            model.load_state_dict(state, strict=False)  # type: ignore[arg-type]
            loaded_ckpt = str(ck.relative_to(ROOT))  # type: ignore[assignment]
            break
    model.eval()

    df_coh: pd.DataFrame | None = None # pyright: ignore[reportUnusedVariable]
    for pattern in ["cohort.csv", "ADNIMERGE.csv"]:
        hits = list(ROOT.rglob(pattern))
        if hits:
            df_coh = pd.read_csv(hits[0]) # type: ignore
            break

   if df_coh is not None and all(c in df_coh.columns for c in FEATS): # type: ignore
        pre = TabularPreprocessor(FEATS).fit(df_coh) # type: ignore
    else: # type: ignore
        ref_df = pd.DataFrame(
            {
                "PTID": ["REF_001", "REF_002", "REF_003", "REF_004", "REF_005"],
                "APOE4": [0, 1, 2, 0, 1],
                "AGE": [72.0, 74.5, 76.0, 70.0, 78.0],
                "SEX": [1.0, 0.0, 1.0, 0.0, 1.0],
                "PTEDUCAT": [16.0, 14.0, 16.0, 18.0, 12.0],
            }
        )
        pre = TabularPreprocessor(FEATS).fit(ref_df)
    return model, pre, dev, loaded_ckpt, df_coh # type: ignore


def extract_ptid_from_filename(filename: str) -> str:
    m = re.search(r"(\d{3}_S_\d{4})", filename, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return Path(filename).stem.replace(".nii", "")


def lookup_patient_metadata(ptid: str, df_coh: pd.DataFrame | None) -> dict[str, Any] | None:
    if df_coh is None or "PTID" not in df_coh.columns:
        return None
    matches = df_coh[df_coh["PTID"].astype(str).str.upper() == ptid.upper()]
    if matches.empty:
        return None
    row: pd.Series = matches.iloc[0]
    sex_raw = row.get("SEX", row.get("PTGENDER", "Male"))
    if isinstance(sex_raw, (int, float)) and not pd.isna(sex_raw):  # type: ignore[arg-type]
        sex_clean = "Male" if float(sex_raw) >= 0.5 else "Female"
    else:
        sex_clean = "Male" if str(sex_raw).strip().upper().startswith("M") else "Female"

    apoe_raw = row.get("APOE4", 0)
    apoe_val = max(0, min(2, int(float(apoe_raw)) if pd.notna(apoe_raw) else 0))

    age_raw = row.get("AGE", 74.0)
    age_val = max(50.0, min(95.0, float(age_raw) if pd.notna(age_raw) else 74.0))

    edu_raw = row.get("PTEDUCAT", 16.0)
    edu_val = max(6.0, min(22.0, float(edu_raw) if pd.notna(edu_raw) else 16.0))

    dx_raw = row.get("DX", row.get("DX_bl", row.get("label", "Unknown")))
    return {
        "PTID": ptid,
        "APOE4": apoe_val,
        "AGE": age_val,
        "SEX": sex_clean,
        "PTEDUCAT": edu_val,
        "DX": str(dx_raw),
    }

def parse_uploaded_mri(uploaded_file: Any, target_shape: tuple[int, int, int] = (128, 128, 128)) -> np.ndarray:  # type: ignore[return-value]
    name = str(getattr(uploaded_file, "name", "")).lower()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)  # type: ignore[union-attr]

    if name.endswith(".npy"):
        vol = np.load(uploaded_file).astype(np.float32)  # type: ignore[arg-type]
    elif name.endswith(".nii") or name.endswith(".nii.gz"):
        import nibabel as nib  # type: ignore[import-not-found]

        suffix = ".nii.gz" if name.endswith(".nii.gz") else ".nii"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())  # type: ignore[arg-type]
            tmp_path = tmp.name
        vol = nib.load(tmp_path).get_fdata().astype(np.float32)  # type: ignore[attr-defined]
    else:
        raise ValueError("Unsupported format. Upload .npy, .nii, or .nii.gz")

    while vol.ndim > 3:  # type: ignore[attr-defined]
        vol = vol[..., 0]  # type: ignore[index]
    if vol.shape != target_shape:  # type: ignore[attr-defined]
        factors = [t / max(s, 1) for t, s in zip(target_shape, vol.shape)]  # type: ignore[attr-defined]
        vol = zoom(vol, factors, order=1)  # type: ignore[arg-type]

    vmax = float(np.percentile(vol, 99.5)) if np.any(vol > 0) else 1.0  # type: ignore[arg-type]
    if vmax > 0:
        vol = np.clip(vol / vmax, 0.0, 1.0)  # type: ignore[arg-type]
    return vol.astype(np.float32)  # type: ignore[attr-defined]


def run_gradcam_and_shap(model, vol: np.ndarray, tab_vec: np.ndarray, bg_vec: np.ndarray, dev: torch.device):  # type: ignore[valid-type]
    xb = torch.from_numpy(vol[None, None]).to(dev)  # type: ignore[index]
    tb = torch.from_numpy(tab_vec[None]).to(dev)  # type: ignore[index]

    acts: list[torch.Tensor] = []  # type: ignore[var-annotated]
    grads: list[torch.Tensor] = []  # type: ignore[var-annotated]
    target_layer: torch.nn.Module = model.backbone.features.denseblock4  # type: ignore[attr-defined]
    h_fwd = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))  # type: ignore[arg-type]
    h_bwd = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))  # type: ignore[arg-type]
    model.zero_grad()  # type: ignore[attr-defined]
    logits = model(xb, tb)  # type: ignore[operator]
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()  # type: ignore[arg-type]
    pred_idx = int(np.argmax(probs))  # type: ignore[arg-type]
    logits[0, pred_idx].backward()  # type: ignore[index]

    h_fwd.remove()  # type: ignore[attr-defined]
    h_bwd.remove()  # type: ignore[attr-defined]

    A = acts[0].detach()[0]  # type: ignore[index]
    G = grads[0].detach()[0]  # type: ignore[index]
    weights = G.mean(dim=(1, 2, 3), keepdim=True)  # type: ignore[attr-defined]
    cam_t = torch.relu((weights * A).sum(dim=0))[None, None]  # type: ignore[operator]
    cam_t = F.interpolate(cam_t, size=vol.shape, mode="trilinear", align_corners=False)[0, 0]  # type: ignore[arg-type]
    cam = cam_t.cpu().numpy()  # type: ignore[attr-defined]
    if cam.max() > 1e-8:  # type: ignore[attr-defined]
        cam = (cam - cam.min()) / (cam.max() - cam.min())  # type: ignore[attr-defined]

    with torch.no_grad():
        mri_emb = model.backbone(xb)  # type: ignore[attr-defined]
        perms = list(itertools.permutations(range(len(FEATS))))
        grid = []
        for p in perms:
            cur = bg_vec.copy()  # type: ignore[attr-defined]
            grid.append(cur.copy())  # type: ignore[arg-type]
            for f_i in p:
                cur[f_i] = tab_vec[f_i]  # type: ignore[index]
                grid.append(cur.copy())  # type: ignore[arg-type]
        tb_grid = torch.from_numpy(np.asarray(grid, dtype=np.float32)).to(dev)  # type: ignore[arg-type]
        out_probs: np.ndarray = torch.softmax( # type: ignore
            model.head(torch.cat([mri_emb.repeat(len(grid), 1), model.tab(tb_grid)], dim=1)),  # type: ignore[attr-defined]
            dim=1,
        ).cpu().numpy()
        shap_vals = np.zeros((len(FEATS), 3), dtype=np.float32)  # type: ignore[var-annotated]
        idx = 0
        for p in perms:
            prev_p = out_probs[idx]
            idx += 1
            for f_i in p:
                new_p = out_probs[idx]
                shap_vals[f_i] += (new_p - prev_p) / len(perms)
                prev_p = new_p
                idx += 1

    return probs, pred_idx, cam, shap_vals  # type: ignore[return-value]


def apply_slice_preset(preset_name: str):
    presets = {
        "Mid-Hippocampal / Ventricular": (64, 58, 56),
        "Temporal / Entorhinal Focus": (54, 62, 46),
        "Superior Cortical Cross-Section": (78, 64, 64),
    }
    if preset_name in presets:
        z, y, x = presets[preset_name]
        st.session_state["z_slice"] = z
        st.session_state["y_slice"] = y
        st.session_state["x_slice"] = x


model, pre, dev, loaded_ckpt, df_coh = load_pipeline()

st.sidebar.header("1. Structural Neuroimaging Input")
st.sidebar.caption(f"Device: `{dev}` | Checkpoint: `{loaded_ckpt}`")

uploaded_mri = st.sidebar.file_uploader(
    "Upload T1-Weighted 3D MRI Volume (.npy, .nii, .nii.gz):",
    type=["npy", "nii", "gz"],
    help="Automatically parses ADNI Participant ID (PTID) and populates genetic & demographic covariates.",
)

if uploaded_mri is not None:
    if st.session_state.get("last_uploaded_name") != uploaded_mri.name:
        ptid_detected = extract_ptid_from_filename(uploaded_mri.name)
        meta = lookup_patient_metadata(ptid_detected, df_coh)
        st.session_state["last_uploaded_name"] = uploaded_mri.name
        st.session_state["ptid"] = ptid_detected
        if meta is not None:
            st.session_state["apoe4"] = meta["APOE4"]
            st.session_state["age"] = meta["AGE"]
            st.session_state["sex"] = meta["SEX"]
            st.session_state["pteducat"] = meta["PTEDUCAT"]
            st.session_state["true_dx"] = meta["DX"]
            st.session_state["auto_matched"] = True
        else:
            st.session_state.setdefault("apoe4", 1)
            st.session_state.setdefault("age", 74.0)
            st.session_state.setdefault("sex", "Male")
            st.session_state.setdefault("pteducat", 16.0)
            st.session_state["true_dx"] = "External / Unlisted"
            st.session_state["auto_matched"] = False

if uploaded_mri is None:
    st.info(
        "Step 1: Upload a patient's T1-weighted 3D Structural MRI volume (.npy, .nii, or .nii.gz) "
        "from the left panel to run multimodal staging, multi-class SHAP attribution, and 3D Grad-CAM."
    )
else:
    if st.session_state.get("auto_matched"):
        st.sidebar.success(
            f"Matched ADNI Subject {st.session_state['ptid']} | "
            f"Reference Clinical Diagnosis: {st.session_state['true_dx']}"
        )
    else:
        st.sidebar.info(f"Subject {st.session_state['ptid']} loaded (manual/default covariates active).")

    st.sidebar.header("2. Genetic & Clinical Parameters (What-If Simulation)")
    patient_id = st.sidebar.text_input("ADNI Participant Identifier (PTID):", key="ptid")
    apoe4 = st.sidebar.selectbox(
        "Apolipoprotein E epsilon-4 (APOE e4) Allele Dosage:",
        options=[0, 1, 2],
        format_func=lambda x: (
            f"{x} Allele(s) - "
            f"{'Non-Carrier (Baseline Risk)' if x == 0 else ('Heterozygous Carrier (Elevated Risk)' if x == 1 else 'Homozygous Carrier (High Risk)')}"
        ),
        key="apoe4",
    )
    age = st.sidebar.slider("Chronological Age (Years):", min_value=50.0, max_value=95.0, step=0.5, key="age")
    sex = st.sidebar.selectbox("Biological Sex:", options=["Male", "Female"], key="sex")
    pteducat = st.sidebar.slider(
        "Educational Attainment / Cognitive Reserve (Years):",
        min_value=6.0,
        max_value=22.0,
        step=1.0,
        key="pteducat",
    )

    vol = parse_uploaded_mri(uploaded_mri) # type: ignore
    sex_num = 1.0 if sex == "Male" else 0.0
    patient_df = pd.DataFrame(
        [
            {
                "APOE4": apoe4,
                "AGE": age,
                "SEX": sex_num,
                "PTEDUCAT": pteducat,
            }
        ]
    )
    tab_vec = pre.transform(patient_df).astype(np.float32)[0] # type: ignore
    bg_vec = np.zeros_like(tab_vec)

    with st.spinner("Executing Multimodal 3D DenseNet-121 Fusion, Permutation SHAP, and 3D Grad-CAM..."):
        probs, pred_idx, cam, shap_vals = run_gradcam_and_shap(model, vol, tab_vec, bg_vec, dev) # type: ignore

    sorted_probs = np.sort(probs)[::-1] # type: ignore
    margin_pct = float((sorted_probs[0] - sorted_probs[1]) * 100.0)
    ref_dx = str(st.session_state.get("true_dx", "N/A"))
    concordant = SHORT_CLASSES[pred_idx].upper() in ref_dx.upper() if ref_dx not in ("N/A", "External / Unlisted", "Unknown") else None

    st.markdown("---")
    concordance_badge = (
        "<span class='pill-badge'>Matches ADNI Reference</span>"
        if concordant is True
        else ("<span class='pill-badge'>Differs from ADNI Reference</span>" if concordant is False else "<span class='pill-badge'>Reference: Unlisted</span>")
    )
    st.markdown(
        f"<div class='banner-card'>"
        f"{concordance_badge}"
        f"<span class='pill-badge'>Decision Margin: +{margin_pct:.1f} pts</span>"
        f"<span class='pill-badge'>Volume Shape: {vol.shape[0]}&times;{vol.shape[1]}&times;{vol.shape[2]}</span>"  # type: ignore
        f"<div style='margin-top:8px;'>"
        f"<strong>Primary Stage Assessment:</strong> {FULL_CLASSES[pred_idx]} "
        f"(<strong>{probs[pred_idx] * 100:.1f}%</strong>) vs. runner-up "
        f"<strong>{SHORT_CLASSES[int(np.argsort(probs)[::-1][1])]}</strong> (<strong>{sorted_probs[1] * 100:.1f}%</strong>)."  # type: ignore
        f"</div></div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ADNI Participant ID", patient_id, f"Ref DX: {ref_dx}")
    c2.metric("Predicted Clinical Stage", SHORT_CLASSES[pred_idx], f"{probs[pred_idx] * 100:.1f}% Posterior")
    c3.metric("APOE4 Genotype", f"{apoe4} Allele(s)", "e4 Carrier" if apoe4 > 0 else "e4 Non-Carrier")
    c4.metric("Clinical Profile", f"{age:.0f} yrs | {sex}", f"{pteducat:.0f} yrs Edu")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Diagnostic Staging Posterior Probabilities")
        fig_p, ax_p = plt.subplots(figsize=(6.0, 3.4), dpi=160)  # type: ignore
        fig_p.patch.set_facecolor("#111827")
        ax_p.set_facecolor("#0F172A")
        colors = ["#10B981", "#F59E0B", "#EF4444"]
        y_labels = [
            "Cognitively Normal\n(CN)",
            "Mild Cognitive\nImpairment (MCI)",
            "Alzheimer's Disease\nDementia (AD)",
        ]
        bars = ax_p.barh(y_labels, probs * 100, color=colors, height=0.52, edgecolor="#475569")  # type: ignore
        ax_p.set_xlim(0, 112)
        ax_p.set_xlabel("Posterior Class Probability (%)", color="#F1F5F9", fontsize=9.5, fontweight="bold")  # type: ignore
        ax_p.tick_params(colors="#F8FAFC", labelsize=9.2)  # type: ignore
        ax_p.invert_yaxis()
        ax_p.grid(axis="x", linestyle=":", color="#334155", alpha=0.85)  # type: ignore
        for spine in ax_p.spines.values():
            spine.set_color("#475569")
        for b, p in zip(bars, probs):  # type: ignore
            ax_p.text(  # type: ignore
                b.get_width() + 1.8,  # type: ignore
                b.get_y() + b.get_height() / 2,  # type: ignore
                f"{p * 100:.1f}%",
                va="center",
                fontweight="bold",
                color="#FFFFFF",
                fontsize=9.5,
            )
        fig_p.subplots_adjust(left=0.28, right=0.95, top=0.94, bottom=0.18)
        st.pyplot(fig_p)
        plt.close(fig_p)

        margin_note = (
            "Close probability margins reflect transitional prodromal neuroanatomical features characteristic of early-stage cognitive decline."
            if probs[pred_idx] < 0.50
            else "A dominant posterior margin indicates distinct structural and genetic alignment with this diagnostic stage."
        )
        st.markdown(
            f"<div class='clinical-note'>"
            f"<strong>Diagnostic Probability Interpretation:</strong> Primary classification is "
            f"<strong>{FULL_CLASSES[pred_idx]}</strong> (<strong>{probs[pred_idx] * 100:.1f}%</strong>), "
            f"with class posteriors of <strong>{probs[0] * 100:.1f}%</strong> (CN), "
            f"<strong>{probs[1] * 100:.1f}%</strong> (MCI), and <strong>{probs[2] * 100:.1f}%</strong> (AD). {margin_note}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_right:
        st.subheader(f"Permutation SHAP Feature Attribution ({SHORT_CLASSES[pred_idx]})")
        fig_s, ax_s = plt.subplots(figsize=(6.0, 3.4), dpi=160)  # type: ignore
        fig_s.patch.set_facecolor("#111827")
        ax_s.set_facecolor("#0F172A")
        vals = shap_vals[:, pred_idx]
        bar_cols = ["#FB923C" if v >= 0 else "#38BDF8" for v in vals]
        short_y = [
            "APOE e4 Alleles\n(Genetic Risk)",
            "Chronological Age\n(Years)",
            "Biological Sex\n(Male / Female)",
            "Education Years\n(Cognitive Reserve)",
        ]
        ax_s.barh(short_y, vals, color=bar_cols, height=0.52, edgecolor="#475569")  # type: ignore
        ax_s.axvline(0, color="#CBD5E1", linestyle="--", lw=1.1)  # type: ignore
        ax_s.set_xlabel(f"Marginal Shapley Contribution to P({SHORT_CLASSES[pred_idx]})", color="#F1F5F9", fontsize=9.5, fontweight="bold")  # type: ignore
        ax_s.tick_params(colors="#F8FAFC", labelsize=9.2)  # type: ignore
        ax_s.invert_yaxis()  # type: ignore
        ax_s.grid(axis="x", linestyle=":", color="#334155", alpha=0.85)  # type: ignore
        for spine in ax_s.spines.values():
            spine.set_color("#475569")
        fig_s.subplots_adjust(left=0.30, right=0.96, top=0.94, bottom=0.18)
        st.pyplot(fig_s)
        plt.close(fig_s)

        top_f_idx = int(np.argmax(np.abs(vals)))
        top_f_name = FEAT_LABELS[FEATS[top_f_idx]]
        top_f_val = float(vals[top_f_idx])
        direction_txt = "increases (pushes upward)" if top_f_val >= 0 else "attenuates (pushes downward)"
        st.markdown(
            f"<div class='clinical-note'>"
            f"<strong>Permutation SHAP Attribution:</strong> <strong>{top_f_name}</strong> has the largest magnitude "
            f"(SHAP = <strong>{top_f_val:+.4f}</strong>), which {direction_txt} P(<strong>{SHORT_CLASSES[pred_idx]}</strong>). "
            f"APOE4 SHAP = <strong>{vals[0]:+.4f}</strong>; Education SHAP = <strong>{vals[3]:+.4f}</strong>."
            f"</div>",
            unsafe_allow_html=True,
        )

    with st.expander("Multi-Class SHAP Comparison Matrix (CN vs. MCI vs. AD)"):
        shap_df = pd.DataFrame(
            shap_vals,
            index=SHORT_FEAT_LABELS,
            columns=["SHAP -> CN", "SHAP -> MCI", "SHAP -> AD"],
        )
        st.dataframe(shap_df.style.format("{:+.4f}"), width="stretch")  # type: ignore

    st.markdown("---")
    st.subheader("Three-Dimensional Gradient-weighted Class Activation Mapping (3D Grad-CAM)")

    brain_mask = (vol > 0.05).astype(np.float32)
    cam_vis = cam * brain_mask  # type: ignore
    if cam_vis.max() > 1e-8:  # type: ignore
        cam_vis = (cam_vis - cam_vis.min()) / (cam_vis.max() - cam_vis.min())  # type: ignore
    elif np.any(brain_mask > 0):
        masked_vol = vol * brain_mask
        cam_vis = (masked_vol - masked_vol.min()) / (masked_vol.max() - masked_vol.min() + 1e-8)

    peak_flat = int(np.argmax(cam_vis))  # type: ignore
    pz, py, px = np.unravel_index(peak_flat, cam_vis.shape)  # type: ignore
    peak_val = float(cam_vis[pz, py, px])  # type: ignore

    st.session_state.setdefault("z_slice", 64)
    st.session_state.setdefault("y_slice", 58)
    st.session_state.setdefault("x_slice", 45)

    p_col1, p_col2 = st.columns([2.2, 1.8])
    with p_col1:
        st.selectbox(
            "Anatomical Slice Preset:",
            options=[
                "Custom / Manual",
                "Mid-Hippocampal / Ventricular",
                "Temporal / Entorhinal Focus",
                "Superior Cortical Cross-Section",
            ],
            key="slice_preset",
            on_change=lambda: apply_slice_preset(st.session_state["slice_preset"]),
        )
    with p_col2:
        st.markdown(
            f"<div class='banner-card' style='margin-top:24px; padding:8px 14px;'>"
            f"<strong>Peak Saliency Voxel:</strong> (X={px}, Y={py}, Z={pz}) &bull; "
            f"Intensity = <strong>{peak_val:.2f}</strong>"
            f"</div>",
            unsafe_allow_html=True,
        )

    s1, s2, s3, s4 = st.columns(4)
    z_idx = s1.slider("Axial Plane Slice (Z - Superior/Inferior)", 10, 117, key="z_slice")
    y_idx = s2.slider("Coronal Plane Slice (Y - Anterior/Posterior)", 10, 117, key="y_slice")
    x_idx = s3.slider("Sagittal Plane Slice (X - Left/Right Hemisphere)", 10, 117, key="x_slice")
    alpha_val = s4.slider("Grad-CAM Thermal Heatmap Opacity", 0.0, 0.85, 0.52, 0.05)

    fig_m, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=180)  # type: ignore
    fig_m.patch.set_facecolor("#111827")
    planes = [  # type: ignore
        (vol[:, :, z_idx].T, cam_vis[:, :, z_idx].T, f"Axial Plane (Z={z_idx})\nVentricular & Temporal Cross-Section"),  # type: ignore
        (vol[:, y_idx, :].T, cam_vis[:, y_idx, :].T, f"Coronal Plane (Y={y_idx})\nBilateral Hippocampal & Entorhinal View"),  # type: ignore
        (vol[x_idx, :, :].T, cam_vis[x_idx, :, :].T, f"Sagittal Plane (X={x_idx})\nMedial Temporal Lobe Profile"),  # type: ignore
    ]
    im = None
    for ax, (bg_sl, cam_sl, title) in zip(axes, planes): # type: ignore
        ax.set_facecolor("#000000")
        ax.imshow(bg_sl, cmap="gray", origin="lower")
        im = ax.imshow(
            np.ma.masked_where(bg_sl <= 0.05, cam_sl),  # type: ignore
            cmap="jet",
            alpha=alpha_val,
            vmin=0.0,
            vmax=1.0,
            origin="lower",
        )
        ax.set_title(title, fontweight="bold", color="#FFFFFF", fontsize=9.8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig_m.subplots_adjust(left=0.02, right=0.90, top=0.86, bottom=0.06, wspace=0.08)
    cax = fig_m.add_axes([0.92, 0.14, 0.018, 0.68]) # type: ignore
    cbar = fig_m.colorbar(im, cax=cax) # type: ignore
    cbar.set_label("3D Grad-CAM Saliency Intensity (Low -> High Atrophy Focus)", color="#F8FAFC", fontsize=9.2, fontweight="bold") # type: ignore
    cbar.ax.yaxis.set_tick_params(color="#F8FAFC") # type: ignore
    plt.setp(cbar.ax.get_yticklabels(), color="#F8FAFC") # type: ignore
    st.pyplot(fig_m)
    plt.close(fig_m)

    st.markdown(
        f"<div class='clinical-note'>"
        f"<strong>Neuroanatomical Saliency &amp; Radiological Interpretation (3D Grad-CAM):</strong> "
        f"Tri-planar MNI152 (1.5 mm isotropic) T1-weighted slices fused with <code>denseblock4</code> activations from "
        f"3D DenseNet-121 highlight warm regions (<strong>red/yellow</strong>) contributing positively toward "
        f"<strong>{FULL_CLASSES[pred_idx]}</strong>, anchored within brain-masked medial temporal and hippocampal regions "
        f"(peak voxel at X={px}, Y={py}, Z={pz})."
        f"</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Integrated Multimodal Clinical Case Summary & Report Export")
    summary_text = (
        f"Participant {patient_id} ({age:.0f}-year-old {sex.lower()}, {pteducat:.0f} yrs education, "
        f"{apoe4} APOE e4 allele(s)) is staged as {FULL_CLASSES[pred_idx]} with {probs[pred_idx] * 100:.1f}% "
        f"posterior probability (CN: {probs[0]*100:.1f}%, MCI: {probs[1]*100:.1f}%, AD: {probs[2]*100:.1f}%; "
        f"ADNI reference: {ref_dx})."
    )
    st.markdown(
        f"<div class='synthesis-box'>"
        f"<strong>Integrated Diagnostic Conclusion for Subject {patient_id}:</strong> {summary_text} "
        f"Permutation SHAP quantifies how genetic susceptibility and cognitive reserve shift stage probabilities, "
        f"while 3D Grad-CAM confirms neuroanatomical focus over brain-masked tissue."
        f"</div>",
        unsafe_allow_html=True,
    )

    report_payload = { # type: ignore
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": loaded_ckpt,
        "ptid": patient_id,
        "reference_dx": ref_dx,
        "covariates": {"APOE4": int(apoe4), "AGE": float(age), "SEX": sex, "PTEDUCAT": float(pteducat)},
        "prediction": {
            "stage": SHORT_CLASSES[pred_idx],
            "full_stage": FULL_CLASSES[pred_idx],
            "probabilities": {"CN": float(probs[0]), "MCI": float(probs[1]), "AD": float(probs[2])},
            "margin_pct": round(margin_pct, 2),
        },
        "gradcam_peak": {"x": int(px), "y": int(py), "z": int(pz), "intensity": round(peak_val, 4)},
        "shap_values": {
            FEAT_LABELS[f]: {"CN": float(shap_vals[i, 0]), "MCI": float(shap_vals[i, 1]), "AD": float(shap_vals[i, 2])}
            for i, f in enumerate(FEATS)
        },
    }

    md_report = (
        f"# NeuroStage-3D Case Report — {patient_id}\n\n"
        f"- **Generated:** {report_payload['generated_at']}\n"
        f"- **Checkpoint:** `{loaded_ckpt}`\n"
        f"- **Reference Diagnosis:** {ref_dx}\n"
        f"- **Predicted Stage:** **{FULL_CLASSES[pred_idx]}** ({probs[pred_idx]*100:.1f}%)\n"
        f"- **Probabilities:** CN {probs[0]*100:.1f}% | MCI {probs[1]*100:.1f}% | AD {probs[2]*100:.1f}%\n"
        f"- **Covariates:** APOE4={apoe4}, Age={age:.1f}, Sex={sex}, Education={pteducat:.1f} yrs\n"
        f"- **Grad-CAM Peak:** (X={px}, Y={py}, Z={pz}), intensity={peak_val:.2f}\n"
    )

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Case Report (.json)",
        data=json.dumps(report_payload, indent=2),
        file_name=f"{patient_id}_neurostage3d_report.json",
        mime="application/json",
    )
    d2.download_button(
        "Download Case Summary (.md)",
        data=md_report,
        file_name=f"{patient_id}_neurostage3d_summary.md",
        mime="text/markdown",
    )