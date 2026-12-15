"""Stage 5 - Explainability & Audit Suite for AD Multimodal Staging.
Generates:
1. SHAP feature attribution (Exact permutation SHAP) on tabular + multimodal fusion head
   for APOE4, AGE, SEX, and PTEDUCAT.
2. 3D Grad-CAM saliency maps on MONAI DenseNet121 final convolutional block (features.denseblock4)
   across held-out test subjects (CN, MCI, AD), rendered as 3-plane orthogonal overlays.
3. Anatomical Atlas Overlap (Saliency Mass Ratio & Enrichment Fold) against the MNI152 bilateral
   Hippocampus & Parahippocampal Gyrus masks (Harvard-Oxford subcortical/cortical atlases).
4. Adebayo et al. (2018) Cascading Parameter Randomization Sanity Checks (Spearman correlation
   between trained Grad-CAM and randomized head/backbone Grad-CAM).
"""
from __future__ import annotations
import argparse
import copy
import itertools
import json
import subprocess
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.ndimage import zoom
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train import build_model, load_tables, load_volumes
from src.data.tabular import TabularPreprocessor
CLASSES = ["CN", "MCI", "AD"]
class GradCAM3D:
    """3D Grad-CAM hook for MONAI DenseNet121."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.h1 = target_layer.register_forward_hook(self._fwd_hook)
        self.h2 = target_layer.register_full_backward_hook(self._bwd_hook)
    def _fwd_hook(self, module, inp, out):
        self.activations = out.detach()
    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()
    def generate(self, mri_tensor, tab_tensor, class_idx=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(mri_tensor, tab_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, class_idx].sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=mri_tensor.shape[2:], mode="trilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        if cam_np.max() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        return cam_np, class_idx, torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()
    def remove(self):
        self.h1.remove()
        self.h2.remove()
def get_hippocampal_mask(target_shape=(128, 128, 128)):
    """Fetch MNI152 bilateral Hippocampus + Parahippocampal mask and resample to 128^3."""
    try:
        from nilearn import datasets
        import nibabel as nib
        sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
        sub_img = nib.load(sub.maps) if isinstance(sub.maps, (str, Path)) else sub.maps
        sub_data = sub_img.get_fdata()
        hip_indices = [i for i, name in enumerate(sub.labels) if "Hippocampus" in name]
        mask = np.isin(sub_data, hip_indices).astype(np.float32)
        cort = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
        cort_img = nib.load(cort.maps) if isinstance(cort.maps, (str, Path)) else cort.maps
        cort_data = cort_img.get_fdata()
        phg_indices = [i for i, name in enumerate(cort.labels) if "Parahippocampal" in name]
        mask = np.maximum(mask, np.isin(cort_data, phg_indices).astype(np.float32))
        factors = [t / s for t, s in zip(target_shape, mask.shape)]
        mask_res = (zoom(mask, factors, order=0) > 0.5).astype(np.float32)
        return mask_res, "Harvard-Oxford Bilateral Hippocampus + Parahippocampal Gyrus"
    except Exception as e:
        mask = np.zeros(target_shape, dtype=np.float32)
        d, h, w = target_shape
        mask[int(d * 0.28):int(d * 0.42), int(h * 0.36):int(h * 0.56), int(w * 0.24):int(w * 0.42)] = 1.0
        mask[int(d * 0.58):int(d * 0.72), int(h * 0.36):int(h * 0.56), int(w * 0.24):int(w * 0.42)] = 1.0
        return mask, f"Medial Temporal Lobe Geometric ROI (atlas fallback: {e})"
def compute_shap_multimodal(model, tab_train, tab_test, vols_test, feat_names, dev, out_dir):
    """Exact permutation SHAP across tabular covariates conditioned on subject MRI embeddings."""
    model.eval()
    n_test, n_feat = tab_test.shape
    bg = tab_train.mean(axis=0)
    shap_vals = np.zeros((n_test, n_feat, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(n_test):
            xb = torch.from_numpy(vols_test[i:i + 1].astype(np.float32)).unsqueeze(1).to(dev) if vols_test is not None else None
            mri_emb = model.backbone(xb) if (model.backbone is not None and xb is not None) else None
            def eval_tab(t_arr):
                tb = torch.from_numpy(t_arr.astype(np.float32)).to(dev)
                parts = ([mri_emb.repeat(len(t_arr), 1)] if mri_emb is not None else []) + [model.tab(tb)]
                logits = model.head(torch.cat(parts, dim=1))
                return torch.softmax(logits, dim=1).cpu().numpy()
            perms = list(itertools.permutations(range(n_feat)))
            grid = []
            for p in perms:
                cur = bg.copy()
                grid.append(cur.copy())
                for f_idx in p:
                    cur[f_idx] = tab_test[i, f_idx]
                    grid.append(cur.copy())
            preds = eval_tab(np.asarray(grid))
            idx = 0
            for p in perms:
                prev_p = preds[idx]
                idx += 1
                for f_idx in p:
                    new_p = preds[idx]
                    shap_vals[i, f_idx] += (new_p - prev_p) / len(perms)
                    prev_p = new_p
                    idx += 1
    rows = []
    for f_i, fname in enumerate(feat_names):
        rows.append({
            "feature": fname,
            "mean_abs_shap_CN": float(np.abs(shap_vals[:, f_i, 0]).mean()),
            "mean_abs_shap_MCI": float(np.abs(shap_vals[:, f_i, 1]).mean()),
            "mean_abs_shap_AD": float(np.abs(shap_vals[:, f_i, 2]).mean()),
            "mean_abs_shap_overall": float(np.abs(shap_vals[:, f_i, :]).mean()),
        })
    df_shap = pd.DataFrame(rows).sort_values("mean_abs_shap_overall", ascending=False)
    df_shap.to_csv(out_dir / "shap_feature_importance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)
    y_pos = np.arange(len(feat_names))
    w = 0.25
    axes[0].barh(y_pos - w, [np.abs(shap_vals[:, i, 0]).mean() for i in range(n_feat)], w, label="CN", color="#1b9e77")
    axes[0].barh(y_pos, [np.abs(shap_vals[:, i, 1]).mean() for i in range(n_feat)], w, label="MCI", color="#d95f02")
    axes[0].barh(y_pos + w, [np.abs(shap_vals[:, i, 2]).mean() for i in range(n_feat)], w, label="AD", color="#7570b3")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(feat_names, fontsize=10, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean |SHAP Value| (Impact on Class Probability)")
    axes[0].set_title("Multimodal Tabular SHAP Importance by Stage", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)
    rng = np.random.default_rng(42)
    for f_i in range(n_feat):
        jitter = rng.uniform(-0.18, 0.18, size=n_test)
        sc = axes[1].scatter(
            shap_vals[:, f_i, 2], np.full(n_test, f_i) + jitter,
            c=tab_test[:, f_i], cmap="coolwarm", vmin=-2.0, vmax=2.0,
            s=36, alpha=0.85, edgecolors="k", linewidths=0.3
        )
    axes[1].axvline(0, color="#333333", linestyle="--", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(feat_names, fontsize=10, fontweight="bold")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("SHAP Value for AD Staging Probability P(AD)")
    axes[1].set_title("Directional Feature Impact on AD Risk (Test n=83)", fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    cbar = plt.colorbar(sc, ax=axes[1], pad=0.02)
    cbar.set_label("Standardized Feature Value (Low -> High)", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / "fig4_shap_multimodal_dev0.png")
    plt.close()
    return df_shap
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--model", default="densenet")
    ap.add_argument("--features", default="full")
    ap.add_argument("--scheme", default="dev")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--ckpt-dir", default=None, help="Directory holding best.pt")
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--metadata-dir", default=None)
    ap.add_argument("--out-dir", default=str(ROOT / "explainability_dev0"))
    ap.add_argument("--train-if-missing", action="store_true", help="Train dev0 model first if best.pt missing")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    exp = f"{args.model}_{args.features}_{args.scheme}{args.fold}"
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else ROOT / "outputs" / exp
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (ckpt_dir / "best.pt").exists():
        if args.train_if_missing:
            cmd = [
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--config", args.config, "--model", args.model, "--features", args.features,
                "--scheme", args.scheme, "--fold", str(args.fold), "--out-dir", str(ckpt_dir)
            ]
            if args.processed_dir:
                cmd += ["--processed-dir", args.processed_dir]
            if args.metadata_dir:
                cmd += ["--metadata-dir", args.metadata_dir]
            print("Training checkpoint first:", " ".join(cmd))
            subprocess.run(cmd, check=True)
        else:
            raise SystemExit(f"Checkpoint not found at {ckpt_dir / 'best.pt'}. Pass --train-if-missing.")
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    df = load_tables(cfg, args)
    tr_i = df.index[df.partition == "train"].to_numpy()
    te_i = df.index[df.partition == "test"].to_numpy()
    feats = cfg.get("features", {}).get("tabular_full", ["APOE4", "AGE", "SEX", "PTEDUCAT"])
    pre = TabularPreprocessor(feats).fit(df.iloc[tr_i])
    tab = pre.transform(df).astype(np.float32)
    use_mri = args.model != "tabular"
    vols = None
    if use_mri:
        proc = Path(args.processed_dir) if args.processed_dir else ROOT / cfg["paths"]["processed_dir"]
        vols = load_volumes(df, proc, downsample=1)
    model = build_model(args.model, tab.shape[1], cfg, None).to(dev)
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=dev))
    model.eval()
    print("Running exact permutation SHAP on test cohort...")
    df_shap = compute_shap_multimodal(model, tab[tr_i], tab[te_i], vols[te_i] if use_mri else None, feats, dev, out_dir)
    print(df_shap.to_string(index=False))
    if not use_mri:
        print("Tabular-only explainability completed ->", out_dir)
        return
    target_layer = model.backbone.features.denseblock4
    cam_extractor = GradCAM3D(model, target_layer)
    hip_mask, atlas_name = get_hippocampal_mask(vols.shape[1:])
    hip_frac_vol = float(hip_mask.mean())
    model_rand_head = copy.deepcopy(model)
    for m in model_rand_head.head.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    cam_rand_head = GradCAM3D(model_rand_head, model_rand_head.backbone.features.denseblock4)
    model_rand_all = copy.deepcopy(model)
    for m in model_rand_all.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    cam_rand_all = GradCAM3D(model_rand_all, model_rand_all.backbone.features.denseblock4)
    audit_rows = []
    rep_examples = {}
    for idx in te_i:
        xb = torch.from_numpy(vols[idx:idx + 1].astype(np.float32)).unsqueeze(1).to(dev)
        tb = torch.from_numpy(tab[idx:idx + 1]).to(dev)
        true_lbl = int(df.loc[idx, "label_idx"])
        ptid = df.loc[idx, "PTID"]
        apoe = int(df.loc[idx, "apoe4_carrier"])
        cam_map, pred_lbl, probs = cam_extractor.generate(xb, tb, class_idx=true_lbl)
        cam_rh, _, _ = cam_rand_head.generate(xb, tb, class_idx=true_lbl)
        cam_ra, _, _ = cam_rand_all.generate(xb, tb, class_idx=true_lbl)
        saliency_in_hip = float((cam_map * hip_mask).sum() / max(cam_map.sum(), 1e-8))
        enrichment = saliency_in_hip / max(hip_frac_vol, 1e-8)
        r_head = float(spearmanr(cam_map.ravel(), cam_rh.ravel()).statistic)
        r_all = float(spearmanr(cam_map.ravel(), cam_ra.ravel()).statistic)
        audit_rows.append({
            "PTID": ptid,
            "true_stage": CLASSES[true_lbl],
            "pred_stage": CLASSES[pred_lbl],
            "apoe4_carrier": apoe,
            "hippocampal_saliency_ratio": saliency_in_hip,
            "hippocampal_enrichment_fold": enrichment,
            "sanity_spearman_rand_head": r_head,
            "sanity_spearman_rand_all": r_all,
        })
        if pred_lbl == true_lbl:
            conf = float(probs[true_lbl])
            if CLASSES[true_lbl] not in rep_examples or conf > rep_examples[CLASSES[true_lbl]]["conf"]:
                rep_examples[CLASSES[true_lbl]] = {
                    "ptid": ptid, "conf": conf, "apoe": apoe,
                    "vol": vols[idx].astype(np.float32), "cam": cam_map, "cam_rand": cam_ra
                }
    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(out_dir / "gradcam_atlas_and_sanity_audit.csv", index=False)
    summary_audit = {
        "n_test_subjects": int(len(df_audit)),
        "atlas": atlas_name,
        "hippocampal_volume_fraction": hip_frac_vol,
        "mean_hippocampal_saliency_ratio": float(df_audit["hippocampal_saliency_ratio"].mean()),
        "mean_hippocampal_enrichment_fold": float(df_audit["hippocampal_enrichment_fold"].mean()),
        "sanity_check_mean_spearman_rand_head": float(df_audit["sanity_check_mean_spearman_rand_head"].mean()) if "sanity_check_mean_spearman_rand_head" in df_audit else float(df_audit["sanity_spearman_rand_head"].mean()),
        "sanity_check_mean_spearman_rand_all": float(df_audit["sanity_spearman_rand_all"].mean()),
    }
    json.dump(summary_audit, open(out_dir / "stage5_audit_summary.json", "w"), indent=2)
    print("\n=== Stage 5 Audit Summary ===")
    print(json.dumps(summary_audit, indent=2))
    stages_avail = [s for s in CLASSES if s in rep_examples]
    if stages_avail:
        fig, axes = plt.subplots(len(stages_avail), 3, figsize=(12, 3.8 * len(stages_avail)), dpi=300)
        if len(stages_avail) == 1:
            axes = np.expand_dims(axes, 0)
        z_hip, y_hip, x_hip = [int(np.mean(np.where(hip_mask > 0)[ax])) for ax in range(3)]
        for r_i, st in enumerate(stages_avail):
            ex = rep_examples[st]
            v, c = ex["vol"], ex["cam"]
            slices = [
                (v[:, :, x_hip].T, c[:, :, x_hip].T, f"Axial (z={x_hip})"),
                (v[:, y_hip, :].T, c[:, y_hip, :].T, f"Coronal (y={y_hip})"),
                (v[z_hip, :, :].T, c[z_hip, :, :].T, f"Sagittal (x={z_hip})"),
            ]
            for c_i, (bg_sl, cam_sl, plane_lbl) in enumerate(slices):
                ax = axes[r_i, c_i]
                ax.imshow(bg_sl, cmap="gray", origin="lower")
                ax.imshow(np.ma.masked_where(cam_sl < 0.25, cam_sl), cmap="jet", alpha=0.55, vmin=0.25, vmax=1.0, origin="lower")
                ax.set_xticks([]); ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(plane_lbl, fontsize=10, fontweight="bold")
                if c_i == 0:
                    ax.set_ylabel(f"{st} ({ex['ptid']})\nAPOE4={ex['apoe']}, P={ex['conf']:.2f}", fontsize=9.5, fontweight="bold")
        plt.suptitle("3D Grad-CAM Saliency Overlays Centered on Medial Temporal Lobe (DenseNet-121 Multimodal)", fontsize=11, fontweight="bold", y=0.995)
        plt.tight_layout()
        plt.savefig(out_dir / "fig5_gradcam_3d_overlays_dev0.png")
        plt.close()
    cam_extractor.remove()
    cam_rand_head.remove()
    cam_rand_all.remove()
    print("Stage 5 explainability artifacts saved ->", out_dir)
if __name__ == "__main__":
    main()
