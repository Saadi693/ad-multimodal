"""Stage 4 - training for the AD multimodal project.

Models   : tabular | densenet | resnet18   (MRI backbones are 3D)
Features : none | demographics | full      (tabular side of the fusion)
Ablations (proposal):
  tabular-only        --model tabular   --features full
  MRI-only            --model densenet  --features none
  MRI + demographics  --model densenet  --features demographics
  MRI + all four      --model densenet  --features full
  (same with --model resnet18)

Run from the project root (the folder that holds config.yaml):
  python scripts/train.py --model densenet --features full
  python scripts/train.py --model densenet --features none --smoke      # quick check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES = ["CN", "MCI", "AD"]
LABELS = [0, 1, 2]


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y, pred, prob=None):
    y, pred = np.asarray(y), np.asarray(pred)
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(precision_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class_f1": [float(v) for v in f1_score(y, pred, labels=LABELS, average=None, zero_division=0)],
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
        "auc_ovr_macro": None,
    }
    if prob is not None and len(np.unique(y)) == len(LABELS):
        try:
            out["auc_ovr_macro"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=LABELS))
        except ValueError:
            pass
    return out


# ----------------------------------------------------------------------------- data
def load_tables(cfg, args):
    meta = Path(args.metadata_dir) if args.metadata_dir else ROOT / cfg["paths"]["metadata_dir"]
    cohort = pd.read_csv(meta / "cohort.csv")
    splits = pd.read_csv(meta / "splits.csv")
    sp = splits[(splits["scheme"] == args.scheme) & (splits["fold"] == args.fold)]
    if sp.empty:
        raise SystemExit("No rows for scheme=%r fold=%r. Available:\n%s" % (
            args.scheme, args.fold, splits.groupby(["scheme", "fold"]).size()))
    df = cohort.merge(sp[["PTID", "partition"]], on="PTID", how="inner")
    if "val" not in set(df["partition"]):
        # CV scheme without a val partition: carve 15% of train, stratified, by PTID (one row per PTID)
        from sklearn.model_selection import train_test_split
        tr = df[df["partition"] == "train"]
        _, va_ids = train_test_split(tr["PTID"], test_size=0.15, random_state=args.seed,
                                     stratify=tr["label_idx"].astype(str) + tr["apoe4_carrier"].astype(str))
        df.loc[df["PTID"].isin(va_ids), "partition"] = "val"
    return df.reset_index(drop=True)


def load_volumes(df, proc_dir, downsample):
    import torch
    import torch.nn.functional as F
    vols = []
    for pt in df["PTID"]:
        v = np.load(Path(proc_dir) / f"{pt}.npy")           # float16, 128^3, [0,1]
        if downsample > 1:
            t = torch.from_numpy(v.astype(np.float32))[None, None]
            t = F.avg_pool3d(t, downsample)
            v = t[0, 0].numpy().astype(np.float16)
        vols.append(v)
    return np.stack(vols)                                    # N,D,H,W float16


# ----------------------------------------------------------------------------- model
def build_model(kind, n_tab, cfg, medicalnet_weights):
    import torch
    import torch.nn as nn
    mc = cfg.get("model", {})
    emb = int(mc.get("embedding_dim", 256))
    th = int(mc.get("tabular_hidden", 32))
    fh = int(mc.get("fusion_hidden", 64))
    dp = float(mc.get("dropout", 0.3))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = None
            self.tab = None
            d = 0
            if kind == "densenet":
                from monai.networks.nets import DenseNet121
                self.backbone = DenseNet121(spatial_dims=3, in_channels=1, out_channels=emb)
                d += emb
            elif kind == "resnet18":
                from monai.networks.nets import resnet18
                r = resnet18(pretrained=False, spatial_dims=3, n_input_channels=1,
                             feed_forward=False, shortcut_type="A", bias_downsample=True,
                             conv1_t_stride=2)   # MedicalNet strides 2 on all axes
                if medicalnet_weights and Path(medicalnet_weights).exists():
                    sd = torch.load(medicalnet_weights, map_location="cpu")
                    sd = sd.get("state_dict", sd)
                    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
                    res = r.load_state_dict(sd, strict=False)
                    print("MedicalNet weights loaded. missing=%d unexpected=%d" %
                          (len(res.missing_keys), len(res.unexpected_keys)))
                    if res.missing_keys:
                        print("  missing (first 5):", res.missing_keys[:5])
                else:
                    print("WARNING: MedicalNet weights not found -> ResNet-18 is RANDOMLY initialised.")
                self.backbone = nn.Sequential(r, nn.Flatten(), nn.Linear(512, emb))
                d += emb
            if n_tab > 0:
                self.tab = nn.Sequential(
                    nn.Linear(n_tab, th), nn.LayerNorm(th), nn.GELU(), nn.Dropout(dp),
                    nn.Linear(th, th), nn.LayerNorm(th), nn.GELU())
                d += th
            self.head = nn.Sequential(nn.Linear(d, fh), nn.GELU(), nn.Dropout(dp), nn.Linear(fh, 3))

        def forward(self, mri, tab):
            parts = []
            if self.backbone is not None:
                parts.append(self.backbone(mri))
            if self.tab is not None:
                parts.append(self.tab(tab))
            return self.head(torch.cat(parts, dim=1))

    return Net()


# ----------------------------------------------------------------------------- augmentation (GPU)
def augment(x, ac, g):
    """x: B,1,D,H,W on device. Random LR flip, small rotation + translation, noise (brain only)."""
    import math
    import torch
    import torch.nn.functional as F
    B = x.shape[0]
    dev = x.device
    flip_p = float(ac.get("flip_lr_prob", 0.5))
    rot = math.radians(float(ac.get("rotate_deg", 10)))
    tr_vox = float(ac.get("translate_vox", 4))
    noise_std = float(ac.get("gaussian_noise_std", 0.01))
    noise_p = float(ac.get("gaussian_noise_prob", 0.3))

    flip = torch.rand(B, device=dev, generator=g) < flip_p
    x = torch.where(flip.view(B, 1, 1, 1, 1), torch.flip(x, dims=[2]), x)   # axis 2 = array axis 0 = left-right

    ang = (torch.rand(B, 3, device=dev, generator=g) * 2 - 1) * rot
    cx, cy, cz = torch.cos(ang[:, 0]), torch.cos(ang[:, 1]), torch.cos(ang[:, 2])
    sx, sy, sz = torch.sin(ang[:, 0]), torch.sin(ang[:, 1]), torch.sin(ang[:, 2])
    R = torch.zeros(B, 3, 3, device=dev)
    R[:, 0, 0] = cy * cz;            R[:, 0, 1] = -cy * sz;           R[:, 0, 2] = sy
    R[:, 1, 0] = sx * sy * cz + cx * sz; R[:, 1, 1] = -sx * sy * sz + cx * cz; R[:, 1, 2] = -sx * cy
    R[:, 2, 0] = -cx * sy * cz + sx * sz; R[:, 2, 1] = cx * sy * sz + sx * cz;  R[:, 2, 2] = cx * cy
    half = x.shape[-1] / 2.0
    t = (torch.rand(B, 3, device=dev, generator=g) * 2 - 1) * tr_vox / half
    theta = torch.cat([R, t.unsqueeze(-1)], dim=2)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    do_noise = (torch.rand(B, device=dev, generator=g) < noise_p).view(B, 1, 1, 1, 1)
    noise = torch.randn(x.shape, device=dev, generator=g) * noise_std
    x = torch.where(do_noise & (x > 0), x + noise, x)
    return x.clamp_(0, 1)


# ----------------------------------------------------------------------------- loops
def batches(idx, bs, shuffle, rng):
    idx = np.array(idx)
    if shuffle:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def predict(model, vols, tab, y, idx, dev, bs, use_mri, amp, tta=False):
    """Softmax probabilities. tta=True averages the scan and its left-right mirror (axis 2 = LR)."""
    import torch
    model.eval()
    probs = []
    with torch.no_grad():
        for b in batches(idx, bs, False, None):
            xb = (torch.from_numpy(vols[b].astype(np.float32)).unsqueeze(1).to(dev) if use_mri else None)
            tb = torch.from_numpy(tab[b]).to(dev) if tab is not None else None
            with torch.autocast(device_type=dev.type, enabled=amp):
                lo = model(xb, tb)
                p = torch.softmax(lo.float(), 1)
                if tta and xb is not None:
                    p = 0.5 * (p + torch.softmax(model(torch.flip(xb, dims=[2]), tb).float(), 1))
            probs.append(p.cpu().numpy())
    p = np.concatenate(probs)
    return p, p.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--model", choices=["tabular", "densenet", "resnet18"], required=True)
    ap.add_argument("--features", choices=["none", "demographics", "full"], default="none")
    ap.add_argument("--scheme", default="dev")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--downsample", type=int, default=1, help="2 -> 64^3 volumes (CPU tests / memory fallback)")
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--metadata-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--weights", default=None, help="MedicalNet resnet_18_23dataset.pth")
    ap.add_argument("--lr-backbone", type=float, default=None, help="override config lr_backbone")
    ap.add_argument("--lr-head", type=float, default=None, help="override config lr_head")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="0.1 is a common value (regularises over-confident outputs)")
    ap.add_argument("--select-by", choices=["f1", "auc", "loss"], default="f1",
                    help="validation criterion that picks the best epoch / drives early stopping")
    ap.add_argument("--tta", action="store_true", help="test-time augmentation: average scan + left-right mirror")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 24 subjects, 1 epoch, 64^3")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from src.data.tabular import TabularPreprocessor

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    tc, ac = cfg.get("training", {}), cfg.get("augmentation", {})
    seed = args.seed if args.seed is not None else int(cfg.get("project", {}).get("seed", 42))
    epochs = args.epochs or int(tc.get("epochs", 60))
    bs = args.batch_size or int(tc.get("batch_size", 2))
    accum = args.accum or int(tc.get("grad_accum_steps", 4))
    patience = int(tc.get("early_stopping_patience", 12))
    lr_bb = args.lr_backbone if args.lr_backbone is not None else float(tc.get("lr_backbone", 1e-5))
    lr_head = args.lr_head if args.lr_head is not None else float(tc.get("lr_head", 1e-3))
    wd = float(tc.get("weight_decay", 1e-4))
    if args.smoke:
        epochs, args.downsample = 1, max(args.downsample, 2)

    np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                       ("cpu" if args.device == "auto" else args.device))
    amp = dev.type == "cuda" and bool(tc.get("amp", True))
    print(f"device={dev} amp={amp} model={args.model} features={args.features} "
          f"scheme={args.scheme} fold={args.fold} bs={bs}x{accum}")

    df = load_tables(cfg, args)
    if args.smoke:
        df = pd.concat([g.head(8) for _, g in df.groupby("partition")]).reset_index(drop=True)
    tr_i = df.index[df.partition == "train"].to_numpy()
    va_i = df.index[df.partition == "val"].to_numpy()
    te_i = df.index[df.partition == "test"].to_numpy()
    print("subjects  train=%d val=%d test=%d" % (len(tr_i), len(va_i), len(te_i)))
    y = df["label_idx"].to_numpy().astype(int)
    print("train class counts:", np.bincount(y[tr_i], minlength=3).tolist())

    # tabular features (scaler / imputer fitted on TRAIN ONLY)
    fcfg = cfg.get("features", {})
    feats = {"none": [], "demographics": fcfg.get("demographics", ["AGE", "SEX", "PTEDUCAT"]),
             "full": fcfg.get("tabular_full", ["APOE4", "AGE", "SEX", "PTEDUCAT"])}[args.features]
    if args.model == "tabular" and not feats:
        raise SystemExit("--model tabular needs --features demographics or full")
    tab, n_tab = None, 0
    exp = f"{args.model}_{args.features}_{args.scheme}{args.fold}" + ("_smoke" if args.smoke else "")
    print(f"lr backbone={lr_bb:g} head={lr_head:g}")
    out = Path(args.out_dir) if args.out_dir else ROOT / cfg["paths"].get("outputs_dir", "outputs") / exp
    out.mkdir(parents=True, exist_ok=True)
    if feats:
        pre = TabularPreprocessor(feats).fit(df.iloc[tr_i])
        pre.assert_not_fitted_on(df.iloc[np.concatenate([va_i, te_i])]["PTID"].tolist())
        tab = pre.transform(df).astype(np.float32)
        n_tab = tab.shape[1]
        pre.to_json(out / "tabular_preprocessor.json")
        print("tabular features:", feats, "->", n_tab, "columns")

    use_mri = args.model != "tabular"
    vols = None
    if use_mri:
        proc = Path(args.processed_dir) if args.processed_dir else ROOT / cfg["paths"]["processed_dir"]
        t0 = time.time()
        vols = load_volumes(df, proc, args.downsample)
        print("volumes", vols.shape, vols.dtype, "%.0fs" % (time.time() - t0))

    wpath = args.weights or str(ROOT / cfg.get("model", {}).get("medicalnet_weights", "weights/resnet_18_23dataset.pth"))
    model = build_model(args.model, n_tab, cfg, wpath).to(dev)
    print("parameters: %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

    counts = np.bincount(y[tr_i], minlength=3).astype(float)
    cw = torch.tensor(len(tr_i) / (3 * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=args.label_smoothing)
    bb = list(model.backbone.parameters()) if model.backbone is not None else []
    bb_ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in bb_ids]
    groups = ([{"params": bb, "lr": lr_bb}] if bb else []) + [{"params": rest, "lr": lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    g = torch.Generator(device=dev); g.manual_seed(seed)

    best_score, best_f1, best_ep, bad, log = -1e9, -1.0, -1, 0, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        chunks = [b for b in batches(tr_i, bs, True, rng) if len(b) >= 2]
        for k, b in enumerate(chunks, 1):
            xb = None
            if use_mri:
                xb = torch.from_numpy(vols[b].astype(np.float32)).unsqueeze(1).to(dev)
                xb = augment(xb, ac, g)
            tb = torch.from_numpy(tab[b]).to(dev) if tab is not None else None
            yb = torch.from_numpy(y[b]).to(dev)
            with torch.autocast(device_type=dev.type, enabled=amp):
                loss = crit(model(xb, tb).float(), yb)
            scaler.scale(loss / accum).backward()
            tot += float(loss.detach()); nb += 1
            if k % accum == 0 or k == len(chunks):
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        sched.step()
        pv, pr = predict(model, vols, tab, y, va_i, dev, bs, use_mri, amp)
        m = compute_metrics(y[va_i], pr, pv)
        val_loss = float(-np.mean(np.log(np.clip(pv[np.arange(len(va_i)), y[va_i]], 1e-7, 1.0))))
        row = {"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": val_loss, "val_macro_f1": m["macro_f1"],
               "val_acc": m["accuracy"], "val_auc": m["auc_ovr_macro"], "sec": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print("ep %2d  loss %.4f  val loss %.4f  val F1 %.4f  acc %.4f  (%.0fs)" %
              (ep, row["train_loss"], val_loss, m["macro_f1"], m["accuracy"], row["sec"]))
        score = {"f1": m["macro_f1"], "auc": m["auc_ovr_macro"] or 0.0, "loss": -val_loss}[args.select_by]
        if score > best_score:
            best_score, best_f1, best_ep, bad = score, m["macro_f1"], ep, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                print("early stop (best epoch %d)" % best_ep); break

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    res = {"experiment": exp, "best_epoch": best_ep, "best_val_macro_f1": best_f1, "features": feats,
           "settings": {"seed": seed, "label_smoothing": args.label_smoothing, "select_by": args.select_by,
                        "tta": bool(args.tta), "lr_backbone": lr_bb, "lr_head": lr_head}}
    pv, pr = predict(model, vols, tab, y, va_i, dev, bs, use_mri, amp, tta=args.tta)
    res["val"] = compute_metrics(y[va_i], pr, pv)
    pt, pr = predict(model, vols, tab, y, te_i, dev, bs, use_mri, amp, tta=args.tta)
    res["test"] = compute_metrics(y[te_i], pr, pt)
    car = df["apoe4_carrier"].to_numpy()[te_i]
    res["test_by_apoe4_carrier"] = {}
    for val, name in [(1, "carrier"), (0, "non_carrier")]:
        s = car == val
        if s.sum():
            res["test_by_apoe4_carrier"][name] = compute_metrics(y[te_i][s], pr[s], pt[s])
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    pd.DataFrame({"PTID": df["PTID"].to_numpy()[te_i], "label": y[te_i], "pred": pr,
                  "apoe4_carrier": car, **{f"p_{c}": pt[:, i] for i, c in enumerate(CLASSES)}}
                 ).to_csv(out / "test_predictions.csv", index=False)
    t = res["test"]
    print("\nTEST  n=%d  acc %.3f  macro-F1 %.3f  AUC %s" % (t["n"], t["accuracy"], t["macro_f1"], t["auc_ovr_macro"]))
    print("confusion (rows=true CN/MCI/AD):", t["confusion_matrix"])
    print("saved ->", out)


if __name__ == "__main__":
    main()
