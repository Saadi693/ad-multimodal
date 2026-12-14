#!/usr/bin/env python
"""Stage 3 - CPU preprocessing: N4 -> skull-strip -> MNI (rigid+affine) -> fixed crop -> normalise.

Reads data/metadata/cohort.csv (written by src.prepare_metadata) and, for every subject,
writes data/processed/<PTID>.npy (float16, 128x128x128, values in [0, 1]).

Every subject is resampled onto the SAME MNI grid (target_spacing_mm) and cropped with the
SAME box, so voxel (i, j, k) is the same anatomical location in all subjects. No per-subject
resizing is done.

Usage (from the ad-multimodal folder):
    python scripts/preprocess.py --limit 1                 # timing test on one scan
    python scripts/preprocess.py                           # all subjects (resumable)
    python scripts/preprocess.py --shard 0/2               # run half the cohort (use 2 terminals)
    python scripts/preprocess.py --template path/to/MNI152_T1_1mm.nii.gz
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


# ----------------------------------------------------------------------------
# Pure numpy helpers (no ANTs needed)
# ----------------------------------------------------------------------------
def crop_pad(arr: np.ndarray, start: np.ndarray, size: int) -> np.ndarray:
    """Return a size^3 box whose corner is ``start``; zero-pad where it leaves the array."""
    start = np.asarray(start, dtype=int)
    out = np.zeros((size, size, size), dtype=arr.dtype)
    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(start + size, np.array(arr.shape))
    if np.any(src_hi <= src_lo):
        return out
    dst_lo = src_lo - start
    dst_hi = dst_lo + (src_hi - src_lo)
    out[dst_lo[0]:dst_hi[0], dst_lo[1]:dst_hi[1], dst_lo[2]:dst_hi[2]] = \
        arr[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]]
    return out


def crop_start_from_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Corner of a size^3 box centred on the bounding box of a binary brain mask."""
    idx = np.argwhere(mask > 0)
    lo, hi = idx.min(axis=0), idx.max(axis=0)
    centre = (lo + hi) // 2
    return centre - size // 2


def normalise(vol: np.ndarray, clip_pcts=(1.0, 99.0)):
    """Clip to percentiles computed on brain voxels only, scale to [0, 1], zero the background."""
    mask = vol > 0
    if mask.sum() < 1000:
        raise ValueError(f"brain mask too small ({int(mask.sum())} voxels)")
    lo, hi = np.percentile(vol[mask], clip_pcts)
    if hi <= lo:
        raise ValueError("degenerate intensity range")
    out = np.clip(vol, lo, hi)
    out = (out - lo) / (hi - lo)
    out[~mask] = 0.0
    return out.astype(np.float32), mask


# ----------------------------------------------------------------------------
# ANTs parts
# ----------------------------------------------------------------------------
def reg_kwargs(ants, seed: int) -> dict:
    return {"random_seed": seed} if "random_seed" in inspect.signature(ants.registration).parameters else {}


def brain_mask(ants, antspynet, img):
    prob = antspynet.brain_extraction(img, modality="t1")
    mask = ants.threshold_image(prob, 0.5, 2.0, 1, 0)
    try:
        mask = ants.iMath(mask, "GetLargestComponent")
    except Exception:
        pass
    return mask


def load_template(ants, antspynet, pp: dict, processed_dir: Path, template_path: str | None):
    """Skull-stripped MNI template at target spacing + its mask + the fixed crop corner (cached)."""
    tdir = processed_dir / "_template"
    tdir.mkdir(parents=True, exist_ok=True)
    brain_p, mask_p, crop_p = tdir / "mni_brain.nii.gz", tdir / "mni_mask.nii.gz", tdir / "crop.json"
    size = int(pp["crop_size"][0])
    if brain_p.exists() and mask_p.exists() and crop_p.exists():
        meta = json.loads(crop_p.read_text())
        if meta.get("size") == size and meta.get("spacing") == float(pp["target_spacing_mm"]):
            return ants.image_read(str(brain_p)), ants.image_read(str(mask_p)), np.array(meta["start"])
    src = template_path or ants.get_ants_data("mni")
    tpl = ants.image_read(str(src))
    sp = float(pp["target_spacing_mm"])
    tpl = ants.resample_image(tpl, (sp, sp, sp), use_voxels=False, interp_type=4)
    mask = brain_mask(ants, antspynet, tpl)
    brain = tpl * mask
    start = crop_start_from_mask(mask.numpy(), size)
    ants.image_write(brain, str(brain_p))
    ants.image_write(mask, str(mask_p))
    crop_p.write_text(json.dumps({"size": size, "spacing": sp, "start": [int(s) for s in start],
                                  "template": str(src), "grid": list(brain.shape)}, indent=2))
    return brain, mask, start


def preprocess_one(ants, antspynet, nifti_path: Path, tpl_brain, tpl_mask, start, pp: dict, seed: int):
    size = int(pp["crop_size"][0])
    tm = {}
    t = time.time()
    img = ants.image_read(str(nifti_path))
    if img.dimension == 4:
        img = ants.slice_image(img, axis=3, idx=0)
    img = ants.image_clone(img, "float")
    tm["t_read"] = time.time() - t
    # Skull-strip first, then run N4 INSIDE the brain mask: much faster than N4 on the whole
    # head (it was ~100 s of ~150 s per scan) and the bias field is estimated on brain only.
    t = time.time()
    mask = brain_mask(ants, antspynet, img)
    n_native = int(mask.sum())
    tm["t_skullstrip"] = time.time() - t
    t = time.time()
    if pp.get("n4_bias_correction", True):
        img = ants.n4_bias_field_correction(img, mask=mask, shrink_factor=4)
    brain = img * mask
    tm["t_n4"] = time.time() - t

    t = time.time()
    kw = reg_kwargs(ants, seed)
    r1 = ants.registration(fixed=tpl_brain, moving=brain, type_of_transform="Rigid", **kw)
    tm["t_rigid"] = time.time() - t
    t = time.time()
    r2 = ants.registration(fixed=tpl_brain, moving=brain, type_of_transform="Affine",
                           initial_transform=r1["fwdtransforms"], **kw)
    tm["t_affine"] = time.time() - t
    warped = r2["warpedmovout"].numpy().astype(np.float32)

    tpl_arr, tpl_m = tpl_brain.numpy(), tpl_mask.numpy() > 0
    ncc = float(np.corrcoef(warped[tpl_m], tpl_arr[tpl_m])[0, 1])

    box = crop_pad(warped, start, size)
    vol, bmask = normalise(box, tuple(pp.get("clip_percentiles", [1.0, 99.0])))
    info = {"native_brain_voxels": n_native, "mni_brain_voxels": int(bmask.sum()),
            "reg_ncc": round(ncc, 4),
            "mask_touches_crop_edge": bool(bmask[0].any() or bmask[-1].any() or bmask[:, 0].any()
                                           or bmask[:, -1].any() or bmask[:, :, 0].any() or bmask[:, :, -1].any())}
    info.update({k: round(v, 1) for k, v in tm.items()})
    return vol, info


def save_qc_png(vol: np.ndarray, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    c = [s // 2 for s in vol.shape]
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    for a, sl in zip(ax, (vol[c[0]], vol[:, c[1]], vol[:, :, c[2]])):
        a.imshow(np.rot90(sl), cmap="gray", vmin=0, vmax=1)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N subjects")
    ap.add_argument("--ptid", default=None, help="process one subject")
    ap.add_argument("--shard", default=None, help="i/n: process every n-th subject starting at i")
    ap.add_argument("--template", default=None, help="path to an MNI152 T1 template (.nii/.nii.gz)")
    ap.add_argument("--force", action="store_true", help="redo subjects that already have a .npy")
    ap.add_argument("--threads", type=int, default=None,
                    help="threads per process (use 2 when running 2 shards on 4 cores)")
    args = ap.parse_args()
    if args.threads:
        os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.threads)
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)

    import ants
    import antspynet
    from src.utils.config import load_config

    cfg = load_config(args.config)
    pp = cfg["preprocessing"]
    seed = int(cfg["project"]["seed"])
    paths = cfg["paths_abs"]
    nifti_root, meta_dir, out_dir = Path(paths["adni_nifti_root"]), Path(paths["metadata_dir"]), Path(paths["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qc").mkdir(exist_ok=True)

    cohort = pd.read_csv(meta_dir / "cohort.csv")
    if args.ptid:
        cohort = cohort[cohort["PTID"] == args.ptid]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        cohort = cohort.iloc[i::n]
    if args.limit:
        cohort = cohort.head(args.limit)
    tag = args.shard.replace("/", "of") if args.shard else "all"
    log_path = out_dir / f"preprocess_log_{tag}.csv"

    t0 = time.time()
    print("loading template + models (first run downloads weights; this can take a few minutes)...")
    tpl_brain, tpl_mask, start = load_template(ants, antspynet, pp, out_dir, args.template)
    print(f"template ready in {time.time() - t0:.0f}s | grid {tpl_brain.shape} | crop corner {start.tolist()}")

    todo = len(cohort)
    for k, row in enumerate(cohort.itertuples(index=False), 1):
        ptid = row.PTID
        out_path = out_dir / f"{ptid}.npy"
        if out_path.exists() and not args.force:
            continue
        t1 = time.time()
        rec = {"PTID": ptid, "status": "ok", "seconds": None, "error": ""}
        try:
            vol, info = preprocess_one(ants, antspynet, nifti_root / row.nifti_relpath, tpl_brain, tpl_mask,
                                       start, pp, seed)
            np.save(out_path, vol.astype(np.float16))
            save_qc_png(vol, out_dir / "qc" / f"{ptid}.png")
            rec.update(info)
        except Exception as e:  # keep going; the log says what failed
            rec.update(status="failed", error=f"{type(e).__name__}: {e}"[:200])
            traceback.print_exc()
        rec["seconds"] = round(time.time() - t1, 1)
        pd.DataFrame([rec]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
        stages = " ".join(f"{n[2:]}={rec[n]}" for n in ("t_read", "t_skullstrip", "t_n4", "t_rigid", "t_affine") if n in rec)
        print(f"[{k}/{todo}] {ptid} {rec['status']} {rec['seconds']}s "
              f"ncc={rec.get('reg_ncc', '-')} edge={rec.get('mask_touches_crop_edge', '-')} | {stages}", flush=True)
    print(f"done. log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
