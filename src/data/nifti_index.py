"""Index downloaded ADNI NIfTI files and pick exactly one baseline T1 per subject.

LONI IDA unpacks downloads into a fixed layout::

    ADNI/<PTID>/<Series_Description>/<YYYY-MM-DD_HH_MM_SS.0>/I<ImageID>/
        ADNI_<PTID>_MR_<Series_Description>_br_raw_<YYYYMMDDHHMMSSmmm>_S<Series>_I<ImageID>.nii

This module parses PTID, image ID, series ID, description and acquisition
date from that path. It works on the folder layout alone, so it doesn't break
when the zip is renamed or a few subjects are moved. The optional IDA
collection CSV is used to cross-check what was parsed.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PTID_RE = re.compile(r"(\d{3}_S_\d{4})")
IMAGE_ID_RE = re.compile(r"_I(\d+)\.nii(?:\.gz)?$", re.IGNORECASE)
IMAGE_DIR_RE = re.compile(r"^I(\d+)$")
SERIES_RE = re.compile(r"_S(\d+)_I\d+\.nii", re.IGNORECASE)
FILE_DATETIME_RE = re.compile(r"_(\d{8})\d*_S\d+_I\d+\.nii", re.IGNORECASE)
DIR_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_")
REPEAT_RE = re.compile(r"repeat|_rep\b|\brep\b", re.IGNORECASE)

INDEX_COLUMNS = [
    "PTID", "image_id", "series_id", "image_description", "acq_date",
    "is_repeat", "nifti_path", "nifti_relpath",
]


def parse_adni_nifti_path(path: Path, root: Path) -> dict | None:
    """Parse one NIfTI path into metadata, or return ``None`` if it has no PTID.

    Args:
        path: Absolute path to a ``.nii``/``.nii.gz`` file.
        root: The NIfTI root folder; ``nifti_relpath`` is stored relative to it
            (POSIX style) so the cohort table is portable to Kaggle.
    """
    parts = path.parts
    ptid_idx = next((i for i, p in enumerate(parts) if PTID_RE.fullmatch(p)), None)
    m_ptid = PTID_RE.search(path.name) if ptid_idx is None else None
    if ptid_idx is None and m_ptid is None:
        return None
    ptid = parts[ptid_idx] if ptid_idx is not None else m_ptid.group(1)

    # Series description = folder directly under the PTID folder (IDA layout)
    description = ""
    if ptid_idx is not None and ptid_idx + 1 < len(parts) - 1:
        description = parts[ptid_idx + 1]

    image_id: int | None = None
    m = IMAGE_ID_RE.search(path.name)
    if m:
        image_id = int(m.group(1))
    else:
        for p in reversed(parts[:-1]):
            md = IMAGE_DIR_RE.match(p)
            if md:
                image_id = int(md.group(1))
                break

    series_id = None
    ms = SERIES_RE.search(path.name)
    if ms:
        series_id = int(ms.group(1))

    acq_date = pd.NaT
    mf = FILE_DATETIME_RE.search(path.name)
    if mf:
        acq_date = pd.to_datetime(mf.group(1), format="%Y%m%d", errors="coerce")
    if pd.isna(acq_date):
        for p in parts:
            md = DIR_DATE_RE.match(p)
            if md:
                acq_date = pd.to_datetime(md.group(1), format="%Y-%m-%d", errors="coerce")
                break

    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()

    return {
        "PTID": ptid,
        "image_id": image_id,
        "series_id": series_id,
        "image_description": description,
        "acq_date": acq_date,
        "is_repeat": bool(REPEAT_RE.search(description)),
        "nifti_path": str(path.resolve()),
        "nifti_relpath": rel,
    }


def index_nifti_files(root: Path, globs: Iterable[str] = ("**/*.nii", "**/*.nii.gz")) -> pd.DataFrame:
    """Recursively index all NIfTI files under ``root``.

    Returns an empty DataFrame (with the right columns) when ``root`` doesn't
    exist or holds no NIfTI files, so callers can decide whether that's fatal.
    """
    root = Path(root)
    if not root.exists():
        return pd.DataFrame(columns=INDEX_COLUMNS)
    seen: set[Path] = set()
    rows: list[dict] = []
    for pattern in globs:
        for f in root.glob(pattern):
            if f in seen or not f.is_file():
                continue
            seen.add(f)
            rec = parse_adni_nifti_path(f, root)
            if rec is not None:
                rows.append(rec)
    df = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    if not df.empty:
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    return df


def merge_ida_collection(index: pd.DataFrame, collection_csv: Path | None) -> pd.DataFrame:
    """Optionally attach the IDA collection CSV (``Image Data ID``, ``Visit`` …).

    The collection export identifies images as e.g. ``I45108``. Its
    ``Description`` and ``Acq Date`` fill any gaps left by path parsing.
    """
    if collection_csv is None or not Path(collection_csv).exists() or index.empty:
        return index
    col = pd.read_csv(collection_csv)
    id_col = next((c for c in col.columns if c.strip().lower() in {"image data id", "image_data_id", "image id"}), None)
    if id_col is None:
        return index
    col = col.rename(columns={id_col: "image_data_id"})
    col["image_id"] = pd.to_numeric(col["image_data_id"].astype(str).str.lstrip("Ii"), errors="coerce")
    keep = {"image_id": "image_id"}
    for src, dst in (("Visit", "ida_visit"), ("Description", "ida_description"), ("Acq Date", "ida_acq_date")):
        if src in col.columns:
            keep[src] = dst
    col = col[list(keep)].rename(columns=keep).drop_duplicates("image_id")
    out = index.merge(col, on="image_id", how="left")
    if "ida_description" in out:
        out["image_description"] = out["image_description"].mask(
            out["image_description"].fillna("").eq(""), out["ida_description"])
    if "ida_acq_date" in out:
        out["acq_date"] = out["acq_date"].fillna(pd.to_datetime(out["ida_acq_date"], errors="coerce"))
    return out


def select_baseline_scan(
    index: pd.DataFrame,
    exam_dates: pd.Series,
    include_regex: str,
    exclude_regex: str,
    max_days: int,
    prefer_non_repeat: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose exactly one T1 scan per PTID.

    Ranking, applied after filtering:
        1. description matches ``include_regex`` and not ``exclude_regex``
        2. ``|acq_date - EXAMDATE| <= max_days`` (scans with unknown date kept, ranked last)
        3. non-repeat series first (if ``prefer_non_repeat``)
        4. smallest day gap to the baseline exam
        5. smallest image ID (deterministic tie-break)

    Args:
        index: Output of :func:`index_nifti_files`.
        exam_dates: ``pd.Series`` mapping PTID -> baseline EXAMDATE (datetime).

    Returns:
        ``(selected, rejected)`` — one row per PTID in ``selected``;
        ``rejected`` lists every dropped file with a ``reject_reason``.
    """
    if index.empty:
        return index.copy(), index.assign(reject_reason=pd.Series(dtype=str))

    df = index.copy()
    desc = df["image_description"].fillna("").astype(str)
    df["reject_reason"] = ""
    inc = desc.str.contains(include_regex, case=False, regex=True)
    exc = desc.str.contains(exclude_regex, case=False, regex=True) if exclude_regex else False
    df.loc[~inc, "reject_reason"] = "description not T1 MPRAGE/IR-SPGR"
    df.loc[inc & exc, "reject_reason"] = "description matched exclude pattern"

    df["exam_date"] = df["PTID"].map(exam_dates)
    df["days_from_exam"] = (df["acq_date"] - df["exam_date"]).dt.days
    too_far = df["days_from_exam"].abs() > max_days
    df.loc[(df["reject_reason"] == "") & too_far, "reject_reason"] = f"acquired > {max_days} days from baseline exam"

    cand = df[df["reject_reason"] == ""].copy()
    cand["_abs_days"] = cand["days_from_exam"].abs().fillna(np.inf)
    cand["_repeat_rank"] = cand["is_repeat"].astype(int) if prefer_non_repeat else 0
    cand = cand.sort_values(["PTID", "_repeat_rank", "_abs_days", "image_id"], kind="mergesort")
    selected = cand.drop_duplicates("PTID", keep="first")
    dup = cand.drop(selected.index).assign(reject_reason="lower-ranked duplicate scan for subject")

    rejected = pd.concat([df[df["reject_reason"] != ""], dup], ignore_index=True)
    selected = selected.drop(columns=["_abs_days", "_repeat_rank", "reject_reason"]).reset_index(drop=True)

    assert selected["PTID"].is_unique, "Scan selection produced >1 scan for a subject"
    return selected, rejected.drop(columns=["_abs_days", "_repeat_rank"], errors="ignore")
