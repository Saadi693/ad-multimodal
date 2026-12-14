#!/usr/bin/env python
"""Print the versions of every pipeline dependency and flag known incompatibilities.

Run after installing:  python scripts/check_environment.py
Exit code 0 = everything needed for the current machine role is importable.
"""
from __future__ import annotations

import importlib
import platform
import sys

CORE = ["numpy", "scipy", "pandas", "sklearn", "yaml", "nibabel", "torch", "monai", "shap", "matplotlib"]
LOCAL_ONLY = ["ants", "antspynet", "tensorflow", "nilearn"]


def version(mod: str) -> str | None:
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception as e:  # noqa: BLE001 - report any import failure
        return None if isinstance(e, ImportError) else f"ERROR: {e!r}"


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    ok = True
    if sys.version_info < (3, 10):
        print("  !! Python >= 3.10 required (MONAI 1.6)")
        ok = False
    for group, mods in (("core", CORE), ("local preprocessing", LOCAL_ONLY)):
        print(f"\n[{group}]")
        for m in mods:
            v = version(m)
            print(f"  {m:<12} {v or 'MISSING'}")
            if v is None and group == "core":
                ok = False
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"\nCUDA available: {cuda}" + (f" ({torch.cuda.get_device_name(0)})" if cuda else ""))
        tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if tv < (2, 8):
            print("  !! MONAI 1.6 officially supports torch >= 2.8")
    except ImportError:
        pass
    print("\nOK" if ok else "\nMISSING CORE PACKAGES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
