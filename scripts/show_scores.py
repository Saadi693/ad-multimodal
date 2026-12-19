"""Print validation and test scores of every run (reads metrics.json files).

  python scripts/show_scores.py results_kaggle
  python scripts/show_scores.py outputs
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
files = sorted(root.rglob("metrics.json"))
if not files:
    raise SystemExit(f"no metrics.json found under {root}")
print("%-36s %7s %7s | %8s %8s %8s %8s" % ("run", "val_acc", "val_F1", "test_acc", "test_F1", "bal_acc", "test_AUC"))
for f in files:
    m = json.load(open(f, encoding="utf-8"))
    v, t = m.get("val", {}), m.get("test", {})
    g = lambda d, k: ("%.3f" % d[k]) if d.get(k) is not None else "-"
    print("%-36s %7s %7s | %8s %8s %8s %8s" % (f.parent.name, g(v, "accuracy"), g(v, "macro_f1"),
          g(t, "accuracy"), g(t, "macro_f1"), g(t, "balanced_accuracy"), g(t, "auc_ovr_macro")))
