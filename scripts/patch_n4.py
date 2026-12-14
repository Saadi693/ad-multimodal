from pathlib import Path
p = Path("scripts/preprocess.py")
s = p.read_text(encoding="utf-8")
if "INSIDE the brain mask" in s:
    print("already patched")
    raise SystemExit(0)
old = '''    t = time.time()
    if pp.get("n4_bias_correction", True):
        img = ants.n4_bias_field_correction(img)
    tm["t_n4"] = time.time() - t
    t = time.time()
    mask = brain_mask(ants, antspynet, img)
    n_native = int(mask.sum())
    brain = img * mask
    tm["t_skullstrip"] = time.time() - t
'''
new = '''    # Skull-strip first, then run N4 INSIDE the brain mask: much faster than N4 on the whole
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
'''
if old not in s:
    print("PATTERN NOT FOUND - send me lines 115-140 of scripts/preprocess.py")
    raise SystemExit(1)
s = s.replace(old, new)
s = s.replace('("t_read", "t_n4", "t_skullstrip", "t_rigid", "t_affine")',
              '("t_read", "t_skullstrip", "t_n4", "t_rigid", "t_affine")')
p.write_text(s, encoding="utf-8")
print("patched OK")
