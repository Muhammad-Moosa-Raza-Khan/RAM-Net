"""
RAM-Net - dataset size and split counts for DMID, LUMINA and KAUH-BCMD.
CPU only, no training, about 1 minute. Attach the three Kaggle datasets and run this file in one cell.

For every dataset it prints:
  * what it found (folders, label files) so the labels can be checked,
  * counts per class,
  * (a) the split of the ORIGINAL RAM-Net code: all images pooled, image-level,
        train_test_split(test_size=0.15, stratify=labels, random_state=42)  -> 85% / 15%
  * (b) a patient-level 70/15/15 split (only where patient IDs exist), and how many patients
        the original image-level split puts in both training and validation.
The output is printed and saved as split_counts.md.
"""
import os, re, glob, collections, random
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = "/kaggle/input"
IMG = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dcm")
OUT = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)

def find_root(key):
    best = None
    for dp, dns, _ in os.walk(ROOT):
        if dp[len(ROOT):].count(os.sep) >= 4:
            dns[:] = []; continue
        for d in dns:
            if key in d.lower():
                p = os.path.join(dp, d)
                if best is None or p.count(os.sep) < best.count(os.sep):
                    best = p
    return best

def images_under(p):
    return sorted(os.path.join(dp, f) for dp, _, fns in os.walk(p) for f in fns if f.lower().endswith(IMG))

NAMES = {0: "normal", 1: "benign", 2: "malignant"}
def table(title, y_tr, y_va, y_te=None):
    say(f"\n{title}")
    say("| Split | Images | " + " | ".join(NAMES[c].capitalize() for c in sorted(set(y_tr))) + " |")
    say("|---|---|" + "---|" * len(set(y_tr)))
    for nm, y in [("Training", y_tr), ("Validation", y_va)] + ([("Test", y_te)] if y_te is not None else []):
        c = collections.Counter(y)
        say(f"| {nm} | {len(y)} | " + " | ".join(str(c[k]) for k in sorted(set(y_tr))) + " |")

def original_split(paths, labels, pids=None):
    tr, va, ytr, yva = train_test_split(list(range(len(paths))), labels, test_size=0.15, stratify=labels, random_state=42)
    table("(a) original code: image-level 85/15, stratified, seed 42", ytr, yva)
    if pids is not None:
        p_tr = {pids[i] for i in tr}; p_va = {pids[i] for i in va}
        say(f"    patients: training {len(p_tr)}, validation {len(p_va)}, in BOTH {len(p_tr & p_va)}")

def patient_split(labels, pids):
    labels = np.array(labels); pids = np.array(pids)
    pl = {p: int(np.bincount(labels[pids == p]).argmax()) for p in sorted(set(pids))}
    rng = np.random.default_rng(0); assign = {}
    for c in sorted(set(pl.values())):
        ps = np.array(sorted(p for p, l in pl.items() if l == c)); rng.shuffle(ps)
        n = len(ps); nt = max(1, round(0.15 * n)); nv = max(1, round(0.15 * n))
        for p in ps[:nt]: assign[p] = "te"
        for p in ps[nt:nt + nv]: assign[p] = "va"
        for p in ps[nt + nv:]: assign[p] = "tr"
    y = {s: [int(labels[i]) for i in range(len(labels)) if assign[pids[i]] == s] for s in ("tr", "va", "te")}
    n = {s: len({p for p in assign if assign[p] == s}) for s in ("tr", "va", "te")}
    table(f"(b) patient-level 70/15/15, stratified by patient label, seed 0  "
          f"(patients: {n['tr']} / {n['va']} / {n['te']})", y["tr"], y["va"], y["te"])

# ------------------------------------------------------------------ LUMINA
say("contents of", ROOT, ":", sorted(os.listdir(ROOT)))
r = find_root("lumina")
say("\n## LUMINA:", r)
if r:
    for dp, dns, fns in os.walk(r):
        d = dp[len(r):].count(os.sep)
        if d <= 2:
            say("  " * d + os.path.basename(dp) + "/", f"{len(dns)} folders;", "files:", [f for f in fns][:6])
        if d >= 2:
            dns[:] = []
    base = next((os.path.join(dp, d) for dp, dns, _ in os.walk(r) for d in dns if d.lower() == "lumina"), r)
    say("using:", base, "| class folders:", sorted(os.listdir(base)))
    paths, labels, pids = [], [], []
    for cls in sorted(os.listdir(base)):
        cp = os.path.join(base, cls)
        if not os.path.isdir(cp):
            continue
        c = 1 if "benign" in cls.lower() else 2
        for p in images_under(cp):
            paths.append(p); labels.append(c); pids.append(cls + "/" + os.path.relpath(p, cp).split(os.sep)[0])
    cnt = collections.Counter(labels)
    say(f"images: {len(paths)} (benign {cnt[1]}, malignant {cnt[2]}); patients: {len(set(pids))} "
        f"(benign {len({p for p, l in zip(pids, labels) if l == 1})}, malignant {len({p for p, l in zip(pids, labels) if l == 2})})")
    if len(set(labels)) == 2:
        original_split(paths, labels, pids); patient_split(labels, pids)

# ------------------------------------------------------------------ DMID
r = find_root("dmid")
say("\n## DMID:", r)
if r:
    others = sorted(os.path.join(dp, f) for dp, _, fns in os.walk(r) for f in fns
                    if not f.lower().endswith(IMG) and "reports" not in dp.lower())
    say("non-image files:", others[:10])
    for f in others[:3]:
        try:
            if f.lower().endswith((".xlsx", ".xls")):
                import pandas as pd; say(pd.read_excel(f).head(8).to_string())
            else:
                say(open(f, errors="ignore").read()[:1500])
        except Exception as e:
            say("could not read", f, e)
    reps = sorted(glob.glob(os.path.join(r, "**", "Reports", "*"), recursive=True))
    say(f"reports: {len(reps)}; first names: {[os.path.basename(x) for x in reps[:5]]}")
    if reps:
        say("--- example report ---\n" + open(reps[0], errors="ignore").read()[:1200] + "\n--- end ---")
        lab = {}
        for rp in reps:
            t = open(rp, errors="ignore").read().lower()
            lab[os.path.splitext(os.path.basename(rp))[0].lower()] = 2 if "malignant" in t else (1 if "benign" in t else 0)
        c = collections.Counter(lab.values())
        say(f"labels from report keywords (malignant > benign > normal): normal {c[0]}, benign {c[1]}, malignant {c[2]}  <- please check")
        tif = [p for p in images_under(r) if os.sep + "512" + os.sep in p and "tiff" in p.lower()]
        tif = tif or [p for p in images_under(r) if "tiff" in p.lower()]
        say(f"images in 512/TIFF: {len(tif)}; first names: {[os.path.basename(x) for x in tif[:5]]}")
        paths = [p for p in tif if os.path.splitext(os.path.basename(p))[0].lower() in lab]
        labels = [lab[os.path.splitext(os.path.basename(p))[0].lower()] for p in paths]
        say(f"images matched to a report: {len(paths)}")
        if len(set(labels)) > 1:
            original_split(paths, labels)

# ------------------------------------------------------------------ KAU(H)-BCMD
r = find_root("kau")
say("\n## KAU(H)-BCMD:", r)
if r:
    by = collections.OrderedDict()
    for dp, _, fns in os.walk(r):
        n = sum(f.lower().endswith(IMG) for f in fns)
        if n:
            by[os.path.relpath(dp, r)] = (n, sorted(fns)[:3])
    for k, (n, ex) in by.items():
        say(f"  {k}: {n} images, e.g. {ex}")
    paths, labels, pids = [], [], []
    for k in by:
        m = re.search(r"birads\s*(\d)", k.lower())
        if not m:
            continue
        b = int(m.group(1)); c = 0 if b == 1 else (1 if b in (2, 3) else 2)
        for p in images_under(os.path.join(r, k)):
            paths.append(p); labels.append(c)
            pids.append(re.split(r"[_\-\s]", os.path.basename(p))[0])
    if paths:
        cnt = collections.Counter(labels)
        say(f"mapping used: BI-RADS 1 -> normal, 3 -> benign, 4-5 -> malignant | normal {cnt[0]}, benign {cnt[1]}, "
            f"malignant {cnt[2]} | possible patient IDs from file names: {len(set(pids))}")
        original_split(paths, labels)
        say("\nbinary version: BI-RADS 1 and 3 -> benign, 4 and 5 -> malignant")
        lb = [1 if l < 2 else 2 for l in labels]
        original_split(paths, lb)

txt = "\n".join(OUT)
od = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
open(os.path.join(od, "split_counts.md"), "w").write(txt + "\n")
