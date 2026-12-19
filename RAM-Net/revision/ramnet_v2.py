"""
RAM-Net revision experiments on BUSI with a leakage-free split (Section 5.5 of the paper).

The augmented BUSI copy (BUSI_AUG_DIR) has train/ val/ test/ folders split by SOURCE image: every augmented
version of an image stays in the same folder, and the test folder holds only the 117 original images.
Model selection uses only the validation folder.

Runs (seeds 42, 123, 2024): full RAM-Net; ablations without DCT, MoE, attention, auxiliary head, entropy term,
MixUp/CutMix; same-protocol baselines EfficientNetV2-S, ResNet-50, DenseNet-121; DCT cut-off 0.1 / 0.5 / 1.0.
Analyses: split and duplicate check, complexity (parameters, GMACs, latency, memory), MoE gate and expert
similarity, calibration (ECE, Brier), Grad-CAM localisation against the BUSI lesion masks.
Output: /kaggle/working/ramnet_revision_results.zip (REPORT.md, all_results.csv, figures, per-image predictions).

Usage (Kaggle, GPU T4 x2, Internet on for ImageNet weights):
  Cell 1:  %%writefile ramnet_revision_busi_v2.py   (paste this file)
  Cell 2:  !python ramnet_revision_busi_v2.py
  Set BUSI_AUG_DIR and BUSI_ORIG_DIR (original BUSI, used only for the lesion masks) below.
  The full set of runs needs more than one 12-hour session. To continue, attach the previous notebook's output
  and set PREVIOUS_OUTPUT; finished runs are skipped.
"""


# =============================== USER SETTINGS ===============================
BUSI_AUG_DIR = "/kaggle/input/busi-agg-aug/content/BUSI_AUG_DATASET"
BUSI_ORIG_DIR = "/kaggle/input/datasets/aryashah2k/breast-ultrasound-images-dataset"  # only for GT masks (Grad-CAM)
OUT = "/kaggle/working/ramnet_revision"
PREVIOUS_OUTPUT = ""          # leave empty: the part-1 results are found automatically under /kaggle/input
TIME_LIMIT_HOURS = 11.3       # stop starting new runs after this (Kaggle hard limit is 12 h)
EPOCHS = 30                   # manuscript: up to 40. 30 keeps the whole plan inside one session.
SEEDS = [42, 123, 2024]
# ============================================================================

import os, sys, json, time, math, re, shutil, random, argparse, subprocess, traceback, copy, glob

TEST_MODE = os.environ.get("RAMNET_TEST", "0") == "1"
if TEST_MODE:
    BUSI_AUG_DIR = os.environ["RAMNET_AUG"]; BUSI_ORIG_DIR = os.environ.get("RAMNET_ORIG", "")
    OUT = os.environ["RAMNET_OUT"]; EPOCHS = int(os.environ.get("RAMNET_EPOCHS", "2"))
    TIME_LIMIT_HOURS = 5
    PREVIOUS_OUTPUT = os.environ.get("RAMNET_PREV", "")

import numpy as np
import cv2

HP = dict(
    img=320, num_classes=3, feat_dim=256, num_experts=3, att_heads=4,
    batch=20, accum=4, lr=1e-4, min_lr=1e-7, wd=0.05, T0=10, Tmult=2,
    mixup_alpha=0.4, cutmix_alpha=1.0, p_mixup=0.5, p_cutmix=0.25,
    label_smoothing=0.15, focal_gamma=2.5, lambda_aux=0.3, lambda_div=0.05,
    grad_clip=1.0, swa_start_frac=0.75, swa_lr=1e-7, tta=6,
    dct_cutoff=0.3, dct_beta=0.1, freq_norm="none", att_gamma_init=0.1,
    use_dct=True, use_moe=True, use_att=True, use_mix=True, use_aug=True, baseline=None,
)
if TEST_MODE:
    HP.update(batch=4, accum=2)
CLASS_NAMES = ["Normal", "Benign", "Malignant"]
CLASS_MAP = {"normal": 0, "benign": 1, "mal": 2, "malignant": 2}


def build_runs():
    R = [dict(name=f"full_s{s}", group="main", seed=s) for s in SEEDS]
    for n, o in [("no_dct", dict(use_dct=False)), ("no_moe", dict(use_moe=False)),
                 ("no_attention", dict(use_att=False)), ("no_aux", dict(lambda_aux=0.0)),
                 ("no_entropy", dict(lambda_div=0.0)), ("no_mixup_cutmix", dict(use_mix=False))]:
        for s in SEEDS:
            R.append(dict(name=f"abl_{n}" + ("" if s == SEEDS[0] else f"_s{s}"), group="ablation", seed=s, **o))
    for b in ["tf_efficientnetv2_s", "resnet50", "densenet121"]:
        for s in SEEDS:
            R.append(dict(name=f"base_{b}" + ("" if s == SEEDS[0] else f"_s{s}"), group="baseline", seed=s, baseline=b, use_dct=False))
    for nm, o in [("dct_cutoff_0.1", dict(dct_cutoff=0.1)), ("dct_cutoff_0.5", dict(dct_cutoff=0.5)),
                  ("dct_cutoff_1.0", dict(dct_cutoff=1.0)), ("dct_lognorm", dict(freq_norm="log"))]:
        for s in SEEDS:
            R.append(dict(name=nm + ("" if s == SEEDS[0] else f"_s{s}"), group="dct", seed=s, **o))
    # analysis-only model (used ONLY for MoE / Grad-CAM if the part-1 full_s42 weights are not available)
    R.append(dict(name="analysis_full_s42", group="analysis", seed=SEEDS[0]))
    # priority: ablation + baselines first, then DCT settings, analysis model last
    order = {"main": 0, "ablation": 1, "baseline": 1, "dct": 2, "analysis": 3}
    R.sort(key=lambda r: order[r["group"]])
    only = os.environ.get("RAMNET_RUNS")
    if only:
        R = [r for r in R if r["name"] in only.split(",")]
    return R


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.bool_,)): return bool(o)
        return str(o)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
    os.replace(tmp, path)


# =============================== DATA ===============================
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
AUG_SUFFIX = r"(_(brightness_inc|brightness_dec|flip_lr|flip_ud|rotate_90|rotate_180|rotate_270|noise|gaussian_blur)_\d+)?\.(png|jpg|jpeg)$"


def preprocess(path, size):
    """Manuscript Sec. 5.1 / original code: RGB, resize 320, [0,1], grayscale, CLAHE(2.0, 8x8)."""
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return CLAHE.apply(g)  # uint8; the 3-channel image is this replicated (cv2.COLOR_GRAY2RGB)


def source_id(cls, fn):
    return cls + "/" + re.sub(AUG_SUFFIX, "", fn, flags=re.I)


def prepare_data():
    cache = f"{OUT}/cache/busi_aug_{HP['img']}.npz"
    if os.path.exists(cache):
        return cache
    os.makedirs(f"{OUT}/cache", exist_ok=True)
    arrays = {}
    for split in ["train", "val", "test"]:
        X, y, names, src = [], [], [], []
        for cls in sorted(os.listdir(os.path.join(BUSI_AUG_DIR, split))):
            if cls.lower() not in CLASS_MAP: continue
            d = os.path.join(BUSI_AUG_DIR, split, cls)
            for fn in sorted(os.listdir(d)):
                if not fn.lower().endswith((".png", ".jpg", ".jpeg")): continue
                X.append(preprocess(os.path.join(d, fn), HP["img"])); y.append(CLASS_MAP[cls.lower()])
                names.append(f"{split}/{cls}/{fn}"); src.append(source_id(cls, fn))
        arrays[f"X_{split}"] = np.stack(X); arrays[f"y_{split}"] = np.array(y, np.int64)
        arrays[f"n_{split}"] = np.array(names); arrays[f"s_{split}"] = np.array(src)
        log(f"  {split}: {len(y)} images  class counts {np.bincount(arrays[f'y_{split}'], minlength=3).tolist()}")
    np.savez(cache, **arrays)
    return cache


def phash(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    best = None
    for k in range(4):
        for fl in (False, True):
            v = np.rot90(small, k)
            if fl: v = np.fliplr(v)
            d = cv2.dct(np.ascontiguousarray(v))[:8, :8].flatten()
            val = int(np.packbits((d > np.median(d[1:])).astype(np.uint8)).view(">u8")[0])
            best = val if best is None else min(best, val)
    return best


def split_check(cache):
    """split integrity and duplicate detection."""
    path = f"{OUT}/report/split_check.json"
    if os.path.exists(path) and os.path.exists(f"{OUT}/cache/test_dup_mask.npy"):
        return json.load(open(path))
    D = np.load(cache)
    res = {"counts": {}, "source_images": {}}
    srcs = {}
    for sp in ["train", "val", "test"]:
        res["counts"][sp] = np.bincount(D[f"y_{sp}"], minlength=3).tolist()
        srcs[sp] = set(D[f"s_{sp}"].tolist())
        res["source_images"][sp] = len(srcs[sp])
    res["sources_shared_train_val"] = len(srcs["train"] & srcs["val"])
    res["sources_shared_train_test"] = len(srcs["train"] & srcs["test"])
    res["sources_shared_val_test"] = len(srcs["val"] & srcs["test"])
    res["test_images_are_all_original"] = bool(all(n.lower().endswith(".png") for n in D["n_test"]))
    # perceptual-hash duplicates between ORIGINAL images of different folders (BUSI has known internal duplicates)
    orig = {}
    for sp in ["train", "val", "test"]:
        idx = [i for i, n in enumerate(D[f"n_{sp}"]) if n.lower().endswith(".png")]
        orig[sp] = (idx, np.array([phash(D[f"X_{sp}"][i]) for i in idx], dtype=np.uint64))
    POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)

    def mind(q, r):
        x = np.bitwise_xor(q[:, None], r[None, :])
        return POP[x.view(np.uint8)].reshape(x.shape[0], x.shape[1], 8).sum(-1).min(1)
    ref = np.concatenate([orig["train"][1], orig["val"][1]])
    dt = mind(orig["test"][1], ref)
    res["test_vs_trainval_hamming"] = {"exact(0)": int((dt == 0).sum()), "<=2": int((dt <= 2).sum()),
                                       "<=6": int((dt <= 6).sum()), "n_test": int(len(dt))}
    dup_mask = np.zeros(len(D["y_test"]), bool)
    for j, i in enumerate(orig["test"][0]):
        dup_mask[i] = dt[j] <= 2
    res["test_duplicate_names"] = [str(D["n_test"][i]) for i in np.where(dup_mask)[0]]
    res["clean_test_size"] = int((~dup_mask).sum())
    np.save(f"{OUT}/cache/test_dup_mask.npy", dup_mask)
    os.makedirs(f"{OUT}/report", exist_ok=True)
    jdump(res, path)
    return res


# =============================== MODEL ===============================
import torch
import torch.nn as nn
import torch.nn.functional as F


def dct_matrix(n, device):
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None, :]
    M = torch.cos(math.pi * (2 * i + 1) * k / (2 * n))
    M[0] *= math.sqrt(1.0 / n); M[1:] *= math.sqrt(2.0 / n)
    return M.float().to(device)


class FreqTransform:
    """Eq. 5-7: 2D orthonormal DCT-II of the (augmented) grayscale image, low-pass mask
    u <= floor(c*N), v <= floor(c*M) with Gaussian weighting exp(-beta(u^2+v^2)/(N^2+M^2)).
    Computed on the GPU from the SAME augmented / mixed image that goes to the spatial branch."""

    def __init__(self, n, cutoff, beta, norm, device):
        self.M = dct_matrix(n, device)
        u = torch.arange(n, device=device, dtype=torch.float32)
        U, V = torch.meshgrid(u, u, indexing="ij")
        keep = (U <= math.floor(cutoff * n)) & (V <= math.floor(cutoff * n))
        w = torch.exp(-beta * (U ** 2 + V ** 2) / (2.0 * n ** 2))
        self.W = (keep.float() * w)[None]
        self.norm = norm

    def __call__(self, x01):
        g = 0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]
        Fq = self.M @ g.float() @ self.M.T
        Fq = Fq * self.W
        if self.norm == "log":
            Fq = torch.sign(Fq) * torch.log1p(Fq.abs())
        return Fq[:, None].expand(-1, 3, -1, -1).contiguous()


class EfficientAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads; self.head_dim = dim // num_heads; self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False); self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))


class ExpertBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                                  nn.Conv2d(c, c, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv(x)


class MoE(nn.Module):
    def __init__(self, c, k=3):
        super().__init__()
        self.num_experts = k
        self.experts = nn.ModuleList([ExpertBlock(c) for _ in range(k)])
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, k), nn.Softmax(dim=1))
        self.gate_mode = None      # analysis only: None | "uniform" | ("drop", k) | ("only", k)
        self.capture = None        # analysis only: list to receive expert outputs

    def forward(self, x):
        w = self.gate(x)
        st = torch.stack([e(x) for e in self.experts], 1)  # B,K,C,H,W
        if self.capture is not None:
            self.capture.append(st.detach().float().cpu())
        wu = w
        if self.gate_mode == "uniform":
            wu = torch.full_like(w, 1.0 / self.num_experts)
        elif isinstance(self.gate_mode, tuple):
            m = torch.zeros_like(w)
            if self.gate_mode[0] == "drop":
                m[:] = 1; m[:, self.gate_mode[1]] = 0
            else:
                m[:, self.gate_mode[1]] = 1
            wu = w * m; wu = wu / wu.sum(1, keepdim=True).clamp_min(1e-8)
        out = (st * wu.view(-1, self.num_experts, 1, 1, 1)).sum(1)
        return out, w


class RAMNet(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        import timm
        self.cfg = cfg
        D = cfg["feat_dim"]
        self.backbone = timm.create_model("tf_efficientnetv2_s", pretrained=pretrained, features_only=True)
        ch = self.backbone.feature_info.channels()
        self.proj1 = nn.Sequential(nn.Conv2d(ch[-2], D, 1), nn.BatchNorm2d(D), nn.ReLU(inplace=True))
        self.proj2 = nn.Sequential(nn.Conv2d(ch[-1], D, 1), nn.BatchNorm2d(D), nn.ReLU(inplace=True))
        fdim = 0
        if cfg["use_dct"]:
            self.freq_encoder = nn.Sequential(
                nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1))
            fdim = 64
        if cfg["use_moe"]:
            self.moe = MoE(D, cfg["num_experts"])
        if cfg["use_att"]:
            self.attention = EfficientAttention(D, cfg["att_heads"])
            self.att_gamma = nn.Parameter(torch.tensor(float(cfg["att_gamma_init"])))  # Eq. 22
        self.fusion = nn.Sequential(nn.Linear(D + fdim, 512), nn.LayerNorm(512), nn.ReLU(inplace=True), nn.Dropout(0.4))
        self.classifier = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(inplace=True),
                                        nn.Dropout(0.3), nn.Linear(256, cfg["num_classes"]))
        self.aux_classifier = nn.Linear(D, cfg["num_classes"])

    def forward(self, x, freq=None, return_all=False):
        f = self.backbone(x)
        f1, f2 = self.proj1(f[-2]), self.proj2(f[-1])
        if f1.shape[2:] != f2.shape[2:]:
            f1 = F.adaptive_avg_pool2d(f1, f2.shape[2:])
        feat = f1 + f2
        gates = None
        if self.cfg["use_moe"]:
            feat, gates = self.moe(feat)
        if self.cfg["use_att"]:
            B, C, H, W = feat.shape
            fd = F.adaptive_avg_pool2d(feat, (H // 2, W // 2)).flatten(2).transpose(1, 2)
            fa = self.attention(fd).transpose(1, 2).reshape(B, C, H // 2, W // 2)
            feat = feat + self.att_gamma * F.interpolate(fa, size=(H, W), mode="bilinear", align_corners=False)
        pooled = feat.mean((2, 3))
        parts = [pooled]
        if self.cfg["use_dct"]:
            parts.append(self.freq_encoder(freq).flatten(1))
        logits = self.classifier(self.fusion(torch.cat(parts, 1)))
        aux = self.aux_classifier(pooled)
        return (logits, aux, gates) if return_all else (logits, aux)


class Baseline(nn.Module):
    def __init__(self, name, num_classes, pretrained=True):
        super().__init__()
        import timm
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x, freq=None, return_all=False):
        out = self.net(x)
        return (out, None, None) if return_all else (out, None)


def build_model(cfg, pretrained=True):
    if cfg.get("baseline"):
        return Baseline(cfg["baseline"], cfg["num_classes"], pretrained)
    return RAMNet(cfg, pretrained)


# =============================== LOSS ===============================
class PaperLoss:
    """Eq. 30: focal (gamma=2.5, alpha_c = N / (C * n_c), Eq. 33) + lambda_aux * label-smoothed CE (aux head)
    + lambda_div * L_div, where L_div = -H(w) (per-sample gate entropy; minimising it maximises entropy)."""

    def __init__(self, alpha, cfg):
        self.alpha = alpha; self.cfg = cfg

    def __call__(self, logits, aux, gates, y):
        ce = F.cross_entropy(logits.float(), y, reduction="none")
        pt = torch.exp(-ce)
        loss = (self.alpha[y] * (1 - pt) ** self.cfg["focal_gamma"] * ce).mean()
        if aux is not None and self.cfg["lambda_aux"] > 0:
            loss = loss + self.cfg["lambda_aux"] * F.cross_entropy(aux.float(), y, label_smoothing=self.cfg["label_smoothing"])
        if gates is not None and self.cfg["lambda_div"] > 0:
            g = gates.float()
            H = -(g * torch.log(g + 1e-8)).sum(1).mean()
            loss = loss + self.cfg["lambda_div"] * (-H)
        return loss


# =============================== AUGMENTATION (GPU) ===============================
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to01(Xu8, idx):
    x = Xu8[idx].float().div_(255.0)
    return x[:, None].expand(-1, 3, -1, -1).contiguous()


def gpu_augment(x, gen):
    """Sec. 5.1: H/V flips p=0.5, rotation U(-30,30) deg (bilinear, zero fill),
    colour jitter with p=0.5 (brightness/contrast +-30%; saturation/hue have no effect on a grayscale image)."""
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)
    hf = r(B) < 0.5; x = torch.where(hf[:, None, None, None], x.flip(3), x)
    vf = r(B) < 0.5; x = torch.where(vf[:, None, None, None], x.flip(2), x)
    ang = (r(B) * 60 - 30) * math.pi / 180
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = cos; theta[:, 0, 1] = -sin; theta[:, 1, 0] = sin; theta[:, 1, 1] = cos
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    cj = (r(B) < 0.5)[:, None, None, None]
    b = (0.7 + 0.6 * r(B))[:, None, None, None]
    c = (0.7 + 0.6 * r(B))[:, None, None, None]
    xj = (x * b).clamp(0, 1)
    m = xj.mean((1, 2, 3), keepdim=True)
    xj = ((xj - m) * c + m).clamp(0, 1)
    return torch.where(cj, xj, x)


def mixup(x, y, alpha, rng, gen):
    lam = float(rng.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), generator=gen, device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def cutmix(x, y, alpha, rng, gen):
    lam = float(rng.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), generator=gen, device=x.device)
    H, W = x.shape[2], x.shape[3]
    cr = math.sqrt(1 - lam); cw, ch = int(W * cr), int(H * cr)
    cx, cy = int(rng.integers(W)), int(rng.integers(H))
    x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
    y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
    x = x.clone(); x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return x, y, y[idx], lam


# =============================== EVALUATION ===============================
def tta_views(x01, n, gen):
    """Sec. 4.4: original, H-flip, V-flip, both flips, 2 x scale perturbation s~U(0.95,1.05)."""
    views = [x01, x01.flip(3), x01.flip(2), x01.flip(2).flip(3)]
    H, W = x01.shape[2:]
    for _ in range(n - 4):
        s = 0.95 + 0.1 * float(torch.rand(1, generator=gen))
        v = F.interpolate(x01, size=(int(H * s), int(W * s)), mode="bilinear", align_corners=False)
        views.append(F.interpolate(v, size=(H, W), mode="bilinear", align_corners=False))
    return views[:n]


@torch.no_grad()
def predict(model, X, ft, dev, tta=0, bs=64, seed=0, amp=True):
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mean, std = MEAN.to(dev), STD.to(dev)
    probs, gates = [], []
    for i in range(0, len(X), bs):
        idx = torch.arange(i, min(i + bs, len(X)), device=X.device)
        x01 = to01(X, idx)
        views = tta_views(x01, tta, gen) if tta else [x01]
        p = 0
        for k, v in enumerate(views):
            fq = ft(v) if ft is not None else None
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(amp and dev.type == "cuda")):
                lo, _, g = model((v - mean) / std, fq, return_all=True)
            p = p + F.softmax(lo.float(), 1)
            if k == 0 and g is not None:
                gates.append(g.float().cpu())
        probs.append((p / len(views)).cpu())
    return torch.cat(probs).numpy(), (torch.cat(gates).numpy() if gates else None)


def compute_metrics(y, p, n_boot=0, seed=0):
    from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix, roc_auc_score,
                                 matthews_corrcoef, cohen_kappa_score)
    pred = p.argmax(1); C = p.shape[1]
    pre, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(C)), zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(C)))
    spec = []
    for c in range(C):
        tn = cm.sum() - cm[c].sum() - cm[:, c].sum() + cm[c, c]; fp = cm[:, c].sum() - cm[c, c]
        spec.append(tn / max(tn + fp, 1))
    try:
        auc = roc_auc_score(y, p, multi_class="ovr", average="macro")
        auc_c = [roc_auc_score((y == c).astype(int), p[:, c]) for c in range(C)]
    except Exception:
        auc, auc_c = float("nan"), [float("nan")] * C
    conf = p.max(1); correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, 16); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    onehot = np.eye(C)[y]
    out = dict(acc=100 * correct.mean(), pre=100 * pre.mean(), rec=100 * rec.mean(), f1=100 * f1.mean(),
               spe=100 * np.mean(spec), auc=100 * auc, mcc=matthews_corrcoef(y, pred), kappa=cohen_kappa_score(y, pred),
               ece=100 * ece, brier=float(((p - onehot) ** 2).sum(1).mean()),
               nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
               per_class={CLASS_NAMES[c]: dict(pre=100 * pre[c], rec=100 * rec[c], f1=100 * f1[c], spe=100 * spec[c],
                                               auc=100 * auc_c[c], n=int((y == c).sum())) for c in range(C)},
               cm=cm.tolist(), n=int(len(y)))
    if n_boot:
        rng = np.random.default_rng(seed); A, Fm = [], []
        for _ in range(n_boot):
            ii = rng.integers(0, len(y), len(y))
            A.append(100 * (pred[ii] == y[ii]).mean())
            Fm.append(100 * precision_recall_fscore_support(y[ii], pred[ii], labels=list(range(C)), average="macro", zero_division=0)[2])
        out["acc_ci95"] = [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]
        out["f1_ci95"] = [float(np.percentile(Fm, 2.5)), float(np.percentile(Fm, 97.5))]
    return out


# =============================== ANALYSES ===============================
def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


@torch.no_grad()
def moe_analysis(model, X, y, ft, dev):
    """do the experts behave differently? gate statistics, expert-output similarity, expert removal."""
    moe = model.moe; K = moe.num_experts
    res = {}
    moe.capture = []
    probs, gates = predict(model, X, ft, dev, tta=0, amp=False)
    st = torch.cat(moe.capture)  # N,K,C,H,W
    moe.capture = None
    pooled = st.mean((3, 4)).numpy()  # N,K,C
    flat = st.flatten(2)
    res["gate_mean"] = gates.mean(0).tolist(); res["gate_std"] = gates.std(0).tolist()
    ent = -(gates * np.log(gates + 1e-8)).sum(1)
    res["gate_entropy_mean"] = float(ent.mean()); res["gate_entropy_max_logK"] = float(np.log(K))
    res["gate_entropy_normalised"] = float(ent.mean() / np.log(K))
    res["max_gate_mean"] = float(gates.max(1).mean())
    res["frac_samples_max_gate_gt_0.5"] = float((gates.max(1) > 0.5).mean())
    res["gate_mean_per_class"] = {CLASS_NAMES[c]: gates[y == c].mean(0).tolist() for c in range(3) if (y == c).any()}
    res["argmax_expert_per_class"] = {CLASS_NAMES[c]: np.bincount(gates[y == c].argmax(1), minlength=K).tolist()
                                      for c in range(3) if (y == c).any()}
    from scipy.stats import kruskal
    res["gate_class_dependence_kruskal_p"] = []
    for k in range(K):
        try:
            res["gate_class_dependence_kruskal_p"].append(float(kruskal(*[gates[y == c, k] for c in range(3) if (y == c).sum() > 1]).pvalue))
        except Exception:
            res["gate_class_dependence_kruskal_p"].append(float("nan"))
    res["cka_pooled"] = [[linear_cka(pooled[:, a], pooled[:, b]) for b in range(K)] for a in range(K)]
    res["cosine_spatial"] = [[float(F.cosine_similarity(flat[:, a], flat[:, b], dim=1).mean()) for b in range(K)] for a in range(K)]
    base_acc = 100 * (probs.argmax(1) == y).mean()
    res["acc_normal_gating"] = float(base_acc)
    for mode, label in [("uniform", "uniform_gates")] + [(("drop", k), f"drop_expert_{k+1}") for k in range(K)] + \
                       [(("only", k), f"only_expert_{k+1}") for k in range(K)]:
        moe.gate_mode = mode
        p, _ = predict(model, X, ft, dev, tta=0, amp=False)
        res[f"acc_{label}"] = float(100 * (p.argmax(1) == y).mean())
    moe.gate_mode = None
    return res, gates


def load_masks_for_test(names_test, X_test):
    """Match BUSI_AUG test originals to BUSI (with GT) originals and load lesion masks (union of all masks)."""
    if not BUSI_ORIG_DIR or not os.path.isdir(BUSI_ORIG_DIR):
        return {}
    root = None
    for dp, dns, _ in os.walk(BUSI_ORIG_DIR):
        if {"benign", "malignant"} <= set(dns):
            root = dp; break
    if root is None:
        return {}
    out = {}
    for i, n in enumerate(names_test):
        _, cls, fn = n.split("/")
        c = "malignant" if cls.lower().startswith("mal") else cls.lower()
        if c == "normal":
            continue
        m = re.search(r"\((\d+)\)", fn) or re.match(r"(\d+)\.", fn)
        if not m:
            continue
        num = m.group(1)
        ip = os.path.join(root, c, f"{c} ({num}).png")
        if not os.path.exists(ip):
            continue
        orig = preprocess(ip, HP["img"]).astype(np.float32)
        a = X_test[i].astype(np.float32)
        corr = np.corrcoef(orig.ravel(), a.ravel())[0, 1]
        if corr < 0.85:
            continue
        mk = None
        for mp in glob.glob(os.path.join(root, c, f"{c} ({num})_mask*.png")):
            mm = cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (HP["img"], HP["img"]), interpolation=cv2.INTER_NEAREST) > 127
            mk = mm if mk is None else (mk | mm)
        if mk is not None and mk.any():
            out[i] = mk
    return out


def gradcam_analysis(model, X, y, names, ft, dev, outdir):
    """Grad-CAM on proj2 (Sec. 5.5), background mask tau_bg=0.05, overlay tau=0.2, alpha=0.5.
    Quantitative localisation vs BUSI ground-truth lesion masks + threshold sweep."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    model.eval(); model.float()
    acts, grads = {}, {}
    h1 = model.proj2.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = model.proj2.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    mean, std = MEAN.to(dev), STD.to(dev)
    cams, cams_raw, preds, confs = [], [], [], []
    for i in range(len(X)):
        x01 = to01(X, torch.tensor([i], device=X.device))
        fq = ft(x01) if ft is not None else None
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            lo, _ = model((x01 - mean) / std, fq)
            pc = int(lo.argmax(1)); lo[0, pc].backward()
        a, g = acts["a"][0], grads["g"][0]
        cam = F.relu((g.mean((1, 2))[:, None, None] * a).sum(0))
        cam = F.interpolate(cam[None, None], size=x01.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        bg = (x01[0, 0].cpu().numpy() > 0.05)
        cams_raw.append(cam.astype(np.float32))
        cam = cam * bg; cam = cam / (cam.max() + 1e-8)
        cams.append(cam.astype(np.float32)); preds.append(pc); confs.append(float(F.softmax(lo, 1)[0, pc]))
    h1.remove(); h2.remove()
    cams = np.stack(cams); cams_raw = np.stack(cams_raw); preds = np.array(preds)
    np.save(os.path.join(outdir, "cams.npy"), cams.astype(np.float16))

    def overlay(img, cam, tau=0.2, alpha=0.5):
        rgb = np.repeat(img[..., None], 3, 2) / 255.0
        col = plt.cm.jet(cam)[..., :3]
        m = (cam > tau)[..., None] * alpha
        return rgb * (1 - m) + col * m
    rng = np.random.default_rng(0)
    pick = [i for c in range(3) for i in rng.permutation(np.where(y == c)[0])[:4]]
    fig, ax = plt.subplots(len(pick), 3, figsize=(9, 3 * len(pick)))
    for r, i in enumerate(pick):
        ax[r, 0].imshow(X[i].cpu().numpy(), cmap="gray"); ax[r, 0].set_title(f"GT: {CLASS_NAMES[y[i]]}", fontsize=9)
        ax[r, 1].imshow(cams[i], cmap="jet", vmin=0, vmax=1); ax[r, 1].set_title("Grad-CAM", fontsize=9)
        ax[r, 2].imshow(overlay(X[i].cpu().numpy(), cams[i]))
        ok = preds[i] == y[i]
        ax[r, 2].set_title(f"Pred: {CLASS_NAMES[preds[i]]} ({100*confs[i]:.1f}%)", fontsize=9, color="green" if ok else "red")
        for a_ in ax[r]: a_.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "gradcam_examples.png"), dpi=150); plt.close()
    # threshold visual
    taus = [0.1, 0.2, 0.3, 0.5]
    sel = pick[4:7] if len(pick) >= 7 else pick[:3]
    fig, ax = plt.subplots(len(sel), len(taus), figsize=(3 * len(taus), 3 * len(sel)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(sel):
        for cI, t in enumerate(taus):
            ax[r, cI].imshow(overlay(X[i].cpu().numpy(), cams[i], tau=t)); ax[r, cI].set_title(f"tau={t}", fontsize=9); ax[r, cI].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "gradcam_threshold_sweep.png"), dpi=150); plt.close()
    # quantitative localisation
    masks = load_masks_for_test(list(names), X.cpu().numpy())
    res = {"n_with_mask": len(masks)}
    if masks:
        tau_grid = [round(t, 1) for t in np.arange(0.1, 1.0, 0.1)]
        curves = {}
        for tag, C in [("with_bg_mask", cams), ("without_bg_mask", cams_raw)]:
            idxs = sorted(masks)
            energy, hit = [], []
            iou = {t: [] for t in tau_grid}; dice = {t: [] for t in tau_grid}
            for i in idxs:
                cm_, mk = C[i], masks[i]
                energy.append(float((cm_ * mk).sum() / (cm_.sum() + 1e-8)))
                hit.append(bool(mk.flat[cm_.argmax()]))
                for t in tau_grid:
                    b = cm_ > t; inter = (b & mk).sum(); uni = (b | mk).sum()
                    iou[t].append(inter / max(uni, 1)); dice[t].append(2 * inter / max(b.sum() + mk.sum(), 1))
            corr = np.array([preds[i] == y[i] for i in idxs]); hit = np.array(hit)
            r = dict(energy_inside_mask_mean=float(np.mean(energy)), pointing_game_acc=float(hit.mean()),
                     pointing_game_correct_preds=float(hit[corr].mean()) if corr.any() else None,
                     pointing_game_wrong_preds=float(hit[~corr].mean()) if (~corr).any() else None,
                     iou_by_tau={str(t): float(np.mean(v)) for t, v in iou.items()},
                     dice_by_tau={str(t): float(np.mean(v)) for t, v in dice.items()},
                     best_tau_by_iou=float(max(iou, key=lambda t: np.mean(iou[t]))),
                     pointing_game_by_class={CLASS_NAMES[c]: float(hit[np.array([y[i] == c for i in idxs])].mean())
                                             for c in (1, 2) if any(y[i] == c for i in idxs)})
            # fraction of lesion pixels removed by the background mask
            if tag == "with_bg_mask":
                r["lesion_pixels_removed_by_bg_mask"] = float(np.mean([((X[i].cpu().numpy() / 255.0 <= 0.05) & masks[i]).sum() / masks[i].sum() for i in idxs]))
            res[tag] = r; curves[tag] = iou
        res["mask_area_fraction_mean"] = float(np.mean([masks[i].mean() for i in sorted(masks)]))
        fig = plt.figure(figsize=(5, 3.5))
        for tag, iou in curves.items():
            plt.plot(tau_grid, [np.mean(iou[t]) for t in tau_grid], "o-", label=f"IoU {tag.replace('_', ' ')}")
        plt.axhline(res["mask_area_fraction_mean"], ls=":", c="k", lw=1, label="lesion area fraction")
        plt.axvline(0.2, ls="--", c="gray", lw=1); plt.xlabel("Grad-CAM threshold tau"); plt.ylabel("IoU with GT lesion")
        plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(outdir, "gradcam_iou_vs_tau.png"), dpi=150); plt.close()
        # examples without background mask
        fig, ax = plt.subplots(4, 3, figsize=(9, 12))
        sel = [i for i in sorted(masks)][:4]
        for r_, i in enumerate(sel):
            ax[r_, 0].imshow(X[i].cpu().numpy(), cmap="gray"); ax[r_, 0].contour(masks[i], [0.5], colors="lime", linewidths=1)
            ax[r_, 0].set_title(f"GT lesion ({CLASS_NAMES[y[i]]})", fontsize=9)
            ax[r_, 1].imshow(overlay(X[i].cpu().numpy(), cams[i])); ax[r_, 1].contour(masks[i], [0.5], colors="lime", linewidths=1)
            ax[r_, 1].set_title("with bg mask (paper)", fontsize=9)
            ax[r_, 2].imshow(overlay(X[i].cpu().numpy(), cams_raw[i])); ax[r_, 2].contour(masks[i], [0.5], colors="lime", linewidths=1)
            ax[r_, 2].set_title("without bg mask", fontsize=9)
            for a_ in ax[r_]: a_.axis("off")
        plt.tight_layout(); plt.savefig(os.path.join(outdir, "gradcam_vs_gt_mask.png"), dpi=150); plt.close()
    return res


# =============================== TRAINING ===============================
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def bn_update(model, X, ft, dev, bs=32):
    """Eq. 60-61: re-estimate BN statistics of the SWA weights with a pass over the training set."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns: return
    mom = {m: m.momentum for m in bns}
    for m in bns: m.reset_running_stats(); m.momentum = None
    model.train(); mean, std = MEAN.to(dev), STD.to(dev)
    for i in range(0, len(X), bs):
        x01 = to01(X, torch.arange(i, min(i + bs, len(X)), device=X.device))
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            model((x01 - mean) / std, ft(x01) if ft is not None else None)
    for m in bns: m.momentum = mom[m]
    model.eval()


def run_experiment(run, data, dev, pretrained=True):
    cfg = {**HP, **run}
    name = run["name"]; rdir = f"{OUT}/runs/{name}"; os.makedirs(rdir, exist_ok=True)
    set_seed(cfg["seed"]); t_start = time.time()
    Xtr, ytr, Xva, yva, Xte, yte = data["Xtr"], data["ytr"], data["Xva"], data["yva"], data["Xte"], data["yte"]
    ytr_np, yva_np, yte_np = data["ytr_np"], data["yva_np"], data["yte_np"]
    model = build_model(cfg, pretrained).to(dev)
    ft = FreqTransform(cfg["img"], cfg["dct_cutoff"], cfg["dct_beta"], cfg["freq_norm"], dev) if cfg["use_dct"] and not cfg.get("baseline") else None
    counts = np.bincount(ytr_np, minlength=3)
    alpha = torch.tensor(len(ytr_np) / (3 * counts), dtype=torch.float32, device=dev)  # Eq. 33
    crit = PaperLoss(alpha, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=cfg["T0"], T_mult=cfg["Tmult"], eta_min=cfg["min_lr"])
    swa_start = int(cfg["swa_start_frac"] * EPOCHS)
    swa_sched = torch.optim.swa_utils.SWALR(opt, swa_lr=cfg["swa_lr"], anneal_epochs=max(1, EPOCHS - swa_start))
    swa_model = None
    amp = dev.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    mean, std = MEAN.to(dev), STD.to(dev)
    BS, ACC = cfg["batch"], cfg["accum"]
    nb = len(ytr_np) // BS
    hist, best_acc, best_state, best_ep = [], -1, None, 0
    log(f"[{name}] start | cfg overrides: { {k: v for k, v in run.items() if k not in ('name', 'group')} } | "
        f"params {sum(p.numel() for p in model.parameters())/1e6:.2f}M | class weights {alpha.tolist()}")
    for ep in range(1, EPOCHS + 1):
        t0 = time.time(); model.train(); opt.zero_grad(set_to_none=True)
        perm = torch.randperm(len(ytr_np), generator=gen, device=dev)
        tl, tc, tn = 0.0, 0.0, 0
        for b in range(nb):
            idx = perm[b * BS:(b + 1) * BS]
            x01 = to01(Xtr, idx); yb = ytr[idx]
            if cfg["use_aug"]:
                x01 = gpu_augment(x01, gen)
            mixed = False
            if cfg["use_mix"]:
                r = rng.random()
                if r < cfg["p_mixup"]:
                    x01, ya, yb2, lam = mixup(x01, yb, cfg["mixup_alpha"], rng, gen); mixed = True
                elif r < cfg["p_mixup"] + cfg["p_cutmix"]:
                    x01, ya, yb2, lam = cutmix(x01, yb, cfg["cutmix_alpha"], rng, gen); mixed = True
            fq = ft(x01) if ft is not None else None
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                lo, aux, g = model((x01 - mean) / std, fq, return_all=True)
                loss = lam * crit(lo, aux, g, ya) + (1 - lam) * crit(lo, aux, g, yb2) if mixed else crit(lo, aux, g, yb)
            scaler.scale(loss / ACC).backward()
            if (b + 1) % ACC == 0 or b + 1 == nb:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                pr = lo.argmax(1)
                tc += (lam * (pr == ya).sum().item() + (1 - lam) * (pr == yb2).sum().item()) if mixed else (pr == yb).sum().item()
                tl += loss.item() * len(idx); tn += len(idx)
        # validation (val folder only)
        pv, _ = predict(model, Xva, ft, dev, tta=0)
        val_acc = 100 * (pv.argmax(1) == yva_np).mean()
        val_loss = float(-np.log(np.clip(pv[np.arange(len(yva_np)), yva_np], 1e-12, 1)).mean())
        lr_now = opt.param_groups[0]["lr"]
        if ep > swa_start:
            if swa_model is None:
                swa_model = torch.optim.swa_utils.AveragedModel(model)
            swa_model.update_parameters(model); swa_sched.step()
        else:
            sched.step()
        if val_acc > best_acc:
            best_acc, best_ep = val_acc, ep
            best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=val_loss, val_acc=val_acc,
                         lr=lr_now, sec=time.time() - t0, gamma_att=float(model.att_gamma.detach()) if hasattr(model, "att_gamma") else None))
        log(f"[{name}] ep {ep:02d}/{EPOCHS} train_loss {tl/tn:.4f} train_acc {100*tc/tn:.2f} | val_acc {val_acc:.2f} "
            f"val_nll {val_loss:.4f} | lr {lr_now:.2e} | {time.time()-t0:.0f}s")
    train_time = time.time() - t_start
    # ---- models: best checkpoint (val) and SWA ----
    best_model = build_model(cfg, pretrained=False).to(dev); best_model.load_state_dict(best_state); best_model.eval()
    cands = {"best": best_model}
    if swa_model is not None:
        bn_update(swa_model.module, Xtr, ft, dev); cands["swa"] = swa_model.module
    # choose final model on the VAL folder (with TTA, as at test time)
    val_sel = {}
    for k, m in cands.items():
        p, _ = predict(m, Xva, ft, dev, tta=cfg["tta"], seed=1)
        val_sel[k] = 100 * (p.argmax(1) == yva_np).mean()
    chosen = max(val_sel, key=lambda k: (val_sel[k], k == "best"))
    # ---- test evaluation ----
    res = dict(name=name, group=run["group"], run=run, epochs=EPOCHS, best_epoch=best_ep, best_val_acc=best_acc,
               val_acc_tta=val_sel, chosen=chosen, train_minutes=train_time / 60)
    dupm = data["test_dup_mask"]
    store = {}
    for k, m in cands.items():
        for tta in (0, cfg["tta"]):
            p, _ = predict(m, Xte, ft, dev, tta=tta, seed=2)
            key = f"{k}_{'tta' if tta else 'notta'}"
            res[key] = compute_metrics(yte_np, p, n_boot=1000 if key == f"{chosen}_tta" else 0, seed=cfg["seed"])
            if dupm.any() and (~dupm).sum() > 10:
                res[key]["clean_subset"] = compute_metrics(yte_np[~dupm], p[~dupm])
            store[key] = p
    res["final"] = res[f"{chosen}_tta"]
    np.savez(f"{rdir}/test_probs.npz", y=yte_np, **store)
    final_model = cands[chosen]
    if run["group"] in ("main", "ablation", "dct", "analysis"):
        if cfg["use_moe"] and not cfg.get("baseline"):
            try:
                res["moe"], gates = moe_analysis(final_model, Xte, yte_np, ft, dev)
                np.save(f"{rdir}/test_gates.npy", gates)
            except Exception:
                traceback.print_exc()
    if name == f"full_s{SEEDS[0]}" or run["group"] == "analysis":
        try:
            res["gradcam"] = gradcam_analysis(final_model, Xte, yte_np, data["names_test"], ft, dev, f"{rdir}/gradcam")
        except Exception:
            traceback.print_exc()
        torch.save(final_model.state_dict(), f"{rdir}/final_model.pth")
    import pandas as pd
    pd.DataFrame(hist).to_csv(f"{rdir}/history.csv", index=False)
    res["total_minutes"] = (time.time() - t_start) / 60
    jdump(res, f"{rdir}/result.json")
    f = res["final"]
    log(f"[{name}] DONE in {res['total_minutes']:.1f} min | chosen={chosen} | TEST acc {f['acc']:.2f} f1 {f['f1']:.2f} auc {f['auc']:.2f}")
    del model, best_model, swa_model, cands
    if dev.type == "cuda": torch.cuda.empty_cache()
    return res


# =============================== COMPLEXITY ===============================
def complexity(dev):
    path = f"{OUT}/report/complexity.json"
    if os.path.exists(path):
        return
    res = {}
    cfg = dict(HP)
    m = RAMNet(cfg, pretrained=False).to(dev).eval()
    res["params_total_M"] = sum(p.numel() for p in m.parameters()) / 1e6
    res["params_by_module_M"] = {n: sum(p.numel() for p in c.parameters()) / 1e6 for n, c in m.named_children()}
    res["params_by_module_M"]["att_gamma"] = 1e-6
    x = torch.randn(1, 3, HP["img"], HP["img"], device=dev); ft = FreqTransform(HP["img"], 0.3, 0.1, "none", dev)
    fq = ft(torch.rand(1, 3, HP["img"], HP["img"], device=dev))
    with torch.no_grad():
        fs = m.backbone(x)
    Hp, Wp = fs[-1].shape[2:]; N = (Hp // 2) * (Wp // 2); D = HP["feat_dim"]
    res["feature_maps"] = {"F1": list(fs[-2].shape[1:]), "F2": list(fs[-1].shape[1:])}
    res["attention"] = dict(tokens=int(N), token_grid=[int(Hp // 2), int(Wp // 2)], dim=D, heads=HP["att_heads"],
                            params=sum(p.numel() for p in m.attention.parameters()) + 1,
                            MACs_qkv=3 * N * D * D, MACs_scores=N * N * D, MACs_weighted_sum=N * N * D, MACs_out_proj=N * D * D,
                            MACs_total=4 * N * D * D + 2 * N * N * D,
                            MACs_if_no_downsampling=4 * (Hp * Wp) * D * D + 2 * (Hp * Wp) ** 2 * D,
                            attention_matrix_entries=int(HP["att_heads"] * N * N))
    try:
        try:
            from fvcore.nn import FlopCountAnalysis
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fvcore"], check=False, capture_output=True)
            from fvcore.nn import FlopCountAnalysis
        fl = FlopCountAnalysis(m, (x, fq)); fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False)
        bm = fl.by_module()
        res["GMACs_total"] = fl.total() / 1e9; res["GFLOPs_total_(2xMACs)"] = 2 * fl.total() / 1e9
        res["MMACs_by_module"] = {n: bm.get(n, 0) / 1e6 for n, _ in m.named_children()}
        res["baselines"] = {}
        for b in ["tf_efficientnetv2_s", "resnet50", "densenet121"]:
            bmod = Baseline(b, 3, pretrained=False).to(dev).eval()
            fb = FlopCountAnalysis(bmod, (x,)); fb.unsupported_ops_warnings(False); fb.uncalled_modules_warnings(False)
            res["baselines"][b] = dict(params_M=sum(p.numel() for p in bmod.parameters()) / 1e6, GMACs=fb.total() / 1e9)
            del bmod
    except Exception as e:
        res["flops_error"] = str(e)
    if dev.type == "cuda":
        mean, std = MEAN.to(dev), STD.to(dev)

        def bench(bs, amp, iters=50, with_dct=True):
            xb = torch.rand(bs, 3, HP["img"], HP["img"], device=dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                for _ in range(10): m((xb - mean) / std, ft(xb))
                torch.cuda.synchronize(); t = time.time()
                for _ in range(iters):
                    m((xb - mean) / std, ft(xb))
                torch.cuda.synchronize()
            return (time.time() - t) / iters
        lat = {}
        for bs, amp in [(1, False), (1, True), (32, False), (32, True)]:
            dt = bench(bs, amp)
            lat[f"bs{bs}_{'fp16amp' if amp else 'fp32'}"] = dict(ms_per_batch=1000 * dt, images_per_s=bs / dt, ms_per_image=1000 * dt / bs)
        res["latency_T4_incl_dct"] = lat
        tok = torch.randn(1, N, D, device=dev)
        with torch.no_grad():
            for _ in range(20): m.attention(tok)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(200): m.attention(tok)
            torch.cuda.synchronize()
        res["attention_module_ms_bs1"] = 1000 * (time.time() - t) / 200
        xb = torch.rand(1, 3, HP["img"], HP["img"], device=dev)
        with torch.no_grad():
            for _ in range(10): ft(xb)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(200): ft(xb)
            torch.cuda.synchronize()
        res["dct_branch_input_ms_bs1"] = 1000 * (time.time() - t) / 200
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        with torch.no_grad(): m((x - mean) / std, fq)
        res["peak_mem_inference_bs1_MB"] = torch.cuda.max_memory_allocated(dev) / 1024 ** 2
        mt = RAMNet(cfg, pretrained=False).to(dev).train(); opt = torch.optim.AdamW(mt.parameters(), 1e-4)
        try:
            sc = torch.amp.GradScaler("cuda")
        except Exception:
            sc = torch.cuda.amp.GradScaler()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        xb = torch.rand(HP["batch"], 3, HP["img"], HP["img"], device=dev); yb = torch.randint(0, 3, (HP["batch"],), device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lo, au, g = mt((xb - mean) / std, ft(xb), return_all=True)
            loss = F.cross_entropy(lo.float(), yb) + F.cross_entropy(au.float(), yb)
        sc.scale(loss).backward(); sc.step(opt); sc.update()
        res["peak_mem_training_bs20_amp_GB"] = torch.cuda.max_memory_allocated(dev) / 1024 ** 3
        res["gpu"] = torch.cuda.get_device_name(0)
        del mt, opt
    del m
    if dev.type == "cuda": torch.cuda.empty_cache()
    jdump(res, path)


# =============================== WORKER / MAIN ===============================
def load_data_to(dev, cache):
    D = np.load(cache)
    t = lambda a: torch.from_numpy(a).to(dev)
    dup = np.load(f"{OUT}/cache/test_dup_mask.npy") if os.path.exists(f"{OUT}/cache/test_dup_mask.npy") else np.zeros(len(D["y_test"]), bool)
    return dict(Xtr=t(D["X_train"]), ytr=t(D["y_train"]), Xva=t(D["X_val"]), yva=t(D["y_val"]), Xte=t(D["X_test"]),
                yte=t(D["y_test"]), ytr_np=D["y_train"], yva_np=D["y_val"], yte_np=D["y_test"],
                names_test=D["n_test"], test_dup_mask=dup)


def analyze_saved_full(data, dev):
    """MoE + Grad-CAM on the part-1 full_s42 model, if its weights are available."""
    rdir = f"{OUT}/runs/analysis_full_s42"
    if os.path.exists(f"{rdir}/result.json"):
        return
    cands = glob.glob("/kaggle/input/**/full_s42/final_model.pth", recursive=True) + glob.glob(f"{OUT}/runs/full_s42/final_model.pth")
    if not cands:
        log("part-1 full_s42 weights not found -> an analysis-only full model (seed 42) will be trained at the end")
        return
    os.makedirs(rdir, exist_ok=True)
    cfg = {**HP, "seed": SEEDS[0]}
    m = RAMNet(cfg, pretrained=False).to(dev)
    m.load_state_dict(torch.load(cands[0], map_location=dev)); m.eval()
    ft = FreqTransform(cfg["img"], cfg["dct_cutoff"], cfg["dct_beta"], cfg["freq_norm"], dev)
    res = dict(name="analysis_full_s42", group="analysis", run=dict(name="analysis_full_s42", group="analysis", seed=SEEDS[0]),
               source=f"part-1 weights {cands[0]}", total_minutes=0)
    p, _ = predict(m, data["Xte"], ft, dev, tta=cfg["tta"], seed=2)
    res["final"] = compute_metrics(data["yte_np"], p)
    res["moe"], gates = moe_analysis(m, data["Xte"], data["yte_np"], ft, dev); np.save(f"{rdir}/test_gates.npy", gates)
    res["gradcam"] = gradcam_analysis(m, data["Xte"], data["yte_np"], data["names_test"], ft, dev, f"{rdir}/gradcam")
    jdump(res, f"{rdir}/result.json")
    log(f"analysis on part-1 full_s42 weights done (test acc check {res['final']['acc']:.2f})")


def worker(wid):
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    session_start = float(os.environ.get("RAMNET_SESSION_START", time.time()))
    cache = f"{OUT}/cache/busi_aug_{HP['img']}.npz"
    data = load_data_to(dev, cache)
    log(f"worker {wid} on {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})")
    if wid == 0:
        try:
            analyze_saved_full(data, dev)
        except Exception:
            traceback.print_exc()
    for run in build_runs():
        rdir = f"{OUT}/runs/{run['name']}"
        if os.path.exists(f"{rdir}/result.json"):
            continue
        os.makedirs(rdir, exist_ok=True)
        try:
            fd = os.open(f"{rdir}/CLAIMED", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        done = [json.load(open(p)) for p in glob.glob(f"{OUT}/runs/*/result.json")]
        est = np.median([d["total_minutes"] for d in done]) if done else 35.0
        elapsed_h = (time.time() - session_start) / 3600
        if elapsed_h + 1.15 * est / 60 > TIME_LIMIT_HOURS:
            log(f"worker {wid}: not enough time left for {run['name']} (elapsed {elapsed_h:.2f} h, est {est:.0f} min) -> stopping")
            os.remove(f"{rdir}/CLAIMED"); break
        try:
            run_experiment(run, data, dev, pretrained=not TEST_MODE)
        except Exception:
            log(f"[{run['name']}] FAILED"); traceback.print_exc(); sys.stdout.flush()
            with open(f"{rdir}/FAILED.txt", "w") as f: f.write(traceback.format_exc())
        finally:
            if os.path.exists(f"{rdir}/CLAIMED"): os.remove(f"{rdir}/CLAIMED")


def main():
    session_start = time.time()
    os.makedirs(f"{OUT}/runs", exist_ok=True); os.makedirs(f"{OUT}/report", exist_ok=True); os.makedirs(f"{OUT}/logs", exist_ok=True)
    log("=" * 80); log("RAM-Net BUSI revision experiments"); log("=" * 80)
    prev = PREVIOUS_OUTPUT
    if not prev:
        hits = glob.glob("/kaggle/input/**/runs/full_s42/result.json", recursive=True)
        if hits:
            prev = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    if not prev and not TEST_MODE:
        log("WARNING: part-1 results (ramnet_revision_results.zip) not found under /kaggle/input -> the 3 full runs will be re-trained")
    PREV = prev
    if PREV and os.path.isdir(PREV):
        log(f"part-1 results found: {PREV}")
        for rd in glob.glob(f"{PREV}/runs/*"):
            if os.path.exists(f"{rd}/result.json") and not os.path.exists(f"{OUT}/runs/{os.path.basename(rd)}/result.json"):
                shutil.copytree(rd, f"{OUT}/runs/{os.path.basename(rd)}", dirs_exist_ok=True)
        for fn in ["split_check.json", "complexity.json"]:
            if os.path.exists(f"{PREV}/report/{fn}"): shutil.copy(f"{PREV}/report/{fn}", f"{OUT}/report/{fn}")
        log(f"resumed: {len(glob.glob(f'{OUT}/runs/*/result.json'))} finished runs copied from previous session")
    for c in glob.glob(f"{OUT}/runs/*/CLAIMED"): os.remove(c)
    if not os.path.isdir(BUSI_AUG_DIR):
        found = [dp for dp, dn, _ in os.walk("/kaggle/input") if os.path.basename(dp) == "BUSI_AUG_DATASET"]
        if not found:
            log("ERROR: BUSI_AUG_DATASET not found. Attach the busi-agg-aug dataset."); return
        globals()["BUSI_AUG_DIR"] = found[0]
    log(f"BUSI_AUG: {BUSI_AUG_DIR} | BUSI masks: {BUSI_ORIG_DIR if os.path.isdir(BUSI_ORIG_DIR) else 'NOT FOUND (Grad-CAM localisation will be skipped)'}")
    log("1/4 preparing data cache (CLAHE, 320x320) ...")
    cache = prepare_data()
    log("2/4 split / duplicate check ...")
    sc = split_check(cache)
    log(f"   source images train/val/test: {sc['source_images']} | shared train-val {sc['sources_shared_train_val']} "
        f"train-test {sc['sources_shared_train_test']} | test near-duplicates (<=2 bits) of train/val originals: {sc['test_vs_trainval_hamming']['<=2']}")
    log("3/4 complexity measurement ...")
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    try:
        complexity(dev)
    except Exception:
        traceback.print_exc()
    if dev.type == "cuda": torch.cuda.empty_cache()
    log("4/4 training runs:", [r["name"] for r in build_runs()])
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 1
    nworkers = max(1, min(2, ngpu))
    procs = []
    for w in range(nworkers):
        env = dict(os.environ, RAMNET_SESSION_START=str(session_start), PYTHONUNBUFFERED="1")
        if torch.cuda.is_available(): env["CUDA_VISIBLE_DEVICES"] = str(w)
        lf = open(f"{OUT}/logs/worker{w}.log", "a")
        procs.append((subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", str(w)], env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
        time.sleep(20)
    last = {}
    while any(p.poll() is None for p, _ in procs):
        time.sleep(60)
        for w in range(nworkers):
            try:
                lines = open(f"{OUT}/logs/worker{w}.log").read().strip().splitlines()
                if lines and lines[-1] != last.get(w):
                    print(f"  [gpu{w}] {lines[-1]}", flush=True); last[w] = lines[-1]
            except Exception:
                pass
    for _, lf in procs: lf.close()
    log("training finished; building report ...")
    make_report()


# =============================== REPORT ===============================
def make_report():
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy import stats
    rep = f"{OUT}/report"; os.makedirs(rep, exist_ok=True)
    R = {os.path.basename(os.path.dirname(p)): json.load(open(p)) for p in glob.glob(f"{OUT}/runs/*/result.json")}
    L = ["# RAM-Net — BUSI revision results\n", f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Epochs per run: {EPOCHS}. "
         "All numbers are on the BUSI_AUG **test folder (original, non-augmented images)**; model selection used only the val folder.\n"]
    M = ["acc", "pre", "rec", "f1", "spe", "auc"]

    def row(f):
        return " | ".join(f"{f[m]:.2f}" for m in M)
    hdr = "| " + " | ".join(["Acc", "Pre", "Re", "F1", "Spe", "AUC"]) + " |"
    sc = json.load(open(f"{rep}/split_check.json")) if os.path.exists(f"{rep}/split_check.json") else None
    if sc:
        L.append("## 1. Split and duplicate check\n")
        L.append(f"- Images per folder [Normal, Benign, Malignant]: train {sc['counts']['train']}, val {sc['counts']['val']}, test {sc['counts']['test']}")
        L.append(f"- Distinct source (original) images: {sc['source_images']}")
        L.append(f"- Source images shared train–val: {sc['sources_shared_train_val']}, train–test: {sc['sources_shared_train_test']}, val–test: {sc['sources_shared_val_test']}")
        L.append(f"- Test folder contains only non-augmented originals: {sc['test_images_are_all_original']}")
        L.append(f"- Perceptual-hash near-duplicates of test images among train/val originals (BUSI's own duplicate scans): {sc['test_vs_trainval_hamming']}")
        L.append(f"- Metrics are also reported on the de-duplicated test subset (n={sc['clean_test_size']}).\n")
    main = [R[k] for k in sorted(R) if R[k]["group"] == "main"]
    if main:
        L.append("## 2. Full RAM-Net, repeated seeds\n")
        L.append("| Run | chosen | " + hdr[2:]); L.append("|---|---|" + "---|" * 6)
        for r in main: L.append(f"| {r['name']} | {r['chosen']} | {row(r['final'])} |")
        arr = {m: np.array([r["final"][m] for r in main]) for m in M + ["mcc", "ece", "brier"]}
        if len(main) > 1:
            tcrit = stats.t.ppf(0.975, len(main) - 1)
            L.append("| **mean ± SD** | | " + " | ".join(f"**{arr[m].mean():.2f} ± {arr[m].std(ddof=1):.2f}**" for m in M) + " |")
            L.append("| 95% CI (t) | | " + " | ".join(f"[{arr[m].mean()-tcrit*arr[m].std(ddof=1)/np.sqrt(len(main)):.2f}, {arr[m].mean()+tcrit*arr[m].std(ddof=1)/np.sqrt(len(main)):.2f}]" for m in M) + " |")
        r0 = main[0]
        if "acc_ci95" in r0["final"]:
            L.append(f"\nBootstrap 95% CI ({r0['name']}): accuracy {r0['final']['acc_ci95']}, macro-F1 {r0['final']['f1_ci95']}")
        if "clean_subset" in r0["final"]:
            cs = [r["final"]["clean_subset"]["acc"] for r in main if "clean_subset" in r["final"]]
            L.append(f"\nDe-duplicated test subset accuracy: {np.mean(cs):.2f} ± {np.std(cs, ddof=1) if len(cs) > 1 else 0:.2f}")
        L.append("\nPer-class (mean over seeds):\n\n| Class | Pre | Re | F1 | Spe | AUC |\n|---|---|---|---|---|---|")
        for c in CLASS_NAMES:
            L.append(f"| {c} | " + " | ".join(f"{np.mean([r['final']['per_class'][c][m] for r in main]):.2f}" for m in ["pre", "rec", "f1", "spe", "auc"]) + " |")
        L.append(f"\nMCC {arr['mcc'].mean():.3f} | ECE {arr['ece'].mean():.2f}% | Brier {arr['brier'].mean():.4f}")
        L.append("\n### SWA and TTA contribution (from the full runs, test set)\n")
        L.append("| Variant | " + hdr[2:]); L.append("|---|" + "---|" * 6)
        for key, lab in [("best_notta", "best checkpoint, no TTA"), ("best_tta", "best checkpoint + TTA"),
                         ("swa_notta", "SWA, no TTA"), ("swa_tta", "SWA + TTA")]:
            vals = [r[key] for r in main if key in r]
            if vals:
                L.append(f"| {lab} | " + " | ".join(f"{np.mean([v[m] for v in vals]):.2f} ± {np.std([v[m] for v in vals], ddof=1) if len(vals) > 1 else 0:.2f}" for m in M) + " |")
        L.append("\nCalibration (mean over seeds): " + ", ".join(
            f"{lab}: ECE {np.mean([r[k]['ece'] for r in main if k in r]):.2f}%, Brier {np.mean([r[k]['brier'] for r in main if k in r]):.4f}"
            for k, lab in [("best_notta", "no TTA"), ("best_tta", "TTA")] if any(k in r for r in main)))
    full0 = R.get(f"full_s{SEEDS[0]}")
    import re as _re

    def cfg_of(r):
        return "full" if r["group"] == "main" else _re.sub(r"_s\d+$", "", r["name"])
    groups = {}
    for r in R.values():
        if r["group"] == "analysis": continue
        groups.setdefault(cfg_of(r), []).append(r)
    full_runs = {r["run"]["seed"]: r for r in groups.get("full", [])}
    LABEL = {"full": "Full RAM-Net", "abl_no_dct": "w/o DCT branch", "abl_no_moe": "w/o MoE", "abl_no_attention": "w/o attention",
             "abl_no_aux": "w/o auxiliary head", "abl_no_entropy": "w/o entropy regularisation", "abl_no_mixup_cutmix": "w/o MixUp/CutMix",
             "base_tf_efficientnetv2_s": "EfficientNetV2-S (backbone only)", "base_resnet50": "ResNet-50", "base_densenet121": "DenseNet-121",
             "dct_cutoff_0.1": "DCT cutoff 0.1", "dct_cutoff_0.5": "DCT cutoff 0.5", "dct_cutoff_1.0": "DCT cutoff 1.0 (no low-pass)",
             "dct_lognorm": "DCT cutoff 0.3, log-normalised"}

    def ms(vals):
        vals = np.asarray(vals, float)
        return f"{vals.mean():.2f} ± {vals.std(ddof=1):.2f}" if len(vals) > 1 else f"{vals.mean():.2f}"

    def comp_table(keys, variant, title):
        L.append(f"\n{title}\n")
        L.append("| Configuration | seeds | Acc | Pre | Re | F1 | Spe | AUC | MCC | ΔAcc vs full (paired) | paired t p |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for k in keys:
            rs = [r for r in groups.get(k, []) if variant in r]
            if not rs: continue
            vals = {m: [r[variant][m] for r in rs] for m in M + ["mcc"]}
            d, pv = "–", "–"
            if k != "full":
                pairs = [(r[variant]["acc"], full_runs[r["run"]["seed"]][variant]["acc"]) for r in rs
                         if r["run"]["seed"] in full_runs and variant in full_runs[r["run"]["seed"]]]
                if pairs:
                    diff = np.array([a - b for a, b in pairs]); d = ms(diff)
                    if len(diff) > 1 and diff.std() > 0: pv = f"{stats.ttest_1samp(diff, 0).pvalue:.3f}"
            L.append(f"| {LABEL.get(k, k)} | {len(rs)} | " + " | ".join(ms(vals[m]) for m in M) + f" | {ms(vals['mcc'])} | {d} | {pv} |")

    abl_keys = ["full"] + [k for k in LABEL if k.startswith("abl_")]
    base_keys = [k for k in LABEL if k.startswith("base_")] + ["full"]
    dct_keys = ["full", "abl_no_dct"] + [k for k in LABEL if k.startswith("dct_")]
    sd_full = np.std([r["final"]["acc"] for r in full_runs.values()], ddof=1) if len(full_runs) > 1 else float("nan")
    L.append("\n## 3. Ablation — test set, mean ± SD over seeds\n")
    L.append("Two evaluation protocols are shown. (a) *Pre-specified*: final model = best checkpoint or SWA, whichever has higher "
             "val-folder accuracy, + TTA. (b) *Fixed*: best-validation checkpoint + TTA for every configuration. "
             "Δ is computed per seed against the full model with the same seed.")
    comp_table(abl_keys, "final", "**(a) Pre-specified protocol**")
    comp_table(abl_keys, "best_tta", "**(b) Fixed protocol: best checkpoint + TTA**")
    L.append(f"\nSeed-to-seed SD of the full model (protocol a): {sd_full:.2f} pp.")
    L.append("\n## 4. DCT branch sensitivity — mean ± SD over seeds\n")
    comp_table(dct_keys, "final", "**(a) Pre-specified protocol**")
    comp_table(dct_keys, "best_tta", "**(b) Fixed protocol: best checkpoint + TTA**")
    L.append("\n## 5. Baselines under the identical protocol — mean ± SD over seeds\n")
    comp_table(base_keys, "final", "**(a) Pre-specified protocol**")
    comp_table(base_keys, "best_tta", "**(b) Fixed protocol: best checkpoint + TTA**")
    L.append("\n### Accuracy of every configuration under every evaluation variant (mean ± SD)\n")
    L.append("| Configuration | best, no TTA | best + TTA | SWA, no TTA | SWA + TTA | pre-specified final |")
    L.append("|---|---|---|---|---|---|")
    for k in abl_keys + base_keys[:-1] + dct_keys[2:]:
        rs = groups.get(k, [])
        if rs:
            L.append(f"| {LABEL.get(k, k)} | " + " | ".join(ms([r[v]["acc"] for r in rs if v in r]) if any(v in r for r in rs) else "–"
                                                  for v in ["best_notta", "best_tta", "swa_notta", "swa_tta", "final"]) + " |")
    if os.path.exists(f"{rep}/complexity.json"):
        cx = json.load(open(f"{rep}/complexity.json"))
        L.append("\n## 6. Complexity\n")
        L.append(f"- Parameters: **{cx['params_total_M']:.2f} M**; by module (M): " + ", ".join(f"{k} {v:.3f}" for k, v in cx["params_by_module_M"].items()))
        if "GMACs_total" in cx:
            L.append(f"- Compute: **{cx['GMACs_total']:.3f} GMACs** (= {cx['GFLOPs_total_(2xMACs)']:.2f} GFLOPs) at 320×320; by module (MMACs): " + ", ".join(f"{k} {v:.2f}" for k, v in cx["MMACs_by_module"].items()))
        a = cx["attention"]
        L.append(f"- Attention: feature map {cx['feature_maps']['F2']} → {a['token_grid']} = **{a['tokens']} tokens** × {a['dim']}-d, {a['heads']} heads, "
                 f"{a['params']:,} params, {a['MACs_total']/1e6:.2f} MMACs (vs {a['MACs_if_no_downsampling']/1e6:.2f} MMACs without down-sampling)")
        if "latency_T4_incl_dct" in cx:
            for k, v in cx["latency_T4_incl_dct"].items():
                L.append(f"- Latency {k}: {v['ms_per_batch']:.2f} ms/batch, {v['images_per_s']:.1f} img/s")
            L.append(f"- Attention module alone: {cx['attention_module_ms_bs1']:.3f} ms; DCT input transform: {cx['dct_branch_input_ms_bs1']:.3f} ms")
            L.append(f"- Peak GPU memory: inference bs=1 {cx['peak_mem_inference_bs1_MB']:.0f} MB; training bs=20 AMP {cx['peak_mem_training_bs20_amp_GB']:.2f} GB ({cx.get('gpu','')})")
        if "baselines" in cx:
            L.append("- Baselines: " + "; ".join(f"{k}: {v['params_M']:.2f} M params, {v['GMACs']:.2f} GMACs" for k, v in cx["baselines"].items()))
    if full0:
        cnt = np.array(json.load(open(f"{rep}/split_check.json"))["counts"]["train"]) if sc else None
        L.append("\n## 7. Loss weights actually used\n")
        if cnt is not None:
            al = cnt.sum() / (3 * cnt)
            L.append(f"- Training-set counts {cnt.tolist()} → α_c = N/(C·n_c) = " + ", ".join(f"{CLASS_NAMES[i]} {al[i]:.3f}" for i in range(3)))
        L.append(f"- γ_focal = {HP['focal_gamma']}, λ_aux = {HP['lambda_aux']} (label smoothing {HP['label_smoothing']}), λ_div = {HP['lambda_div']}")
    moe_runs = [r for r in R.values() if "moe" in r]
    if moe_runs:
        L.append("\n## 8. Mixture-of-Experts behaviour — test set\n")
        L.append("Gate entropy is normalised by log K (1.0 = perfectly uniform gating). CKA / cosine: similarity of expert outputs "
                 "(1.0 = identical). 'uniform', 'drop', 'only': test accuracy (no TTA) when the gates are replaced.")
        L.append("\n| Run | gate mean (E1,E2,E3) | gate SD | norm. gate entropy | CKA E1-E2 / E1-E3 / E2-E3 | spatial cosine E1-E2 / E1-E3 / E2-E3 | acc normal | uniform gates | drop E1 / E2 / E3 | only E1 / E2 / E3 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(moe_runs, key=lambda r: (r["group"] != "analysis", r["name"])):
            m = r["moe"]; ck = m["cka_pooled"]; cs = m["cosine_spatial"]
            L.append(f"| {r['name']} | {', '.join(f'{v:.3f}' for v in m['gate_mean'])} | {', '.join(f'{v:.4f}' for v in m['gate_std'])} | {m['gate_entropy_normalised']:.4f} | "
                     f"{ck[0][1]:.3f} / {ck[0][2]:.3f} / {ck[1][2]:.3f} | {cs[0][1]:.3f} / {cs[0][2]:.3f} / {cs[1][2]:.3f} | "
                     f"{m['acc_normal_gating']:.2f} | {m['acc_uniform_gates']:.2f} | "
                     f"{m['acc_drop_expert_1']:.2f} / {m['acc_drop_expert_2']:.2f} / {m['acc_drop_expert_3']:.2f} | "
                     f"{m['acc_only_expert_1']:.2f} / {m['acc_only_expert_2']:.2f} / {m['acc_only_expert_3']:.2f} |")
        for r in sorted(moe_runs, key=lambda r: (r["group"] != "analysis", r["name"]))[:3]:
            L.append(f"\nGate mean per class ({r['name']}): " + "; ".join(f"{c}: {', '.join(f'{v:.3f}' for v in g)}" for c, g in r["moe"]["gate_mean_per_class"].items())
                     + f" | Kruskal-Wallis p per expert: {', '.join(f'{p:.3g}' for p in r['moe']['gate_class_dependence_kruskal_p'])}")
    gc_runs = [r for r in R.values() if "gradcam" in r and r["gradcam"].get("n_with_mask")]
    if gc_runs:
        L.append("\n## 9. Grad-CAM localisation vs BUSI ground-truth lesion masks\n")
        for r in sorted(gc_runs, key=lambda r: (r["group"] != "analysis", r["name"])):
            g = r["gradcam"]
            L.append(f"**{r['name']}** — {g['n_with_mask']} benign/malignant test images with masks; lesion covers "
                     f"{100*g.get('mask_area_fraction_mean', float('nan')):.1f}% of the image on average (= expected energy inside lesion for a random map)\n")
            if "with_bg_mask" in g:
                L.append("| Grad-CAM variant | pointing game | (benign / malignant) | energy inside lesion | IoU τ=0.1 / 0.2 / 0.3 / 0.5 | best τ | lesion pixels removed by bg mask |")
                L.append("|---|---|---|---|---|---|---|")
                for tag in ["with_bg_mask", "without_bg_mask"]:
                    x = g[tag]; pc = x["pointing_game_by_class"]
                    L.append(f"| {tag.replace('_', ' ')} | {100*x['pointing_game_acc']:.1f}% | {100*pc.get('Benign', float('nan')):.1f}% / {100*pc.get('Malignant', float('nan')):.1f}% | "
                             f"{100*x['energy_inside_mask_mean']:.1f}% | " + " / ".join(f"{x['iou_by_tau'][t]:.3f}" for t in ["0.1", "0.2", "0.3", "0.5"]) +
                             f" | {x['best_tau_by_iou']} | {100*x.get('lesion_pixels_removed_by_bg_mask', 0):.1f}% |")
            else:
                L.append(f"- (part-1 format) pointing game {100*g['pointing_game_acc']:.1f}%, energy inside lesion {100*g['energy_inside_mask_mean']:.1f}%, best τ {g['best_tau_by_iou']}")
        L.append("\nFigures: gradcam_examples.png, gradcam_threshold_sweep.png, gradcam_iou_vs_tau.png, gradcam_vs_gt_mask.png")
    failed = [os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{OUT}/runs/*/FAILED.txt")]
    missing = [r["name"] for r in build_runs() if r["name"] not in R]
    L.append(f"\n## Run status\nFinished: {len(R)} | not finished: {missing} | failed: {failed}\n")
    open(f"{rep}/REPORT.md", "w").write("\n".join(L))
    # ---------- flat CSV of every evaluation ----------
    rows = []
    for k, r in R.items():
        for v in ["final", "best_notta", "best_tta", "swa_notta", "swa_tta"]:
            if v in r: rows.append(dict(run=k, group=r["group"], variant=v, **{m: r[v][m] for m in M + ["mcc", "kappa", "ece", "brier", "nll"]}))
    if rows: pd.DataFrame(rows).to_csv(f"{rep}/all_results.csv", index=False)
    # ---------- figures ----------
    try:
        if main:
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            for r in main:
                h = pd.read_csv(f"{OUT}/runs/{r['name']}/history.csv")
                ax[0].plot(h.epoch, h.train_loss, label=f"train {r['name']}"); ax[0].plot(h.epoch, h.val_loss, "--", label=f"val {r['name']}")
                ax[1].plot(h.epoch, h.train_acc, label=f"train {r['name']}"); ax[1].plot(h.epoch, h.val_acc, "--", label=f"val {r['name']}")
            ax[0].set_title("Loss"); ax[1].set_title("Accuracy (%)"); ax[0].legend(fontsize=6); ax[1].legend(fontsize=6)
            for a in ax: a.set_xlabel("epoch")
            plt.tight_layout(); plt.savefig(f"{rep}/training_curves.png", dpi=150); plt.close()
        if full0:
            import seaborn as sns
            from sklearn.metrics import roc_curve
            cm = np.array(full0["final"]["cm"])
            plt.figure(figsize=(5, 4)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
            plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Test confusion matrix ({full0['name']})"); plt.tight_layout()
            plt.savefig(f"{rep}/confusion_matrix.png", dpi=150); plt.close()
            P = np.load(f"{OUT}/runs/{full0['name']}/test_probs.npz"); y = P["y"]; p = P[f"{full0['chosen']}_tta"]
            plt.figure(figsize=(5, 4.5))
            for c in range(3):
                fpr, tpr, _ = roc_curve((y == c).astype(int), p[:, c])
                plt.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC {full0['final']['per_class'][CLASS_NAMES[c]]['auc']:.2f})")
            plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.tight_layout()
            plt.savefig(f"{rep}/roc_curves.png", dpi=150); plt.close()
            plt.figure(figsize=(5, 4.5))
            for key, lab in [("best_notta", "no TTA"), (f"{full0['chosen']}_tta", "TTA (final)")]:
                if key not in P: continue
                q = P[key]; conf = q.max(1); cor = q.argmax(1) == y; bins = np.linspace(0, 1, 11); xs, ys = [], []
                for lo, hi in zip(bins[:-1], bins[1:]):
                    m = (conf > lo) & (conf <= hi)
                    if m.sum() > 0: xs.append(conf[m].mean()); ys.append(cor[m].mean())
                plt.plot(xs, ys, "o-", label=lab)
            plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("confidence"); plt.ylabel("accuracy"); plt.title("Reliability diagram (test)")
            plt.legend(); plt.tight_layout(); plt.savefig(f"{rep}/reliability_diagram.png", dpi=150); plt.close()
        abl_k = [k for k in abl_keys if k in groups]
        if abl_k:
            mu = [np.mean([r["final"]["acc"] for r in groups[k]]) for k in abl_k]
            sd = [np.std([r["final"]["acc"] for r in groups[k]], ddof=1) if len(groups[k]) > 1 else 0 for k in abl_k]
            mu2 = [np.mean([r["best_tta"]["acc"] for r in groups[k]]) for k in abl_k]
            sd2 = [np.std([r["best_tta"]["acc"] for r in groups[k]], ddof=1) if len(groups[k]) > 1 else 0 for k in abl_k]
            xx = np.arange(len(abl_k)); plt.figure(figsize=(10, 4))
            plt.bar(xx - 0.2, mu, 0.4, yerr=sd, capsize=3, label="pre-specified protocol")
            plt.bar(xx + 0.2, mu2, 0.4, yerr=sd2, capsize=3, label="best checkpoint + TTA")
            plt.xticks(xx, [LABEL.get(k, k) for k in abl_k], rotation=25, ha="right"); plt.ylim(max(0, min(mu + mu2) - 10), 100)
            plt.ylabel("test accuracy (%), mean ± SD over seeds"); plt.legend(); plt.title("Ablation (BUSI test)")
            plt.tight_layout(); plt.savefig(f"{rep}/ablation.png", dpi=150); plt.close()
        mr = sorted([r for r in R.values() if "moe" in r], key=lambda r: (r["group"] != "analysis", r["name"]))[:2]
        if mr:
            fig, ax = plt.subplots(1, len(mr), figsize=(5 * len(mr), 3.5)); ax = np.atleast_1d(ax)
            for a, r in zip(ax, mr):
                gm = np.array([r["moe"]["gate_mean_per_class"][c] for c in CLASS_NAMES if c in r["moe"]["gate_mean_per_class"]])
                a.imshow(gm, vmin=0, vmax=1, cmap="viridis"); a.set_yticks(range(len(gm))); a.set_yticklabels(CLASS_NAMES)
                a.set_xticks(range(gm.shape[1])); a.set_xticklabels([f"E{k+1}" for k in range(gm.shape[1])])
                for i in range(gm.shape[0]):
                    for j in range(gm.shape[1]): a.text(j, i, f"{gm[i, j]:.3f}", ha="center", va="center", color="w", fontsize=9)
                a.set_title(f"mean gate weight per class\n{r['name']}")
            plt.tight_layout(); plt.savefig(f"{rep}/moe_gates_per_class.png", dpi=150); plt.close()
        an = R.get("analysis_full_s42") or full0
        if an:
            for f in glob.glob(f"{OUT}/runs/{an['name']}/gradcam/*.png"): shutil.copy(f, rep)
    except Exception:
        traceback.print_exc()
    # ---------- zip (no model weights, no cache) ----------
    zdir = f"{OUT}_zip"; shutil.rmtree(zdir, ignore_errors=True)
    shutil.copytree(OUT, zdir, ignore=shutil.ignore_patterns("*.pth", "cache", "cams.npy", "CLAIMED"))
    shutil.make_archive(os.path.join(os.path.dirname(OUT), "ramnet_revision_results"), "zip", zdir)
    shutil.rmtree(zdir, ignore_errors=True)
    print("\n" + "\n".join(L))
    log(f"REPORT: {rep}/REPORT.md  |  ZIP: {os.path.join(os.path.dirname(OUT), 'ramnet_revision_results.zip')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    a, _ = ap.parse_known_args()
    if a.worker is not None:
        worker(a.worker)
    elif a.report_only:
        make_report()
    else:
        main()
