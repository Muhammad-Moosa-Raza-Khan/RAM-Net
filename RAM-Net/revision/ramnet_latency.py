"""
RAM-Net - latency and memory comparison with the baseline models (Table 10 of the paper).

Run on Kaggle with a T4 GPU (Settings -> Accelerator -> GPU T4 x2; one GPU is used).
No dataset is needed: models use random weights, which do not change speed or memory.
Takes about 5-10 minutes. Results are printed and saved as latency_results.md / breakhis_partitions.md.
Optional: attach the BreakHis dataset too, and the script also prints patient/image counts per split.

Measures, for RAM-Net, EfficientNetV2-S, ResNet-50 and DenseNet-121 at 320x320:
  - parameters, latency (ms/image) and throughput (images/s)
  - batch size 1 and 32, FP32 and FP16 autocast
  - single pass vs 6-view TTA (the paper's TTA: original, H-flip, V-flip, HV-flip, 2 scale views)
  - peak GPU memory for inference (bs 1 and 32) and training (bs 20, AMP, one step)
RAM-Net timing includes the DCT transform of the input.
"""
import os, sys, json, time, math, subprocess
try:
    import timm
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=False); import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

HP = dict(img=320, num_classes=3, feat_dim=256, num_experts=3, att_heads=4, batch=20, tta=6,
          dct_cutoff=0.3, dct_beta=0.1, att_gamma_init=0.1, use_dct=True, use_moe=True, use_att=True, baseline=None)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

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




def tta_views(x01, n):
    views = [x01, x01.flip(3), x01.flip(2), x01.flip(2).flip(3)]
    H, W = x01.shape[2:]
    for s in [0.97, 1.03][: max(0, n - 4)]:
        v = F.interpolate(x01, size=(int(H * s), int(W * s)), mode="bilinear", align_corners=False)
        views.append(F.interpolate(v, size=(H, W), mode="bilinear", align_corners=False))
    return views[:n]


def main():
    assert torch.cuda.is_available(), "Turn on a GPU (T4) in Kaggle settings"
    dev = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    mean, std = MEAN.to(dev), STD.to(dev)
    ft = FreqTransform(HP["img"], HP["dct_cutoff"], HP["dct_beta"], "none", dev)
    names = {"RAM-Net": None, "EfficientNetV2-S": "tf_efficientnetv2_s", "ResNet-50": "resnet50", "DenseNet-121": "densenet121"}
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "timm": timm.__version__, "models": {}}

    def make(b):
        cfg = dict(HP); cfg["baseline"] = b
        return build_model(cfg, pretrained=False).to(dev)

    def forward(m, b, x01):
        fq = ft(x01) if b is None else None
        return m((x01 - mean) / std, fq)[0]

    @torch.no_grad()
    def bench(m, b, bs, amp, n_views, iters):
        x = torch.rand(bs, 3, HP["img"], HP["img"], device=dev)
        def once():
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                p = 0
                for v in (tta_views(x, n_views) if n_views > 1 else [x]):
                    p = p + F.softmax(forward(m, b, v).float(), 1)
            return p
        for _ in range(10): once()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(iters): once()
        torch.cuda.synchronize()
        dt = (time.time() - t) / iters
        return dict(ms_per_batch=1000 * dt, ms_per_image=1000 * dt / bs, images_per_s=bs / dt)

    for name, b in names.items():
        print("benchmarking", name, flush=True)
        m = make(b).eval()
        r = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, "latency": {}}
        for bs in [1, 32]:
            for amp in [False, True]:
                for nv in [1, HP["tta"]]:
                    key = f"bs{bs}_{'fp16' if amp else 'fp32'}_{'tta6' if nv > 1 else 'single'}"
                    r["latency"][key] = bench(m, b, bs, amp, nv, iters=(100 if bs == 1 else 20))
        for bs in [1, 32]:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                forward(m, b, torch.rand(bs, 3, HP["img"], HP["img"], device=dev))
            r[f"peak_mem_infer_bs{bs}_fp16_MB"] = torch.cuda.max_memory_allocated(dev) / 1024 ** 2
        del m; torch.cuda.empty_cache()
        mt = make(b).train(); opt = torch.optim.AdamW(mt.parameters(), 1e-4)
        try:
            sc = torch.amp.GradScaler("cuda")
        except Exception:
            sc = torch.cuda.amp.GradScaler()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        xb = torch.rand(HP["batch"], 3, HP["img"], HP["img"], device=dev); yb = torch.randint(0, 3, (HP["batch"],), device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lo = forward(mt, b, xb); loss = F.cross_entropy(lo.float(), yb)
        sc.scale(loss).backward(); sc.step(opt); sc.update()
        r["peak_mem_train_bs20_amp_GB"] = torch.cuda.max_memory_allocated(dev) / 1024 ** 3
        del mt, opt; torch.cuda.empty_cache()
        out["models"][name] = r

    L = [f"GPU: {out['gpu']} | torch {out['torch']} | timm {out['timm']} | input 320x320 | random weights", "",
         "| Model | Params (M) | bs1 FP32 ms/img | bs1 FP16 ms/img | bs32 FP16 img/s | bs1 FP32 + TTA(6) ms/img | bs32 FP16 + TTA(6) img/s | Infer mem bs1 (MB) | Infer mem bs32 (MB) | Train mem bs20 AMP (GB) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in out["models"].items():
        la = r["latency"]
        L.append(f"| {n} | {r['params_M']:.2f} | {la['bs1_fp32_single']['ms_per_image']:.2f} | {la['bs1_fp16_single']['ms_per_image']:.2f} | "
                 f"{la['bs32_fp16_single']['images_per_s']:.1f} | {la['bs1_fp32_tta6']['ms_per_image']:.2f} | {la['bs32_fp16_tta6']['images_per_s']:.1f} | "
                 f"{r['peak_mem_infer_bs1_fp16_MB']:.0f} | {r['peak_mem_infer_bs32_fp16_MB']:.0f} | {r['peak_mem_train_bs20_amp_GB']:.2f} |")
    txt = "\n".join(L)
    print("\n" + txt)
    os.makedirs("/kaggle/working", exist_ok=True) if os.path.exists("/kaggle") else None
    od = "/kaggle/working" if os.path.exists("/kaggle") else "."
    open(f"{od}/latency_results.md", "w").write(txt + "\n")
    json.dump(out, open(f"{od}/latency_results.json", "w"), indent=1)
    print(f"\nSaved {od}/latency_results.md and latency_results.json")


# ---------------- optional: BreakHis patient-level partition counts (Table 8) ----------------
# If the BreakHis dataset is attached to this notebook (same one used for the 30-epoch run), this prints
# the number of patients and images per partition and class for the exact split used in the paper
# (fixed seed 0, 15% / 15% of patients per class for test / val). No images are loaded.
def breakhis_counts():
    import re, numpy as np
    root = None
    for dp, dns, _ in os.walk("/kaggle/input"):
        if {"benign", "malignant"} <= set(dns) and "breakhis" in dp.lower():
            root = dp; break
    if root is None:
        print("BreakHis not attached - skipping partition counts"); return None
    paths, labels, pids = [], [], []
    for lab, cls in enumerate(["benign", "malignant"]):
        for dp, _, fns in os.walk(os.path.join(root, cls)):
            for fn in sorted(fns):
                m = re.match(r"SOB_[BM]_\w+-(\d+-\w+)-\d+-\d+\.png$", fn, flags=re.I)
                if m:
                    paths.append(os.path.join(dp, fn)); labels.append(lab); pids.append(m.group(1))
    labels = np.array(labels); pids = np.array(pids)
    rng = np.random.default_rng(0)
    pat_label = {p: int(np.round(labels[pids == p].mean())) for p in sorted(set(pids))}
    assign = {}
    for lab in (0, 1):
        ps = np.array(sorted(p for p, l in pat_label.items() if l == lab)); rng.shuffle(ps)
        n = len(ps); nt = max(1, int(round(0.15 * n))); nv = max(1, int(round(0.15 * n)))
        for p in ps[:nt]: assign[p] = "test"
        for p in ps[nt:nt + nv]: assign[p] = "val"
        for p in ps[nt + nv:]: assign[p] = "train"
    res = {"total_images": int(len(paths)), "total_patients": int(len(set(pids)))}
    lines = ["", "BreakHis patient-level partitions (seed 0):", "| Split | Patients (benign / malignant) | Images (benign / malignant) |", "|---|---|---|"]
    for sp in ["train", "val", "test"]:
        ps = [p for p in set(pids) if assign[p] == sp]
        pb = sum(pat_label[p] == 0 for p in ps); pm = len(ps) - pb
        idx = np.array([i for i, p in enumerate(pids) if assign[p] == sp], dtype=int)
        ib = int((labels[idx] == 0).sum()); im = int((labels[idx] == 1).sum())
        res[sp] = dict(patients=len(ps), patients_benign=int(pb), patients_malignant=int(pm), images=int(len(idx)), images_benign=ib, images_malignant=im)
        lines.append(f"| {sp} | {len(ps)} ({pb} / {pm}) | {len(idx)} ({ib} / {im}) |")
    txt = "\n".join(lines); print(txt)
    od = "/kaggle/working" if os.path.exists("/kaggle") else "."
    open(f"{od}/breakhis_partitions.md", "w").write(txt + "\n")
    return res


if __name__ == "__main__":
    try:
        breakhis_counts()
    except Exception as e:
        print("BreakHis counts skipped:", e)
    main()
