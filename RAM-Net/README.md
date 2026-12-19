# RAM-Net

Code for the paper **"A Resource-Aware Multi-Modality Network for Breast Cancer Classification Using Spatial and Frequency Feature Fusion"**.

RAM-Net is a dual-domain network. It looks at each image in two ways: an EfficientNetV2-S branch learns spatial features, and a small encoder learns from the image's discrete cosine transform (DCT). The two are refined by a three-expert mixture-of-experts block and a light multi-head self-attention layer, then fused for classification. The same architecture and settings are used, unchanged, for ultrasound, histopathology, and mammography.

| | |
|---|---|
| Parameters | 20.75 M |
| Computation | 6.06 GMACs at 320 × 320 |
| Latency (Tesla T4, batch 1, FP32) | 20.1 ms per image |
| Training memory (batch 20, AMP) | 3.41 GB |

## Repository contents

```
RAM-Net/
├── ramnet_train.py                      # training and evaluation used for the main results (Table 1, Tables 2-6)
├── revision/
│   ├── ramnet_revision_busi_v2.py       # BUSI, leakage-free split: ablations, baselines, MoE, calibration, Grad-CAM (Section 5.5)
│   ├── ramnet_breakhis_30ep.py          # BreakHis, patient-level split, 30 epochs, 3 seeds
│   ├── ramnet_breakhis_ablation.py      # BreakHis, patient-level split, ablation (15 epochs, 2 seeds)
│   ├── ramnet_latency.py                # latency and memory vs baselines (Table 10), BreakHis split counts (Table 8)
│   └── split_counts.py                  # dataset sizes and split counts for DMID, LUMINA, KAUH-BCMD
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Datasets

The datasets are public and are **not** included here. Download them from their sources:

| Dataset | Modality | Link |
|---|---|---|
| BUSI | Ultrasound | https://scholar.cu.edu.eg/?q=afahmy/pages/dataset |
| BreakHis | Histopathology | https://www.kaggle.com/datasets/waseemalastal/breakhis-breast-cancer-histopathological-dataset |
| DMID | Mammography | https://www.kaggle.com/datasets/orvile/dmid-breast-cancer-mammography-dataset |
| LUMINA | Mammography | https://www.kaggle.com/datasets/phy710/lumina-mammography-dataset |
| KAUH-BCMD | Mammography | https://www.kaggle.com/datasets/orvile/kau-bcmd-mamography-dataset |

## Running the code

All scripts were run on Kaggle with two NVIDIA Tesla T4 GPUs (PyTorch, timm). They also run on any machine with a CUDA GPU after the dataset paths at the top of each script are changed.

1. Create a Kaggle notebook, set **Accelerator → GPU T4 x2**, and turn **Internet** on (ImageNet weights are downloaded by timm).
2. Add the dataset you need with **Add Input**.
3. Paste a script into a cell, or write it to a file and run it:

```
%%writefile ramnet_revision_busi_v2.py
# paste the file here
```
```
!python ramnet_revision_busi_v2.py
```

Each script explains its own settings in the docstring at the top. Results are written to `/kaggle/working`, including a `REPORT.md`, a CSV of all metrics, figures, and per-image test predictions.

**Main training (`ramnet_train.py`).** Set `Config.DATA_PATH` to a folder with `train/`, `val/`, and `test/` sub-folders, each holding one folder per class (`normal/`, `benign/`, `mal/`).

**BUSI revision runs.** These need an augmented copy of BUSI split by source image, so all augmented versions of one image stay in the same partition. Set `BUSI_AUG_DIR` to that copy and `BUSI_ORIG_DIR` to the original BUSI (used only for the lesion masks). The complete set of runs takes more than one 12-hour Kaggle session; attach the previous output and set `PREVIOUS_OUTPUT` to continue, and finished runs are skipped.

**BreakHis runs.** Attach BreakHis; the folder is found automatically. Patients are split once (seed 0) into 70 / 15 / 15% for training, validation, and test, so no patient appears in two partitions.

**Latency and split counts.** `ramnet_latency.py` needs a GPU but no dataset (attach BreakHis to also get the patient counts). `split_counts.py` runs on CPU.

## Requirements

```
pip install -r requirements.txt
```

Tested with Python 3.10–3.12, PyTorch 2.x, and timm 1.0.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT License. See `LICENSE`.
