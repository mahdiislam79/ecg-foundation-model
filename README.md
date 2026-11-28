# ECG Foundation Models: Self-Supervised Pretraining on MIMIC-IV-ECG with One Consumer GPU

**Question.** Which current self-supervised objectives give a useful 12-lead ECG encoder when pretraining is limited to 100k patients and one 8 GB laptop GPU? And how should such encoders be evaluated and selected?

**What was done.** Five objectives were pretrained on the same patient-disjoint split of MIMIC-IV-ECG (100k train / 10k val / 10k test subjects, one ECG per subject, 12 leads × 10 s at 100 Hz):

| Run | Objective | Encoder | Notebook |
|---|---|---|---|
| `simclr_r18_1d` | SimCLR; random-resized-crop + time-out (Mehari & Strodthoff 2022 augmentations) | 1D ResNet-18 (kernel 7), 512-d | `notebooks/original/simclr_ecg.ipynb` |
| `simclr_r18_1d_strongaug` | SimCLR; stronger crop/time-out + per-lead gain + physiological noise (powerline, EMG, baseline shift/wander) | same | `simclr_ecg2.ipynb` |
| `dino_r18_1d` | DINO (2 views, 4096 prototypes, EMA teacher) | same | `dino_ecg.ipynb` |
| `jepa_vit1d` | I-JEPA (no augmentation; multi-block masking over 50 tokens of 0.2 s) | 1D ViT, d=384, 6 layers | `jepa_ecg.ipynb` |
| `clip_r18sig_vits_img` | CLIP-style contrastive alignment of each signal with an ECG **image** rendered from it (ecg-image-kit; 240k images: clean + one artifact variant per record) | ResNet-18 signal encoder + ViT-S image encoder | `clip_ecg.ipynb`, `ECG_mimic_images.ipynb` |
| `simclr_ecgfounder*` | NT-Xent between augmented student and frozen ECGFounder embedding | ResNet-18 / ResNet-50 student | incomplete (see below) |

The original notebooks are kept unchanged in `notebooks/original/` for provenance. This repository adds a **standard, reproducible evaluation** of the resulting checkpoints.

---

## Results

### A. Obtained in the original notebooks (non-standard protocol)
PTB-XL records with exactly one diagnostic superclass (16,244), custom patient-disjoint split (10,000 train / 6,244 test), 20-NN cosine on frozen embeddings, macro one-vs-rest AUROC. One seed. Checkpoint chosen by validation RankMe (CLIP: by validation signal→image R@1).

| Run | kNN accuracy | macro-F1 | macro AUROC | Status |
|---|---|---|---|---|
| SimCLR, default aug, 200 ep | 0.705 | 0.486 | 0.817 | obtained (`simclr_ecg.ipynb`) |
| SimCLR, strong aug, 1000 ep | 0.754 | 0.546 | **0.854** | obtained (`simclr_ecg2.ipynb`) |
| DINO, 1000 ep | 0.741 | 0.527 | 0.822 | obtained (`dino_ecg.ipynb`) |
| I-JEPA (best ep 184) | 0.691 | 0.449 | 0.807 | obtained (`jepa_ecg.ipynb`) |
| Signal↔image CLIP (best ep 136) | 0.718 | 0.492 | 0.832 | obtained (`clip_ecg.ipynb`) |
| CLIP cross-modal retrieval, test signal→image R@1 | 0.995 | | | obtained (`clip_ecg.ipynb`) |
| ECGFounder distillation (ResNet-50 student) | stopped at epoch 27; train loss fell 7.06→1.34 while val loss rose 7.05→~8.6 | | | incomplete |

Caveats: the 200→1000-epoch SimCLR comparison changes augmentation **and** training length; CNN vs ViT confounds objective with architecture; HYP recall is ≤1.6% for every model (kNN under class imbalance).

### B. Standard PTB-XL protocol (this repo): *pending, run `notebooks/colab_day1_ecg.ipynb`*
Folds 1–8 train / 9 val / 10 test (Strodthoff et al. 2021), multi-label `superdiagnostic` (5) and `all` (71), linear probe and kNN on frozen embeddings, 1/10/100% labels, 95% bootstrap CIs. Baselines: random-init encoders, supervised ResNet-18 from scratch, frozen ECGFounder.

| Model | superdiag. linear 100% | superdiag. linear 10% | superdiag. linear 1% | all linear 100% | Status |
|---|---|---|---|---|---|
| (filled from `results/ptbxl_summary.md`) | | | | | planned |

### C. Identity vs. state (this repo): *pending, run `scripts/identity_mimic.py` on the laptop*
Cross-visit patient re-identification R@1 on held-out MIMIC test patients with ≥2 ECGs, per model. Status: planned.

### D. Is RankMe a reliable selection metric for ECG JEPA? *optional, `scripts/rankme_snapshots.py`*
Status: planned. (A comment in `clip_ecg.ipynb` reports Spearman −0.90 between RankMe and AUROC for I-JEPA; the underlying data are not in this repo, so this re-runs the analysis.)

---

## Reproduce

```bash
pip install -r requirements.txt
# 1. embeddings for every checkpoint (+ ECGFounder) on PTB-XL
python scripts/embed_ptbxl.py --ptbxl <PTB-XL dir> --ckpt_dir <runs/> --out results \
    --ecgfounder_repo <ECGFounder clone> --ecgfounder_ckpt <12_lead_ECGFounder.pth>
# 2. supervised baseline
python scripts/train_supervised.py --ptbxl <PTB-XL dir> --out results
# 3. probes + summary (also re-runs the notebooks' legacy kNN as a loading check)
python scripts/probe_ptbxl.py --ptbxl <PTB-XL dir> --out results
# 4. identity across visits (needs local MIMIC-IV-ECG)
python scripts/identity_mimic.py --mimic_root <mimic-iv-ecg dir> --ckpt_dir <runs/> --out results
# 5. optional: RankMe vs. AUROC across saved snapshots
python scripts/rankme_snapshots.py --ptbxl <PTB-XL dir> --run_dir <runs/jepa_vit1d> --kind vit1d --out results
```
On Colab: `notebooks/colab_day1_ecg.ipynb` runs 1–3 (and 5).

**Data** (not redistributed): [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/) and [PTB-XL](https://physionet.org/content/ptb-xl/) from PhysioNet; check each dataset's licence before publishing derived files. `splits/mimic_120k.csv` is the exact pretraining split (subject/study IDs only).

**Notes for interpretation**
- Input pipeline for the five SSL encoders matches pretraining exactly: 100 Hz, MIMIC lead order (I, II, III, aVR, aVF, aVL, V1–V6; PTB-XL is reordered), per-lead z-score.
- ECGFounder is fed with its own pipeline (500 Hz, standard lead order I, II, III, aVR, aVL, aVF, …, notch + 0.67–40 Hz band-pass + median baseline removal, global z-score; from its `dataset.py`/`util.py`). The original distillation notebook fed it MIMIC lead order with per-lead z-scoring, which differs from ECGFounder's own MIMIC pipeline (aVL/aVF swapped); that run should be redone before any conclusion is drawn from it.

## References
- Strodthoff et al. Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL. IEEE JBHI 2021. https://arxiv.org/abs/2004.13701
- Mehari & Strodthoff. Self-supervised representation learning from 12-lead ECG data. Comput. Biol. Med. 2022. https://arxiv.org/abs/2103.12676
- Chen et al. SimCLR, ICML 2020; Caron et al. DINO, ICCV 2021; Assran et al. I-JEPA, CVPR 2023; Radford et al. CLIP, ICML 2021.
- Garrido et al. RankMe. ICML 2023. https://arxiv.org/abs/2210.02885
- Li et al. ECGFounder. NEJM AI 2025. https://arxiv.org/abs/2410.04133
- Shivashankara et al. ECG-Image-Kit. Physiol. Meas. 2024. https://github.com/alphanumericslab/ecg-image-kit
- Al-Masud, Lopez Alcaraz & Strodthoff. Benchmarking ECG FMs: A Reality Check Across Clinical Tasks. ICLR 2026. https://arxiv.org/abs/2509.25095
- Diamant et al. Patient Contrastive Learning (PCLR). PLoS Comput. Biol. 2022. https://arxiv.org/abs/2104.04569
