# BacilliNet12: An Enhanced YOLO12 with SPD-Conv and P2 Detection Head for Tuberculosis Bacilli Detection and Counting in Sputum Smear Images

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24783095.svg)](https://doi.org/10.5281/zenodo.24783095)

Official reproducible repository for **BacilliNet12**, a lightweight framework for detecting and counting *Mycobacterium tuberculosis* acid-fast bacilli (AFB) in Ziehl–Neelsen (ZN) sputum-smear microscopy images.

BacilliNet12 extends **YOLO12 Nano** (`3.12 M` parameters, `10.4` GFLOPs at `640 × 640`) with:
- **SPD-Conv (Space-to-Depth Convolution)** replacing the first two strided convolutions to preserve fine spatial detail of thin bacilli.
- **P2 Detection Head (stride 4)** complementing P3/P4/P5 to recover very small and densely clustered bacilli.
- **Multi-stage Preprocessing**: Median filter (`3×3`) → CLAHE on `L*` (`clipLimit=2.0`, `8×8`) → CIELAB `a*` red-channel Otsu enhancement (`Eqs. 1–6`).

On the held-out **test partition** (144 FoVs, 1,138 bacilli; split at the slide level during data preparation, see the note at the end), BacilliNet12 (S24) achieves **94.05% mAP50**, **43.71% mAP50-95**, **90.58% precision**, **91.47% recall**, **0.80 bacilli/image MAE** (65.52% reduction vs. S1), **94.02 ± 0.18% (unified Table 2 protocol; 93.98 ± 0.23% original Table 9) 5-seed mAP50**, and **78.74 FPS** model-only (**56.66 FPS** end-to-end including CPU preprocessing).

---

## Repository Structure

```text
Configs/
    yolo12n-standard.yaml          Standard YOLO12n baseline (S1–S6)
    yolo12n-spd.yaml               YOLO12n + SPD-Conv (S7–S12)
    yolo12n-p2.yaml                YOLO12n + P2 head (S13–S18)
    bacillinet12.yaml              BacilliNet12 = SPD-Conv + P2 head (S19–S24)
weights/
    yolo12n_standard.pt            Standard YOLO12n, Full preprocessing (S6)
    yolo12n-spd_full_best.pt       YOLO12n + SPD-Conv, Full preprocessing (S12)
    yolo12n-p2_full_best.pt        YOLO12n + P2 head, Full preprocessing (S18)
    bacillinet12_best.pt           BacilliNet12, Full preprocessing (S24, Proposed)
spdconv_register.py                Shared SPDConv module & Ultralytics registration
Preprocessing.py                   Multi-stage Median + CLAHE + CIELAB pipeline (Eqs. 1–6)
audit_dataset.py                   Two-stage integrity audit (MD5/SHA-256, dHash, SSIM)
Training.py                        24-scenario ablation training (Table 2 & Table 3)
stability_seeds.py                 5-seed stability training (Tables 9–10; original & unified protocol)
evaluate_frozen.py                 Validation-frozen tau*_val evaluation and counting metrics (Tables 4, 5, 13)
stratified_recall.py               Matched-recall precision and size/crowding/contrast-stratified recall (Table 7)
paired_bootstrap.py                Paired FoV-level bootstrap CIs and Wilcoxon tests, S24 vs. S6/S12/S18 (Table 11)
export_reviewer_artifacts.py       Subset image lists, SHA-256, per-image test counts/boxes, density strata (Table 14)
benchmark_speed.py                 GPU model-only + CPU offline end-to-end latency benchmark (Table 8)
detect_count_compare.py            Qualitative 2x2 detection & counting comparison, per-image TP/FP/FN (Table 12)
scripts/plot_results.py            Fig. 7 (from Table 6) and Fig. 8a–b, 9a–b computed from the trained models
tests/test_preprocessing.py        Unit tests (signed subtraction, empty-mask, clipping, determinism)
results/                           All synchronized paper tables (Tables 1–15) in CSV format
weights_map_example.yaml           Scenario-to-weights mapping template
requirements.txt                   Python dependencies
CITATION.cff / .zenodo.json        Zenodo archival & citation metadata
LICENSE                            GNU AGPL-3.0
```

The four configurations share the same modified YOLO12n backbone (narrower C3k2 blocks in the first two stages, one A2C2f block with area 1 in each of the P4 and P5 stages) and use area attention in the P4 fusion block of the neck. They differ in the first two downsampling layers (strided Conv vs. SPD-Conv), in the P2 branch, and in the P3 fusion block: the standard baseline (`yolo12n-standard.yaml`, S1–S6) uses an A2C2f block there, while the SPD-Conv, P2-head and BacilliNet12 configurations use a C3k2 block. The released weights were trained with exactly these files.

---

## Installation & Unit Tests

Reference environment (Section 3.5): Windows, Python ≥ 3.10, PyTorch `2.12.0` (CUDA `12.6`), Ultralytics `8.4.157`, NVIDIA GeForce RTX 5090 (32 GB).

```bash
git clone https://github.com/samsulchin/BacilliNet12-An-Enhanced-YOLO12-for-Bacilli-Detection-and-Counting-in-Sputum-Smear-Images.git
cd BacilliNet12-An-Enhanced-YOLO12-for-Bacilli-Detection-and-Counting-in-Sputum-Smear-Images
pip install -r requirements.txt

# Verify preprocessing unit tests (signed subtraction, empty-mask, clipping)
python -m unittest discover -s tests -v
```

---

## Dataset Partition (Table 1)

Primary dataset: **1,438 unique ZN-stained sputum smear FoVs** (60 patient slides, 0 bacillus-negative FoVs, 11,447 annotated bacilli), partitioned at the **slide (patient) level** during data preparation (see the note at the end):

| Subset | Slides (Patients) | Unique Images (FoVs) | Mean FoVs/Slide | Total Annotations | Bacilli/Image | Share (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Train | 48 | 1,150 | 23.96 | 9,177 | 7.98 | 80.0 |
| Val | 6 | 144 | 24.00 | 1,132 | 7.86 | 10.0 |
| Test | 6 | 144 | 24.00 | 1,138 | 7.90 | 10.0 |
| **Total** | **60** | **1,438** | **23.97** | **11,447** | **7.96** | **100.0** |

The raw images are publicly available from the dataset described in H. Yuniarti et al., "A Comprehensive Raw Dataset of Ziehl-Neelsen-Stained Sputum Smear Microscopy Images for Mycobacterium Tuberculosis Detection," *Data in Brief*, vol. 67, 112908, 2026, [doi:10.1016/j.dib.2026.112908](https://doi.org/10.1016/j.dib.2026.112908). The train/validation/test split used here differs from the split in that dataset; the file lists of each subset are written by `export_reviewer_artifacts.py` to `manifests/`, so the experimental data can be rebuilt from the raw images with `Preprocessing.py`.

---

## Quick Usage

```bash
# 1. Dataset integrity audit (MD5/SHA-256, dHash <= 8, SSIM >= 0.85)
python audit_dataset.py --data-root /path/to/DATASET_FIX --out-dir manifests

# 2. Multi-stage preprocessing (generates all 5 variants)
python Preprocessing.py --src /path/to/DATASET_FIX --out-root /path/to/datasets

# 3. Train 24 scenarios (Seed 0, deterministic, Table 2 hyperparameters)
python Training.py --data-root /path/to/datasets --cfg-dir Configs

# 4. Unified 5-seed stability across architectures (Table 10)
python stability_seeds.py --data /path/to/datasets/DATASET_FULL_BOOST/data_preprocessed.yaml \
    --cfg Configs/bacillinet12.yaml --protocol unified --seeds 0 42 128 512 1024

# 5. Validation-frozen threshold selection & test-set counting evaluation (Tables 4, 5, 13)
python evaluate_frozen.py --weights weights/bacillinet12_best.pt --data-dir /path/to/datasets/DATASET_FULL_BOOST

# 6. Model-only & End-to-End CPU+GPU latency benchmark (Table 8)
python benchmark_speed.py --data /path/to/datasets/DATASET_FULL_BOOST/data_preprocessed.yaml \
    --raw-test-images /path/to/DATASET_FIX/test/images --weights-map weights_map_example.yaml

# 7. Figures 8a-b and 9a-b from the four models in weights/ (also saves the plotted data as CSV)
python scripts/plot_results.py --data-dir /path/to/datasets/DATASET_FULL_BOOST --out-dir figures

# 8. Matched-recall precision and stratified recall (Table 7)
python stratified_recall.py --data-dir /path/to/datasets/DATASET_FULL_BOOST

# 9. Qualitative comparison and TP/FP/FN on one test image (Table 12, conf = 0.25)
python detect_count_compare.py --image /path/to/test/images/IMAGE.png --label /path/to/test/labels/IMAGE.txt

# 10. Paired FoV-level bootstrap, S24 vs. S6/S12/S18 (Table 11)
python paired_bootstrap.py --data-dir /path/to/datasets/DATASET_FULL_BOOST --out-dir bootstrap

# 11. Subset image lists, per-image test predictions/counts and density strata (manifests/, Table 14)
python export_reviewer_artifacts.py --dataset /path/to/datasets/DATASET_FULL_BOOST \
    --raw-dataset /path/to/DATASET_FIX --out-dir manifests
```

---

## Main Results Summary (Synchronized with Tables 4–15)

| Model (Full Preprocessing) | Params (M) | GFLOPs | τ*val | P (%) | R (%) | F1 (%) | Test mAP50 (%) | Test mAP50-95 (%) | 5-Seed mAP50 (%) | Model FPS | E2E FPS | MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S6: Standard YOLO12n | 2.56 | 6.3 | 0.38 | 82.84 | 83.06 | 82.95 | 89.64 | 42.85 | 89.48 ± 0.52 | 75.36 | 54.88 | 1.85 |
| S12: + SPD-Conv | – | – | 0.46 | 92.50 | 86.54 | 89.42 | 92.05 | 41.80 | 91.96 ± 0.39 | 86.51 | 60.57 | 1.22 |
| S18: + P2 head | – | – | 0.35 | 90.49 | 94.89 | 92.64 | 91.02 | 42.26 | 91.11 ± 0.36 | 77.58 | 56.05 | 0.99 |
| **S24: BacilliNet12 (Proposed)** | **3.12** | **10.4** | **0.37** | **90.58** | **91.47** | **91.02** | **94.05** | **43.71** | **94.02 ± 0.18** | **78.74** | **56.66** | **0.80** |

All synchronized CSV tables (`table1_dataset_split.csv` through `table15_comparison_previous_studies.csv`) are stored under `results/`.

---

## Citation & License

Licensed under **GNU AGPL-3.0** (`LICENSE`). See `CITATION.cff` and `.zenodo.json` for Zenodo archival metadata.


## Data Partition Integrity & Bootstrap Note

The dataset was split at the slide level during initial data preparation (48/6/6 slides). The original slide-to-FoV mapping records were later lost due to a hardware failure, so the slide assignment of each FoV can no longer be reconstructed and no slide-level analysis is reported. Partition independence was instead verified with the two-stage duplicate screening in `audit_dataset.py` (MD5/SHA-256 exact hashing, then 64-bit dHash ≤ 8 confirmed with SSIM ≥ 0.85), which found 0 overlapping FoVs.

The paired 95% confidence intervals in Table 11 come from a FoV-level paired bootstrap over the 144 test FoVs (10,000 resamples, `paired_bootstrap.py`). Table 14 reports counting accuracy stratified by bacilli density per FoV.
