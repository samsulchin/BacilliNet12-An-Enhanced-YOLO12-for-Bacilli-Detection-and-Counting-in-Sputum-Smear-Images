# Release Manifests & Reproducibility Artifacts

This folder stores the archival artifacts linking the evaluated checkpoints and the exact data partition to the metrics reported in the manuscript (Tables 1–15).

## Data partition (Table 1)

Written by `build_split_manifest.py` from the raw dataset (`DATASET_FIX`):

- `train_list.csv`, `val_list.csv`, `test_list.csv`: one row per image with the image and label file names, ground-truth bacilli count, class ids, image size in bytes, and SHA-256 of the image and of its label file.
- `subset_image_lists.csv`: the three lists in one file (1,438 images, 11,447 annotations).
- `split_summary.csv`: images and annotations per subset, checked against Table 1 (`matches_table1`).
- `SHA256SUMS.txt`: checksums of every image and label file. To verify a copy of the dataset, run `sha256sum -c /path/to/manifests/SHA256SUMS.txt` from inside `DATASET_FIX`.

```bash
python build_split_manifest.py --data-root /path/to/DATASET_FIX --out-dir manifests
```

## Checkpoints

- `checkpoint_metadata_manifest.csv`: SHA-256 checksums, embedded YAML names, P3 fusion block structure, training arguments, and linked test metrics for the four released checkpoints in `weights/`.

## Per-image test results (144 test FoVs)

Not yet included in this version; they will be added in a later release. Written by `export_reviewer_artifacts.py` from the preprocessed dataset (`DATASET_FULL_BOOST`) and the four released checkpoints:

- `test_per_image_counts.csv`: per test FoV, the image SHA-256, ground-truth count and, for S6, S12, S18 and S24 at their validation-frozen thresholds, the predicted count, signed error `e_i`, `|e_i|`, TP, FP and FN.
- `test_per_image_predictions.csv`: every predicted box (`x1, y1, x2, y2` in pixels, confidence, best IoU with a ground-truth box, TP flag).
- `test_summary_verification.csv`: totals per model next to the values in Table 13, with a `matches_table13` flag.
- `table14_density_stratified_counting.csv`: S6 and S24 counting accuracy by bacilli density (Table 14).

```bash
python export_reviewer_artifacts.py --dataset /path/to/DATASET_FULL_BOOST \
    --raw-dataset /path/to/DATASET_FIX --weights-dir weights --out-dir manifests --device 0
```
