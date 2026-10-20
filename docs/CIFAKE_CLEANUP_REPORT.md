# CIFAKE cleanup — verified results

The supplied cleanup rules were reproduced against all 120,000 decoded source
images. The resulting counts match the review exactly.

| Split | Before | After | FAKE | REAL |
| --- | ---: | ---: | ---: | ---: |
| Training | 90,000 | 88,936 | 43,936 | 45,000 |
| Validation | 10,000 | 9,766 | 4,766 | 5,000 |
| Test | 20,000 | 20,000 | 10,000 | 10,000 |

## What changed

- Training: excluded 338 rows matching test content, then 726 internal repeats.
- Validation: excluded 40 rows matching test, 185 matching retained training,
  then 9 internal repeats.
- Kept the first eligible occurrence in the original saved index order.
- Preserved all original test indices and their order.
- Saved a new archive; the original archive checksum is unchanged.

## Verification

- Zero shared exact pixel hashes for every pair of cleaned splits.
- Zero internal exact repeats in training and validation.
- Original test retains its 38 extra repeated rows by design.
- Every retained training/validation index belongs to its original prepared split.
- No conflicting labels for identical image pixels.
- Saved arrays were reopened and compared to the verified arrays.
- Source revision, original archive checksum, clean archive checksum, and
  exclusions are recorded for reproducibility.

## Files and usage

- `data/split_indices_clean.npz`: use for both CNN and MobileNet.
- `src/06_clean_splits.py`: reproduce the cleanup.
- `results/cleanup_summary.json`: policy, counts, and verification results.
- `results/cleanup_removed_rows.json`: excluded row indices, hashes, and reasons.
- `results/logs/06_clean_splits.log`: execution output.

Train and validation indices address the original Hugging Face `train` partition;
test indices address the original `test` partition. No source images were deleted.

The cleaned training and validation sets have a small class imbalance. Report
per-class metrics and use identical cleaned indices for both models. The check
covers exact pixel duplicates only; near-duplicates and correspondence with the
original Kaggle release remain unverified. No model has been trained and no
performance measurements are available.
