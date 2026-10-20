# Final held-out test protocol — version 1.0

Status: finalized before any held-out test evaluation.

1. Use the two locked checkpoints and pinned dataset revision in the companion JSON. Verify their hashes.
2. Evaluate all original 20,000 test rows in order. Do not retrain or tune thresholds.
3. Evaluate original, JPEG qualities 90/70/50 (4:2:0), and Gaussian blur radii 0.5/1.0/1.5. Apply each independently at native 32×32 resolution before the saved model preprocessing.
4. Report accuracy differences (MobileNet − CNN) for all seven conditions, plus accuracy, macro F1, FAKE/REAL recall, confusion matrices, class prediction shares and degradation drops.
5. Use 20,000 paired bootstrap replicates (seed 42), resampling original-image exact-content hash clusters for the full test set to account for duplicates. Keep all rows from each selected cluster, with multiplicity; use the replicate's row total as denominator. Use the same draw for both models/all conditions.
6. Report pointwise 95% percentile CIs and Bonferroni intervals across the seven primary accuracy comparisons.
7. Also report a unique-original-image sensitivity analysis: keep the lowest test index per RGB SHA-256 hash. Expect 19,962 unique images; flag discrepancies. Resample unique images in pairs for its CIs.
8. Verify models, split, and checkpoint files unchanged; save predictions, source snapshots, codec/software versions, tables and plots.
9. Do not revise settings after observing test performance. Declare any later analysis exploratory.

Complete executable specifications and exact identities are in [`protocols/final_test_protocol.json`](../protocols/final_test_protocol.json). This protocol was informed by validation data. It does not claim mirror equivalence with the original release, near-duplicate independence, or reproducibility across training seeds.

JSON SHA-256: `3c6f721c4b86d749c75ad7d3279e7cd051345dc5ee065ff2865b2d97475f6be9`.

This repository copy uses relative checkpoint paths. Experimental settings and checkpoint hashes match the original locked protocol; its original SHA-256 is recorded in the portable JSON.
