# Final held-out test evaluation

Executed 2026-11-23T17:12:16.821719+09:00 using the protocol finalized on 2026-10-19T15:23:22.426607+09:00. Protocol SHA-256: `3c6f721c4b86d749c75ad7d3279e7cd051345dc5ee065ff2865b2d97475f6be9`.

Both original locked checkpoints were evaluated without retraining, threshold adjustment, or setting changes. All 20,000 original test rows were retained.

| Condition | CNN accuracy | MobileNet accuracy | CNN macro F1 | MobileNet macro F1 |
| --- | ---: | ---: | ---: | ---: |
| original | 95.095% | 95.475% | 0.9509 | 0.9547 |
| jpeg_q90 | 94.925% | 95.405% | 0.9492 | 0.9540 |
| jpeg_q70 | 94.920% | 95.280% | 0.9492 | 0.9528 |
| jpeg_q50 | 92.510% | 92.805% | 0.9250 | 0.9280 |
| blur_r0.5 | 78.930% | 90.710% | 0.7798 | 0.9066 |
| blur_r1.0 | 62.975% | 66.600% | 0.5748 | 0.6314 |
| blur_r1.5 | 66.665% | 64.720% | 0.6409 | 0.6325 |

## Paired accuracy differences

Positive differences favor MobileNet. Pointwise intervals are 95%; adjusted intervals account for all seven primary comparisons via Bonferroni percentile bounds.

| Condition | MobileNet minus CNN (pp) | 95% CI | Adjusted CI |
| --- | ---: | --- | --- |
| original | +0.38 | [+0.00, +0.75] | [-0.14, +0.88] |
| jpeg_q90 | +0.48 | [+0.10, +0.85] | [-0.05, +0.98] |
| jpeg_q70 | +0.36 | [-0.02, +0.73] | [-0.15, +0.87] |
| jpeg_q50 | +0.29 | [-0.17, +0.76] | [-0.34, +0.92] |
| blur_r0.5 | +11.78 | [+11.21, +12.35] | [+10.99, +12.56] |
| blur_r1.0 | +3.62 | [+3.03, +4.22] | [+2.82, +4.42] |
| blur_r1.5 | -1.94 | [-2.66, -1.23] | [-2.91, -0.97] |

## Class recall

| Condition | Model | FAKE recall | REAL recall | Predicted REAL |
| --- | --- | ---: | ---: | ---: |
| original | cnn | 93.98% | 96.21% | 51.12% |
| original | mobilenet | 96.02% | 94.93% | 49.45% |
| jpeg_q90 | cnn | 93.83% | 96.02% | 51.09% |
| jpeg_q90 | mobilenet | 95.77% | 95.04% | 49.63% |
| jpeg_q70 | cnn | 96.10% | 93.74% | 48.82% |
| jpeg_q70 | mobilenet | 96.03% | 94.53% | 49.25% |
| jpeg_q50 | cnn | 96.74% | 88.28% | 45.77% |
| jpeg_q50 | mobilenet | 91.07% | 94.54% | 51.73% |
| blur_r0.5 | cnn | 58.21% | 99.65% | 70.72% |
| blur_r0.5 | mobilenet | 83.24% | 98.18% | 57.47% |
| blur_r1.0 | cnn | 27.03% | 98.92% | 85.95% |
| blur_r1.0 | mobilenet | 35.98% | 97.22% | 80.62% |
| blur_r1.5 | cnn | 39.90% | 93.43% | 76.77% |
| blur_r1.5 | mobilenet | 44.70% | 84.74% | 70.02% |

## Unique-image sensitivity

There are 19,962 unique original images and 38 extra repeated rows. Sensitivity metrics retain the lowest original test index per RGB SHA-256 hash. The largest full-vs-unique accuracy difference across both models and all conditions is 0.092 percentage points. All sensitivity metrics and intervals are saved alongside primary results.

Bootstrap: 20,000 shared draws, seed 42. Full-test replicates resample original-content hash clusters, retaining every member row with cluster multiplicity and using the resulting replicate row denominator. Unique-image replicates resample those unique originals. Group definitions precede degradation and are shared between both models and every condition. Percentile intervals are approximate sampling intervals conditional on these fitted models, not training-seed variability.

`metrics.json` includes per-class metrics, confusion matrices and paired correctness transitions. `paired_predictions.npz` contains all test indices, labels, content hashes, cluster membership, unique-image indices and model predictions. `verification.json` records preservation and protocol checks.

The pipelines differ in pretraining and preprocessing. Results are limited to this pinned CIFAKE mirror, single seed and fixed corruption grid. Near-duplicates and correspondence with the original Kaggle release remain unverified; no direct published-benchmark comparability or causal image-feature claim is made. Do not tune models or settings using these held-out results.

## Findings for the final project

- MobileNet has a small original-image accuracy advantage (0.380 percentage points), but its adjusted confidence interval includes zero. The same applies to all three JPEG comparisons.
- MobileNet has a larger advantage under blur radius 0.5 (+11.780 points) and 1.0 (+3.625 points); both adjusted intervals remain above zero.
- At radius 1.5, CNN performs better by 1.945 points; the adjusted MobileNet-minus-CNN interval remains below zero. There is no single model that wins under every condition.
- At blur radius 1.0, FAKE recall is 27.03% for CNN and 35.98% for MobileNet, while REAL recall stays above 97%. Predictions shift toward REAL, consistent with the validation findings.
- The full-vs-unique-image sensitivity check changes accuracy by at most 0.092 percentage points across the fixed grid.

The research evaluation is complete. Final written reporting and presentation preparation remain separate deliverables.

This repository report displays test accuracy to three decimal places because each correct test image represents 0.005 percentage points. Raw metrics retain full precision.
