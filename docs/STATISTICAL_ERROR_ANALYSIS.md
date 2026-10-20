# Step 5 — validation statistical and error analysis

Same 9,766 validation images; 10,000 paired image bootstrap replicates, seed 42. Positive differences favor MobileNet. Intervals below are pointwise 95% percentile intervals.

| Condition | MobileNet − CNN accuracy (pp) | 95% CI (pp) |
| --- | ---: | --- |
| original | +0.58 | [+0.06, +1.12] |
| jpeg_q90 | +0.53 | [+0.01, +1.05] |
| jpeg_q70 | +0.50 | [-0.02, +1.02] |
| jpeg_q50 | +0.33 | [-0.34, +1.01] |
| blur_r0.5 | +12.72 | [+11.92, +13.53] |
| blur_r1.0 | +3.77 | [+2.96, +4.59] |
| blur_r1.5 | -1.51 | [-2.53, -0.50] |

Resampling selects an image row together with both model predictions for every condition. This preserves pairing and cross-condition dependence. `accuracy_difference_intervals.csv` also includes Bonferroni-adjusted interval bounds for seven comparisons. These bootstrap intervals are approximate; validation helped select checkpoints and protocol, so these results are exploratory and conditional on the fitted models. They do not capture training-seed uncertainty or remove model-selection bias.

## Class recall and prediction proportions

Recall means the fraction of actual images of that class classified correctly. A high predicted-REAL share is an output tendency on this dataset, not a general fairness claim.

| Condition | Model | FAKE recall | REAL recall | Predicted REAL |
| --- | --- | ---: | ---: | ---: |
| original | cnn | 93.92% | 95.80% | 52.02% |
| original | mobilenet | 96.06% | 94.90% | 50.51% |
| jpeg_q90 | cnn | 93.71% | 95.64% | 52.04% |
| jpeg_q90 | mobilenet | 95.38% | 95.08% | 50.93% |
| jpeg_q70 | cnn | 96.27% | 93.68% | 49.78% |
| jpeg_q70 | mobilenet | 96.20% | 94.72% | 50.35% |
| jpeg_q50 | cnn | 96.41% | 88.44% | 47.03% |
| jpeg_q50 | mobilenet | 90.89% | 94.34% | 52.74% |
| blur_r0.5 | cnn | 57.30% | 99.34% | 71.70% |
| blur_r0.5 | mobilenet | 84.24% | 98.50% | 58.12% |
| blur_r1.0 | cnn | 27.68% | 98.52% | 85.74% |
| blur_r1.0 | mobilenet | 36.51% | 97.46% | 80.88% |
| blur_r1.5 | cnn | 39.59% | 92.74% | 76.96% |
| blur_r1.5 | mobilenet | 45.34% | 84.32% | 69.84% |

Actual REAL prevalence is 51.20% (5,000 of 9,766). At blur radius 1.0, both models strongly favor REAL predictions, losing FAKE recall while retaining high REAL recall. At radius 1.5 this tendency weakens but remains; MobileNet loses more REAL recall than CNN. This explains why relative overall accuracy and FAKE recall need not rank the models identically.

## Which images become wrong?

A newly wrong image was correct on the original and incorrect under that condition. Recovered errors are counted separately; newly wrong counts are not net accuracy loss. The same image can appear in several conditions, so counts should not be summed as unique images.

| Condition | Model | New FAKE errors | New REAL errors | All newly wrong | Recovered errors |
| --- | --- | ---: | ---: | ---: | ---: |
| jpeg_q90 | cnn | 29 | 25 | 54 | 36 |
| jpeg_q90 | mobilenet | 51 | 19 | 70 | 47 |
| jpeg_q70 | cnn | 1 | 107 | 108 | 114 |
| jpeg_q70 | mobilenet | 31 | 46 | 77 | 75 |
| jpeg_q50 | cnn | 45 | 387 | 432 | 183 |
| jpeg_q50 | mobilenet | 295 | 141 | 436 | 162 |
| blur_r0.5 | cnn | 1745 | 2 | 1747 | 179 |
| blur_r0.5 | mobilenet | 564 | 4 | 568 | 185 |
| blur_r1.0 | cnn | 3162 | 41 | 3203 | 182 |
| blur_r1.0 | mobilenet | 2858 | 79 | 2937 | 227 |
| blur_r1.5 | cnn | 2623 | 307 | 2930 | 188 |
| blur_r1.5 | mobilenet | 2479 | 684 | 3163 | 217 |

`newly_incorrect_images.csv` lists every affected original training-partition row index, true class, clean prediction, degraded prediction, model and condition. `changed_predictions.csv` also includes recoveries. `per_image_error_profiles.csv` records how many settings break each image, and `shared_new_errors.csv` compares model overlap. Seeded illustrations sample one newly wrong case per class/model at JPEG 50 and blur 1.5; they are examples, not evidence of causal visual features.

## Finalized held-out test protocol

`final_test_protocol.json` fixes both checkpoint hashes, source/split identity, all seven conditions, preprocessing, argmax decision rule, metrics, and no-retraining/no-tuning policy. The primary test uses all original 20,000 rows; unique-image metrics are a prespecified sensitivity analysis. Because the original test has 38 repeated rows, test confidence intervals will resample original-image hash clusters in pairs, with 20,000 bootstrap replicates and seven-comparison adjusted intervals. This differs from the validation row bootstrap because cleaned validation has no exact repeats.

Protocol SHA-256: `3c6f721c4b86d749c75ad7d3279e7cd051345dc5ee065ff2865b2d97475f6be9`.

No test images were read or evaluated. No model was trained or altered. Provenance, near-duplicates, and single-seed limitations must accompany final results.

Method references: [SciPy paired bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), [scikit-learn recall](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html).

Repository protocol: [`protocols/final_test_protocol.json`](../protocols/final_test_protocol.json). Its path-only portable export records the original protocol hash. Full row-level prediction archives and image galleries remain in local run directories and are not included in this compact export.
