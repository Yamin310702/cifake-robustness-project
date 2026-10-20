# Validation robustness — JPEG and Gaussian blur

Both saved checkpoints evaluated on the same 9,766 cleaned validation images. No retraining, test access, threshold tuning, or checkpoint changes.

| Condition | CNN accuracy | MobileNet accuracy | CNN macro F1 | MobileNet macro F1 |
| --- | ---: | ---: | ---: | ---: |
| original | 94.88% | 95.46% | 0.9487 | 0.9546 |
| jpeg_q90 | 94.70% | 95.23% | 0.9469 | 0.9523 |
| jpeg_q70 | 94.94% | 95.44% | 0.9494 | 0.9544 |
| jpeg_q50 | 92.33% | 92.66% | 0.9233 | 0.9265 |
| blur_r0.5 | 78.82% | 91.54% | 0.7765 | 0.9147 |
| blur_r1.0 | 63.95% | 67.71% | 0.5825 | 0.6401 |
| blur_r1.5 | 66.80% | 65.30% | 0.6394 | 0.6369 |

Each degradation is independently applied to original 32×32 RGB pixels before the models' unchanged preprocessing. JPEG uses explicit 4:2:0 chroma subsampling with qualities 90, 70, 50. Pillow GaussianBlur uses radii 0.5, 1.0, 1.5 pixels. Corruptions are not combined. Lower JPEG quality and larger blur radius represent stronger settings within their respective families.

`metrics.csv` includes accuracy and macro-F1 drops in percentage points from each model's original result. `metrics.json` includes per-class metrics and confusion matrices. `paired_predictions.npz` stores the original validation row indices, labels, and predictions for every model/condition in identical order.

These are validation experiments, not final held-out test results. The degradation settings were fixed before this run; they remain provisional for a later test protocol. The models have different pretraining and preprocessing, so this compares complete pipelines rather than architecture alone. One dataset mirror, one training seed, and a limited corruption grid do not establish universal robustness or statistical significance. Near-duplicates and mirror provenance remain unverified.

Implementation references: [Pillow JPEG options](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#jpeg), [Pillow GaussianBlur](https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html#PIL.ImageFilter.GaussianBlur).

## Observations from this run

- Both pipelines retained roughly 95% accuracy under JPEG qualities 90 and 70. At quality 50, accuracy fell by 2.55 percentage points for CNN and 2.81 for MobileNet.
- Blur had a substantially larger effect: radius 0.5 reduced accuracy by 16.06 points for CNN and 3.92 for MobileNet.
- MobileNet performed better at blur radii 0.5 and 1.0, but CNN performed slightly better at radius 1.5 (66.80% vs 65.30%). Neither maintained original-image performance under strong blur.
- Performance was not strictly monotonic: CNN accuracy rose from radius 1.0 to 1.5, and JPEG quality 70 slightly improved CNN accuracy. Report the measured values without assuming every stronger setting must reduce accuracy.
- These observations describe this validation run; they do not establish statistical significance or identify which image features caused the errors.
