# Project proposal

## Title

Evaluating the Robustness of AI-Generated Image Detection Using CNNs and Transfer Learning

## Research question

Do a small CNN and an ImageNet-pretrained MobileNetV3-Small maintain REAL/FAKE classification performance when input images are JPEG-compressed or Gaussian-blurred?

## Objectives

1. Prepare a reproducible, exact-duplicate-controlled CIFAKE dataset split.
2. Train a CNN baseline and a frozen-feature MobileNetV3-Small classifier using the same sample identities.
3. Evaluate both saved checkpoints under a fixed, limited corruption grid without retraining.
4. Quantify paired accuracy differences, class recall, newly introduced errors, and shifts in predicted class proportions.
5. Finalize an evaluation protocol before accessing held-out test performance.

## Dataset and split

The pinned community CIFAKE mirror contains 120,000 RGB images at 32×32 resolution, with FAKE=0 and REAL=1. The initial training/validation split used stratification and seed 42. Exact RGB-pixel SHA-256 inspection found duplicate content crossing partitions.

Cleanup preserved all 20,000 original test rows, excluded matching training/validation content, prioritized training over validation for shared images, and removed remaining internal training/validation repeats. The cleaned split contains 88,936 training and 9,766 validation rows. Both models use the identical saved index archive.

The mirror is pinned to revision `6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31`. Its correspondence with the original dataset release remains unverified. Near-duplicates have not been checked.

## Method

The baseline has three convolution blocks and a binary classifier. MobileNetV3-Small uses ImageNet pretrained features with a trainable binary classifier; its feature extractor and BatchNorm statistics remain frozen. Each model uses its documented preprocessing. Both use seed 42, Adam learning rate 0.001, batch size 128, up to 15 epochs, and early stopping based on validation loss with patience 3.

Saved checkpoints are evaluated on the same validation images under original inputs, JPEG quality 90/70/50 (4:2:0 subsampling), and Gaussian blur radius 0.5/1.0/1.5 native pixels. Conditions are applied independently before model preprocessing. No corruption-specific retraining or threshold tuning occurs.

Metrics include accuracy, macro F1, FAKE/REAL recall, confusion matrices, class prediction proportions, and paired changes from correct to incorrect or incorrect to correct. Paired bootstrap intervals quantify validation-image sampling uncertainty for the fitted models; adjusted intervals account for the seven accuracy comparisons.

## Completed validation findings

| Condition | CNN accuracy | MobileNet accuracy |
| --- | ---: | ---: |
| Original | 94.88% | 95.46% |
| JPEG quality 50 | 92.33% | 92.66% |
| Blur radius 0.5 | 78.82% | 91.54% |
| Blur radius 1.0 | 63.95% | 67.71% |
| Blur radius 1.5 | 66.80% | 65.30% |

Both models were more affected by blur than by the tested JPEG settings. Blur shifted predictions toward REAL and substantially reduced FAKE recall. MobileNet retained higher accuracy under mild/moderate blur, but the CNN had slightly higher accuracy at the strongest tested blur. Small original/JPEG differences are less conclusive after adjustment for seven comparisons.

These findings concern validation data already used for checkpoint selection. They are exploratory, not independent confirmation of generalization or evidence of causal visual features.

## Final test evaluation — not yet performed

The finalized protocol fixes both checkpoint hashes, the pinned source and cleaned indices, all seven conditions, preprocessing, metrics, and the no-tuning policy. The primary evaluation will preserve all original 20,000 test rows. Because those rows include 38 extra exact repeats, confidence intervals will use paired bootstrap resampling by original-image hash clusters. Unique-image test metrics will be a prespecified sensitivity analysis.

All conditions and class-specific results will be reported. No changes to weights, thresholds, corruption settings, or endpoints will be based on test performance. See [the finalized protocol](FINAL_TEST_PROTOCOL.md).

## Scope and limitations

The comparison is between complete model pipelines, including different preprocessing and pretraining. It uses one dataset mirror, one training seed, and a limited corruption grid. It does not establish universal detector robustness, training-seed stability, near-duplicate independence, or direct comparability with published CIFAKE benchmarks.

## Deliverables

Reproducible Python scripts, cleaned split indices, compact validation metrics, figures, statistical/error reports, a locked test protocol, and a later held-out test report. Model weights and dataset images are excluded from this compact repository.
