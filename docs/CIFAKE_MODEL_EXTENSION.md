# CIFAKE-only model extension - exploratory validation results

CIFAKE, its pinned source revision, and the existing cleaned split remain unchanged. ResNet18 and EfficientNet-B0 use frozen ImageNet features and architecture-specific binary heads. This first extension isolates extra frozen-feature baselines; it does not add augmentation or backbone fine-tuning.

Training uses original images only, Adam 0.001, batch 128, at most 15 epochs and patience 3. Lowest original-image validation loss selects each checkpoint. Primary comparison uses seed 42 for every model. The two added models also run seeds 43/44 to describe their head-training variability; old models remain single-seed references.

| Model | Seed | Clean validation accuracy | Clean macro F1 | Mean macro F1 across 7 conditions | Worst FAKE recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| cnn | 42 | 94.88% | 0.9487 | 0.8238 | 27.68% |
| mobilenet | 42 | 95.46% | 0.9546 | 0.8542 | 36.51% |
| resnet18 | 42 | 89.47% | 0.8947 | 0.8026 | 33.11% |
| resnet18 | 43 | 89.46% | 0.8946 | 0.8044 | 34.60% |
| resnet18 | 44 | 89.40% | 0.8939 | 0.8049 | 34.75% |
| efficientnet_b0 | 42 | 91.54% | 0.9154 | 0.8547 | 68.07% |
| efficientnet_b0 | 43 | 91.69% | 0.9168 | 0.8513 | 62.38% |
| efficientnet_b0 | 44 | 91.70% | 0.9169 | 0.8546 | 67.23% |

`condition_metrics.csv` reports every original/JPEG/blur condition. No conditions are excluded from the development summary. `new_model_seed_variability.csv` reports sample standard deviations across new-model seeds. Those are training-seed variation, not confidence intervals for the four-model comparison. The average macro F1 is an explicitly chosen development score, not a deployment performance estimate.

The original test has already been examined in the completed study. This extension loads only the original training partition and evaluates cleaned validation rows; it makes no new independent held-out claim. Original checkpoints, protocol, test predictions/metrics and final PDF were verified unchanged. Different heads, pretraining and preprocessing mean this compares pipelines rather than architecture alone. Higher validation scores do not establish a universally best detector.

## Exploratory paired uncertainty analysis

Image rows are resampled jointly across all seven conditions and both models in each comparison. There are 10,000 paired bootstrap draws, seed 42. Differences below are raw macro-F1 units for the equally weighted seven-condition average, new model minus MobileNet, primary seed 42. Intervals describe image-sampling uncertainty conditional on these trained models. They exclude model-selection and training uncertainty. This post-hoc validation analysis is exploratory; validation was also used to select checkpoints.

| Model minus MobileNet | Difference | 95% percentile interval | Bonferroni interval for 2 comparisons |
| --- | ---: | --- | --- |
| resnet18 | -0.05159 | [-0.05669, -0.04649] | [-0.05755, -0.04575] |
| efficientnet_b0 | +0.00053 | [-0.00394, +0.00504] | [-0.00456, +0.00571] |

Highest clean validation accuracy: mobilenet. The resnet18 95% difference interval excludes zero, conditional on the selected models and validation rows. The efficientnet_b0 95% difference interval includes zero; there is no clear difference on this score. 

Worst-condition FAKE recall for primary seed 42: mobilenet 36.51%; resnet18 33.11%; efficientnet_b0 68.07%.

resnet18: 3 classifier seeds, mean seven-condition macro F1 0.80397, sample SD 0.00120. efficientnet_b0: 3 classifier seeds, mean seven-condition macro F1 0.85354, sample SD 0.00195. Backbone weights remain identical across classifier seeds; this describes head-training variation, rather than a matched multi-seed comparison with the original models.

Potential next work is a separately documented augmentation or partial-fine-tuning experiment on the same CIFAKE training/validation rows. Any further development remains exploratory because the original held-out test has already been inspected.

Pretrained model definitions and preprocessing: [Torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [Torchvision EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html).

Saved primary-seed checkpoints reproduced every original-image validation prediction through full image preprocessing and inference (9,766 rows per model). All six automated tests passed, including a bootstrap comparison against explicit sklearn resampling.

Local run artifacts: `results/model_extension/20261127_020036_811761`. Summary tables are exported under `results/summary/extended_model_*.csv`.
