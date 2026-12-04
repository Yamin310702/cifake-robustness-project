# Two research questions — completed validation experiments

## မြန်မာလို အကျဉ်းချုပ်

RQ1 မှာ မူလ clean images နဲ့ လေ့ကျင့်ထားတဲ့ model ငါးမျိုးကို နှိုင်းယှဉ်ပါတယ်။ RQ2 မှာ custom CNN တစ်ခုတည်းကို မူလ training၊ Gaussian blur training၊ blur + consistency training သုံးမျိုးနဲ့ နှိုင်းယှဉ်ပါတယ်။ Motion blur၊ defocus blur နဲ့ JPEG က ဒီ experiment မှာ evaluation အတွက် ဖြစ်ပါတယ်။

Clean accuracy နဲ့ degraded accuracy ကို သီးခြားကြည့်ရပါမယ်။ Balanced degraded score က degradation အုပ်စု ခုနစ်ခုကို အလေးချိန်တူပေးထားတဲ့ ပျမ်းမျှဖြစ်ပြီး လက်တွေ့အသုံးပြုမှု accuracy ကို အာမခံတာ မဟုတ်ပါဘူး။ အောက်ပါရလဒ်တွေက validation ပေါ်က exploratory results ဖြစ်ပါတယ်။

Same 9,766 cleaned CIFAKE validation rows, 37 conditions, 17 saved checkpoints, 629 model/seed/condition rows. Primary comparisons use seed 42. No retraining or new test evaluation.

## RQ1: Which saved pipeline performs better?

| Condition group | SmallCNN | MobileNetV3-Small | ResNet18 | EfficientNet-B0 | Custom original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 94.88% | 95.46% | 89.47% | 91.54% | 95.59% |
| JPEG | 93.99% | 94.44% | 88.27% | 90.05% | 94.65% |
| Gaussian | 69.86% | 74.85% | 71.47% | 79.14% | 65.72% |
| Motion | 71.65% | 75.62% | 72.55% | 80.65% | 69.89% |
| Defocus | 65.72% | 70.84% | 68.69% | 76.15% | 59.84% |
| Gaussian → JPEG | 68.11% | 71.18% | 67.14% | 75.04% | 64.91% |
| Motion → JPEG | 69.51% | 68.90% | 66.01% | 75.91% | 68.77% |
| Defocus → JPEG | 64.45% | 67.08% | 64.48% | 72.45% | 60.27% |
| Balanced degraded | 71.90% | 74.70% | 71.23% | 78.49% | 69.15% |

Macro-F1:

| Condition group | SmallCNN | MobileNetV3-Small | ResNet18 | EfficientNet-B0 | Custom original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.9487 | 0.9546 | 0.8947 | 0.9154 | 0.9558 |
| JPEG | 0.9399 | 0.9444 | 0.8825 | 0.9001 | 0.9465 |
| Gaussian | 0.6662 | 0.7306 | 0.6920 | 0.7892 | 0.5979 |
| Motion | 0.6806 | 0.7344 | 0.7037 | 0.8041 | 0.6523 |
| Defocus | 0.6146 | 0.6904 | 0.6630 | 0.7589 | 0.5206 |
| Gaussian → JPEG | 0.6423 | 0.6817 | 0.6295 | 0.7414 | 0.5931 |
| Motion → JPEG | 0.6497 | 0.6495 | 0.6051 | 0.7465 | 0.6355 |
| Defocus → JPEG | 0.5948 | 0.6382 | 0.5989 | 0.7156 | 0.5300 |
| Balanced degraded | 0.6840 | 0.7242 | 0.6821 | 0.7794 | 0.6394 |

Descriptive leaders (primary-seed macro-F1; not universal winner claims):

- Clean: Custom original (0.9558); runner-up MobileNetV3-Small (0.9546).
- JPEG: Custom original (0.9465); runner-up MobileNetV3-Small (0.9444).
- Gaussian: EfficientNet-B0 (0.7892); runner-up MobileNetV3-Small (0.7306).
- Motion: EfficientNet-B0 (0.8041); runner-up MobileNetV3-Small (0.7344).
- Defocus: EfficientNet-B0 (0.7589); runner-up MobileNetV3-Small (0.6904).
- Gaussian → JPEG: EfficientNet-B0 (0.7414); runner-up MobileNetV3-Small (0.6817).
- Motion → JPEG: EfficientNet-B0 (0.7465); runner-up SmallCNN (0.6497).
- Defocus → JPEG: EfficientNet-B0 (0.7156); runner-up MobileNetV3-Small (0.6382).
- Balanced degraded: EfficientNet-B0 (0.7794); runner-up MobileNetV3-Small (0.7242).

Balanced-degraded macro-F1, each original pipeline minus MobileNet:

| Pipeline | Difference | 95% interval | Adjusted interval |
| --- | ---: | --- | --- |
| SmallCNN | -0.0402 | [-0.0462, -0.0342] | [-0.0501, -0.0295] |
| ResNet18 | -0.0421 | [-0.0476, -0.0366] | [-0.0518, -0.0321] |
| EfficientNet-B0 | +0.0552 | [+0.0500, +0.0603] | [+0.0460, +0.0645] |
| Custom original | -0.0847 | [-0.0906, -0.0791] | [-0.0953, -0.0748] |

## RQ2: Can we improve the custom CNN?

| Condition group | Custom original | Custom Gaussian CE | Custom Gaussian + consistency |
| --- | ---: | ---: | ---: |
| Clean | 95.59% | 95.21% | 94.95% |
| JPEG | 94.65% | 94.57% | 94.50% |
| Gaussian | 65.72% | 89.84% | 91.13% |
| Motion | 69.89% | 87.69% | 87.90% |
| Defocus | 59.84% | 88.31% | 89.77% |
| Gaussian → JPEG | 64.91% | 87.77% | 88.79% |
| Motion → JPEG | 68.77% | 87.62% | 87.55% |
| Defocus → JPEG | 60.27% | 87.16% | 88.33% |
| Balanced degraded | 69.15% | 89.00% | 89.71% |

Macro-F1:

| Condition group | Custom original | Custom Gaussian CE | Custom Gaussian + consistency |
| --- | ---: | ---: | ---: |
| Clean | 0.9558 | 0.9521 | 0.9495 |
| JPEG | 0.9465 | 0.9457 | 0.9450 |
| Gaussian | 0.5979 | 0.8982 | 0.9112 |
| Motion | 0.6523 | 0.8756 | 0.8774 |
| Defocus | 0.5206 | 0.8827 | 0.8974 |
| Gaussian → JPEG | 0.5931 | 0.8766 | 0.8871 |
| Motion → JPEG | 0.6355 | 0.8751 | 0.8742 |
| Defocus → JPEG | 0.5300 | 0.8705 | 0.8824 |
| Balanced degraded | 0.6394 | 0.8892 | 0.8964 |

Consistency minus Gaussian CE, primary-seed macro-F1:

| Group | Difference | 95% interval | Adjusted interval |
| --- | ---: | --- | --- |
| Clean | -0.0026 | [-0.0052, +0.0001] | [-0.0067, +0.0015] |
| JPEG | -0.0008 | [-0.0031, +0.0015] | [-0.0045, +0.0027] |
| Gaussian | +0.0131 | [+0.0105, +0.0157] | [+0.0089, +0.0171] |
| Motion | +0.0018 | [+0.0001, +0.0036] | [-0.0008, +0.0045] |
| Defocus | +0.0147 | [+0.0121, +0.0174] | [+0.0104, +0.0188] |
| Gaussian → JPEG | +0.0105 | [+0.0084, +0.0126] | [+0.0073, +0.0137] |
| Motion → JPEG | -0.0009 | [-0.0029, +0.0011] | [-0.0040, +0.0022] |
| Defocus → JPEG | +0.0119 | [+0.0095, +0.0142] | [+0.0083, +0.0158] |
| Balanced degraded | +0.0072 | [+0.0057, +0.0087] | [+0.0049, +0.0095] |

## Training and interpretation

| Pipeline | Initialization | Max epochs | Selected epoch (seed 42) | Learning rate |
| --- | --- | ---: | ---: | ---: |
| SmallCNN | random; all weights trained | 15 | 8 | 0.001 |
| MobileNetV3-Small | ImageNet; frozen backbone | 15 | 5 | 0.001 |
| ResNet18 | ImageNet; frozen backbone | 15 | 12 | 0.001 |
| EfficientNet-B0 | ImageNet; frozen backbone | 15 | 6 | 0.001 |
| Custom original | random; all weights trained | 30 | 11 | 0.001 |
| Custom Gaussian CE | matched source checkpoint | 15 | 5 | 0.0001 |
| Custom Gaussian + consistency | matched source checkpoint | 15 | 11 | 0.0001 |

RQ1 compares clean-trained saved pipelines: SmallCNN and custom CNN trained from scratch; MobileNet/ResNet18/EfficientNet-B0 use frozen ImageNet features and trained classification heads. Their preprocessing, architectures and training budgets differ, so these results do not isolate architecture alone. No new architecture training is required for this inference completion.

RQ2 reuses completed matched adaptation: same custom architecture/source checkpoint per seed, all weights trainable, Adam 0.0001, batch 128 clean/blur pairs, at most 15 epochs, patience 5. Gaussian radii are sampled from 0.2–1.5; consistency adds 0.1 cosine feature distance and 0.1 symmetric KL. Both blur strategies share paired randomness. Validation loss selection balances clean/Gaussian conditions with at most 1 percentage point clean-accuracy drop; epoch 0 is eligible. A matched clean-continuation control was already run and retained epoch 0 for all three seeds; see the original adaptation report. Training with motion/defocus/JPEG or all corruptions together remains a separate future experiment.

Selected epochs and stopping times differ between regimes. RQ2 therefore compares complete training/selection strategies and does not isolate a loss-term effect at identical epoch counts. ResNet/EfficientNet seed variation concerns frozen-backbone classifier heads, whereas custom-model seeds also vary the source network training.

Each group averages its conditions. Balanced degraded gives each of seven degradation groups equal weight and excludes clean. Gaussian blur strength uses Pillow radius, motion uses synthetic line kernels, and defocus uses synthetic disk kernels; equal numerical strengths are not matched perceptual severities. Motion-only averages nine settings, while motion→JPEG uses only length 5, so compare compound to its matched blur controls in the separate compound report.

All pairwise contrasts are saved, not only favorable ones. Paired image bootstrap uses 10,000 joint resamples with seed 42. Bonferroni intervals adjust 90 RQ1 or 27 RQ2 contrasts separately per metric. These multiplicity families are broader than earlier phase reports, so adjusted intervals can differ. Confidence intervals condition on the fixed selected models and validation images and do not capture checkpoint selection, seed variability or dataset shift. Available three-seed means/sample SDs are reported separately; SmallCNN and MobileNet are single-seed references.

CSV accuracy differences and interval bounds are raw proportions (multiply by 100 for percentage points); macro-F1 differences use the raw 0–1 scale. Very stringent Bonferroni tail quantiles have limited Monte Carlo precision with 10,000 resamples.

These are exploratory development results on previously used validation data. No new held-out evidence or real-camera robustness is claimed. CIFAKE mirror provenance and near-duplicates remain limitations. Original test artifacts, reports, source archives and all checkpoints were verified unchanged. Cached inference is distinguished from fresh missing-condition evaluation; all cached clean predictions are checked on the full partition, other cached conditions on 32 balanced rows, with full rerun after drift.

Evaluation recovery: interrupted GPU work resumed from saved prediction arrays. Initial inference batch size 128; final resumed batch size 128, device mps. Completed audited conditions were retained; full clean prediction equality remained required. Original and resumed evaluation code snapshots are kept in the run.

For the final ResNet/EfficientNet inference path, frozen features are extracted on MPS and the small unchanged FP32 heads are evaluated on CPU. Full clean predictions for all three classifier seeds reproduce the original archives exactly; earlier GPU predictions are retained where already audited.

Intermediate attempts also used batch size 64. Retained earlier predictions and the final batch-128 path are distinguished in the recovery trace (`recovery_history.json`, `recovery_logs/`) and prediction provenance archive. Device/version-dependent bitwise equality is not assumed for arbitrary future reruns.

Run: `results/research_questions/20261203_182609_187999`. Protocol: [RESEARCH_QUESTIONS_PLAN.md](RESEARCH_QUESTIONS_PLAN.md).

![RQ1 comparison](../results/figures/research_questions_rq1.png)

![RQ2 comparison](../results/figures/research_questions_rq2.png)
