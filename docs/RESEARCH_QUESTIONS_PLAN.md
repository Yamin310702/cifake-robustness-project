# Two research questions: fixed validation completion protocol

RQ1: Which of SmallCNN, MobileNetV3-Small, ResNet18, EfficientNet-B0 and the original custom RGB–frequency CNN performs better under clean and degraded conditions?

RQ2: Can the same custom CNN become more robust through Gaussian-blur training, with or without feature/prediction consistency?

This run completes missing inference and consolidates existing predictions. It does not retrain models. RQ1 uses the five original clean-trained pipelines, and RQ2 uses the original custom CNN, Gaussian CE, and Gaussian CE + consistency. Existing custom experiments already contain all three training regimes and seeds 42/43/44. Motion/defocus/JPEG are evaluation conditions; training with all corruption types is not part of this experiment.

## Locked inputs and conditions

- Pinned CIFAKE mirror and existing cleaned indices: train 88,936, validation 9,766; same validation rows/order for all models.
- Primary model comparison: seed 42, chosen before this completion run. Additional seeds 43/44 describe available classifier/custom training variation; SmallCNN and MobileNet remain single-seed references.
- Reuse checkpoint files and prediction archives only after source, split, label/order and SHA-256 verification. Audit reused predictions by running the full clean partition and a fixed balanced 32-image probe for every other cached condition. On any probe mismatch, rerun that full model/condition and record the discrepancy.
- Conditions: clean; JPEG qualities 90/70/50; Gaussian radii 0.5/1/1.5; motion lengths 3/5/7 × angles 0/45/90; defocus disk radii 1/2/3; blur → JPEG 70/50 for Gaussian three radii, motion length 5 three angles, and defocus three radii. Total: 37 conditions.
- Identical native 32×32 degraded pixels for all pipelines; preserve each checkpoint's own preprocessing. Recompute frequency inputs from final degraded pixels. Operators match the prior documented synthetic evaluation.

## Outcomes and uncertainty

Report condition accuracy, macro-F1, FAKE/REAL recall, predicted REAL fraction, and clean-to-corrupt error transitions. Summarize clean plus seven degradation groups (JPEG, Gaussian, motion, defocus, Gaussian→JPEG, motion→JPEG, defocus→JPEG). A separate balanced degraded score gives each of the seven groups equal weight, so the nine motion settings do not dominate.

For primary seed 42, ordinary paired image bootstrap, 10,000 joint resamples, bootstrap seed 42, gives accuracy and macro-F1 difference intervals. The same image draws apply to all models and conditions; first calculate each condition's metric, then average within families. RQ1: all ten pairwise model contrasts × nine summaries = 90 contrasts per metric. RQ2: all three pairwise regime contrasts × nine summaries = 27 contrasts per metric. Report unadjusted 95% and Bonferroni-adjusted percentile intervals separately for each RQ and metric. These are exploratory intervals conditional on selected checkpoints and validation rows; selection and seed uncertainty are not covered.

## Interpretation

Compare complete saved pipelines, not an isolated architecture effect: transfer models have ImageNet pretraining, frozen features and larger input transforms; the custom CNN is trained from scratch. RQ2 is the stronger matched comparison, with shared sources, paired augmentation and training controls documented in BLUR_ADAPTATION_PLAN.md. Do not call the highest descriptive score a universal or statistically established winner. Validation was repeatedly used for development, the original test was examined earlier, and this run must not load or evaluate test images. Preserve previous checkpoints, reports, test outputs, protocols and source result archives.

## Reproduce

```sh
python src/22_research_questions_validation.py
python src/23_analyze_research_questions.py
```

Use the saved `latest_run.json` under `results/research_questions/` or pass `--run` to the analysis script. Raw local runs are ignored by Git; compact summaries and figures are exported separately.
