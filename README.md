# CIFAKE robustness: RQ1 and RQ2

This repository contains **pre-proposal experiments and work directly supporting RQ1/RQ2**.
CIFAKE and the cleaned dataset split remain unchanged.

| Scope | Included work |
| --- | --- |
| Before the proposal | Dataset exploration/cleanup, SmallCNN and MobileNet training, original JPEG/Gaussian validation, paired statistical/error analysis, and the original planned test protocol |
| RQ1: Which saved pipeline performs better? | SmallCNN, MobileNetV3-Small, ResNet18, EfficientNet-B0, and the original custom RGB/frequency CNN |
| RQ2: Can the custom CNN become more robust? | Original training, Gaussian-blur CE, and Gaussian blur + consistency; the matched clean-continuation control is retained |
| Shared evaluation support | Clean/JPEG/Gaussian/motion/defocus/blur→JPEG conditions, common operators, source checkpoints' metadata, paired predictions and confidence intervals |

The separate November 23 held-out test execution/report/PDF/results and a superseded
post-proposal model-extension archive are excluded from the current Git tree.
Original local files are preserved. This is a normal scope-cleanup commit, not a
rewrite of historical Git commits. Model weights and downloaded images remain local.

## RQ1 — original clean-trained pipelines

Primary seed **42**, the same **9,766 validation images**, and **37 conditions**:

| Pipeline | Clean accuracy | Balanced degraded accuracy | Balanced degraded macro-F1 |
| --- | ---: | ---: | ---: |
| SmallCNN | 94.88% | 71.90% | 0.6840 |
| MobileNetV3-Small | 95.46% | 74.70% | 0.7242 |
| ResNet18 | 89.47% | 71.23% | 0.6821 |
| EfficientNet-B0 | 91.54% | 78.49% | 0.7794 |
| Custom RGB/frequency CNN | 95.59% | 69.15% | 0.6394 |

The custom model has the highest descriptive clean accuracy; EfficientNet-B0
has the highest balanced degraded score among these original pipelines.
Pretraining, frozen features, input preprocessing and training budgets differ,
so this is a pipeline comparison rather than an isolated architecture effect.
Custom-model source training and the RGB-only construction control are retained
as supporting RQ1 material; the RGB-only control is not a sixth headline model.

## RQ2 — custom-CNN training strategies

| Training | Clean accuracy | Balanced degraded accuracy | Balanced degraded macro-F1 |
| --- | ---: | ---: | ---: |
| Original | 95.59% | 69.15% | 0.6394 |
| Gaussian blur CE | 95.21% | 89.00% | 0.8892 |
| Gaussian blur CE + consistency | 94.95% | 89.71% | 0.8964 |

Gaussian-blur training improves the tested robustness substantially, with a
small clean-accuracy trade-off. Consistency improves the average score but
is not better under every condition. The matched clean-continuation control
retained the source checkpoint for all three seeds; it is part of the RQ2 ablation.
Only Gaussian blur was used for adaptation training. Motion blur, defocus blur,
JPEG and blur→JPEG are evaluation conditions.

Balanced degraded scores give each of seven degradation families equal weight
and exclude clean images. The 37 conditions include JPEG qualities 90/70/50,
Gaussian radii 0.5/1/1.5, motion supports 3/5/7 at angles 0/45/90, defocus radii
1/2/3, and 18 native blur→JPEG conditions. Motion→JPEG uses support 5 only.

The [full RQ1/RQ2 report](docs/RESEARCH_QUESTIONS_RESULTS.md) contains all
condition/family results, class recalls, prediction bias, seed variation,
selected epochs and paired bootstrap intervals. There are 17 saved checkpoints
and 629 model/seed/condition rows; 210 prediction arrays were newly computed
and 419 were reused/audited. No cached-probe drift was observed.

These are **exploratory validation results** on repeatedly used development
images. The held-out partition had already been examined in a separate historical
study. Excluding that study's published files does not make the partition unseen
again. No new held-out evaluation is claimed for RQ1/RQ2.

![RQ1 comparison](results/figures/research_questions_rq1.png)

![RQ2 comparison](results/figures/research_questions_rq2.png)

## Dataset and pre-proposal work

CIFAKE contains 120,000 RGB images at 32×32 resolution; FAKE=0, REAL=1.
The cleaned split has 88,936 training and 9,766 validation images. The original
20,000-row test partition was preserved by cleanup; it is not evaluated by the
RQ1/RQ2 workflow. Exact pixel duplicates no longer cross split boundaries.
Near-duplicates and the mirror's row-for-row correspondence to the original
release remain unverified.

Source: [community Hugging Face mirror](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset),
pinned to revision `6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31`.
Original reference: [CIFAKE on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images).
The repository contains cleaned indices and diagnostic plots, rather than bulk dataset images.

Pre-proposal documents are preserved as historical records:

- [Proposal](docs/proposal.md)
- [Dataset cleanup](docs/CIFAKE_CLEANUP_REPORT.md)
- [Original model comparison](docs/MODEL_COMPARISON.md)
- [Original JPEG/Gaussian validation](docs/ROBUSTNESS_REPORT.md)
- [Original validation statistical/error analysis](docs/STATISTICAL_ERROR_ANALYSIS.md)
- [October 19 planned test protocol](docs/FINAL_TEST_PROTOCOL.md)

The planned protocol is retained because it was finalized before the proposal.
It is a planning artifact, not an additional executed experiment in this snapshot.

## Supporting RQ1/RQ2 reports

- [RQ1/RQ2 plan](docs/RESEARCH_QUESTIONS_PLAN.md) and [combined results](docs/RESEARCH_QUESTIONS_RESULTS.md)
- [ResNet18/EfficientNet source models](docs/CIFAKE_MODEL_EXTENSION.md)
- [Custom architecture/source training](docs/CUSTOM_ARCHITECTURE_RESULTS.md)
- [RQ2 Gaussian adaptation and controls](docs/BLUR_ADAPTATION_RESULTS.md)
- [Shared motion/defocus evaluation](docs/MOTION_DEFOCUS_RESULTS.md)
- [Shared blur→JPEG evaluation](docs/COMBINED_DEGRADATION_RESULTS.md)
- [Compact tables](results/summary/), [figures](results/figures/), and [checkpoint identities](checkpoints/README.md)

Motion/defocus and compound-degradation scripts/results remain because the
consolidated RQ1/RQ2 evaluator uses those conditions and prior prediction caches.
Their phase reports document the common operators and matched controls; they
are not additional research questions.

## Reproduce the scoped workflow

Use Python 3.11 and run from the repository root:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --cache-dir .cache/pip -r requirements.txt
```

`requirements-lock.txt` records the original environment. Apple MPS can accelerate
inference/training; use `--device cpu` where a script offers that option on a
CPU-only machine. A fixed seed does not guarantee identical results across devices.

Generate the pre-proposal baseline artifacts:

```sh
python src/run_preparation.py
python src/06_clean_splits.py
python src/07_train_cnn.py
python src/08_train_mobilenet.py
python src/09_robustness_validation.py
python src/10_statistical_error_analysis.py
```

Generate the RQ1 source models and RQ2 adaptation:

```sh
python src/12_extend_cifake_models.py --device mps
EXTENSION_RUN=$(python -c 'import json; print(json.load(open("results/model_extension/latest_run.json"))["run_directory"])')
python src/13_extension_analysis.py --run "$EXTENSION_RUN"
python src/14_train_spatial_frequency.py --device mps
CUSTOM_RUN=$(python -c 'import json; print(json.load(open("results/custom_architecture/latest_run.json"))["run_directory"])')
python src/15_analyze_custom_architecture.py --run "$CUSTOM_RUN"
python src/16_train_blur_adaptation.py --device mps
BLUR_RUN=$(python -c 'import json; print(json.load(open("results/blur_adaptation/latest_run.json"))["run_directory"])')
python src/17_analyze_blur_adaptation.py --run "$BLUR_RUN"
```

Generate the shared evaluation caches, then the consolidated comparison:

```sh
python src/18_motion_defocus_validation.py --device mps
OPTICAL_RUN=$(python -c 'import json; print(json.load(open("results/motion_defocus/latest_run.json"))["run_directory"])')
python src/19_analyze_motion_defocus.py --run "$OPTICAL_RUN"
python src/20_combined_degradation_validation.py --device mps
COMPOUND_RUN=$(python -c 'import json; print(json.load(open("results/combined_degradation/latest_run.json"))["run_directory"])')
python src/21_analyze_combined_degradation.py --run "$COMPOUND_RUN"
python src/22_research_questions_validation.py --device mps
python src/23_analyze_research_questions.py
```

Scripts train/evaluate in timestamped local folders and use their `latest_run.json`
pointers. An interrupted RQ run can resume with
`--resume results/research_questions/<run>`. These commands regenerate the
procedure, not the exact original weights: model weights are not bundled.
They do not need the excluded historical held-out runner, report or test outputs
on a fresh clone. Historical local artifacts, when present, are protected by
hash checks rather than loaded for model development.

Run the published unit tests without downloading dataset images:

```sh
python -m unittest discover -s tests -v
```

## Scoped archives and integrity

[Download/index](results/experiments/README.md) contains only pre-proposal and
RQ1/RQ2 source/training/evaluation bundles. Raw paired predictions, bootstrap
samples, training histories, configuration/source snapshots and verification
records are included where available. Historical source metadata can still
mention protected local artifacts from the excluded study; this is retained
provenance, not an extra published set of test results.

The [archive manifest](results/experiments/manifest.json) records each ZIP/member
hash. The [publication manifest](results/summary/publication_manifest.json)
records the current Git snapshot. The RQ-specific manifest records its historical
phase snapshot. The older mixed-scope global manifest stays local.

To rebuild only the scoped bundles from the local run folders:

```sh
python scripts/package_experiment_results.py
```

Excluded local studies and files are ignored so that a later `git add .` does not
republish them. Git history remains intact, and no experiment is retrained or
reevaluated by this publication cleanup.
