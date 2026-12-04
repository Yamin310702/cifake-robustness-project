# CIFAKE Robustness Project

Evaluating AI-generated image detection on CIFAKE under JPEG compression and Gaussian blur, from baseline CNN/transfer-learning models to a custom RGB/frequency CNN with blur adaptation.

**Status:** the original two-model study and held-out test evaluation are complete, with its [final PDF report](output/pdf/CIFAKE_Final_Project_Report.pdf) preserved. Subsequent architecture and blur-training experiments are complete as exploratory validation development. CIFAKE and the cleaned split remain unchanged.

## Latest result: blur adaptation of the custom CNN

The custom model has RGB and frequency branches with gated feature fusion and
256,386 trainable parameters. Its clean-only training performed poorly under
blur. Continued training with clean/blur image pairs and feature/prediction
consistency substantially improved performance on the fixed validation blur
conditions:

| Training, primary seed 42 | Clean accuracy | Mean blur accuracy | Mean blur macro-F1 |
| --- | ---: | ---: | ---: |
| Original custom model | 95.59% | 65.72% | 0.5979 |
| Clean/blur pairs, CE only | 95.21% | 89.84% | 0.8982 |
| Clean/blur pairs + consistency | 94.95% | 91.13% | 0.9112 |

Blur averages give equal weight to radii 0.5, 1.0 and 1.5. Across three matched
seeds (42/43/44), consistency training achieved **91.26% mean blur accuracy**.
At radius 1.0, primary-seed FAKE recall rose from 12.63% to 91.82%. The
primary-seed clean-accuracy trade-off was -0.64 percentage points. These models
were trained with blur and selected using clean/blur validation loss; this is
known-corruption adaptation, not a new independent held-out result. No new test
evaluation was performed after the original study.

[Full results, including Burmese explanation](docs/BLUR_ADAPTATION_RESULTS.md) ·
[Training protocol](docs/BLUR_ADAPTATION_PLAN.md) ·
[Custom architecture](docs/CUSTOM_ARCHITECTURE_PLAN.md) ·
[Reproduction commands](#blur-adaptation-of-the-custom-model)

The original PDF covers the original CNN/MobileNet study; later experiments are
documented in the separate reports linked above and below.

## Research question

Do the two image detectors maintain performance when the same input images undergo JPEG compression or Gaussian blur?

## Validation results

Both models use the same cleaned split: **88,936 training**, **9,766 validation**, and **20,000 original test** images. Labels are **FAKE = 0**, **REAL = 1**.

| Condition | CNN accuracy | MobileNetV3 accuracy | CNN macro F1 | MobileNetV3 macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 94.88% | 95.46% | 0.9487 | 0.9546 |
| JPEG quality 90 | 94.70% | 95.23% | 0.9469 | 0.9523 |
| JPEG quality 70 | 94.94% | 95.44% | 0.9494 | 0.9544 |
| JPEG quality 50 | 92.33% | 92.66% | 0.9233 | 0.9265 |
| Blur radius 0.5 | 78.82% | 91.54% | 0.7765 | 0.9147 |
| Blur radius 1.0 | 63.95% | 67.71% | 0.5825 | 0.6401 |
| Blur radius 1.5 | 66.80% | 65.30% | 0.6394 | 0.6369 |

JPEG at quality 50 caused modest losses; blur caused much larger losses and shifted predictions toward REAL. MobileNet performed better under mild/moderate blur, while CNN performed slightly better at the strongest tested blur. Small original/JPEG differences are less conclusive after accounting for seven comparisons. These are exploratory validation findings for one training seed, not final test results.

![Validation performance drops](results/figures/robustness_drops.png)

## Final held-out test results

Executed November 23, 2026 using both original locked checkpoints and the protocol finalized October 19. No retraining, threshold changes, or corruption-setting changes. All 20,000 original test rows were retained.

| Condition | CNN accuracy | MobileNetV3 accuracy |
| --- | ---: | ---: |
| original | 95.095% | 95.475% |
| jpeg_q90 | 94.925% | 95.405% |
| jpeg_q70 | 94.920% | 95.280% |
| jpeg_q50 | 92.510% | 92.805% |
| blur_r0.5 | 78.930% | 90.710% |
| blur_r1.0 | 62.975% | 66.600% |
| blur_r1.5 | 66.665% | 64.720% |

The seven-comparison adjusted intervals support MobileNet under blur 0.5/1.0 and CNN under blur 1.5; the small original/JPEG differences remain uncertain. Test intervals use 20,000 paired original-image hash-cluster bootstrap replicates, with a separate 19,962-unique-image sensitivity analysis.

[Full held-out test report](docs/FINAL_TEST_REPORT.md) · [Test metrics](results/summary/test_metrics.csv) · [Test confidence intervals](results/summary/test_accuracy_difference_intervals.csv)

![Held-out test performance drops](results/figures/test_robustness_drops.png)

## Repository contents

```text
cifake-robustness-project/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── src/                         # Preparation, training and analysis scripts
├── data/split_indices_clean.npz # Row indices only, not images
├── docs/                        # Proposal, reports and test protocol
├── results/
│   ├── summary/                 # Compact metrics and artifact hashes
│   ├── figures/                 # Publication/export figures
│   └── *.json                   # Small source/cleanup/split metadata
├── protocols/                   # Portable locked protocol and checksum
└── checkpoints/README.md        # Checkpoint identities; weights excluded
```

Raw images, downloaded pretrained weights, environments, caches, training checkpoints, execution logs, timestamped run archives, and row-level prediction archives are excluded. Existing local experiment files are preserved.

## Setup

Python **3.11** was used for the experiments. Run these commands in Terminal without the Markdown code-fence markers:

```sh
git clone https://github.com/Yamin310702/cifake-robustness-project.git
cd cifake-robustness-project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

`requirements-lock.txt` records the environment used. `requirements.txt` lists the direct dependencies for a fresh compatible environment. MPS is used automatically when available; CPU is supported. Recorded results can vary across hardware and library versions despite seed 42.

## Reproduce the experiments

Run from the repository root, in order:

```sh
python src/run_preparation.py
python src/06_clean_splits.py
python src/07_train_cnn.py
python src/08_train_mobilenet.py
python src/09_robustness_validation.py
python src/10_statistical_error_analysis.py
```

The first command downloads the pinned community mirror and performs exploration, visualization, split creation and duplicate inspection. The cleanup step preserves original test rows, excludes matching content from training/validation, gives training priority over validation, and deduplicates the remaining training/validation content. The supplied cleaned NPZ and small metadata preserve the reported sample identities.

Training creates new timestamped runs under `results/cnn/` and `results/mobilenet/`; analysis creates its own run folders. These scripts write local run artifacts rather than automatically replacing the published `results/summary/` snapshots. Re-running changes the local latest-run pointers and produces new checkpoints; it does not overwrite the published summaries or locked protocol.

The robustness and analysis scripts require locally generated runs, their checkpoints, and saved paired predictions. Those large/local artifacts are not bundled here. Train both models first to reproduce the full workflow. Results from new checkpoints must be treated as a new experiment; do not silently substitute them into the finalized protocol.

## Model and degradation settings

- **CNN:** three convolution/ReLU/pooling blocks (32/64/128 channels), dense layer 128, dropout 0.3, two logits; 32×32 RGB pixels scaled to [-1, 1].
- **MobileNetV3-Small:** torchvision ImageNet `IMAGENET1K_V1` weights; frozen feature extractor and BatchNorm statistics; trainable classifier with two logits. It uses the pretrained weights' resize-to-256, center-crop-to-224 and ImageNet normalization. No backbone fine-tuning was performed.
- **Training:** seed 42; Adam, learning rate 0.001; batch size 128; maximum 15 epochs; early-stopping patience 3; checkpoint selected by lowest validation loss.
- **Robustness:** original images, JPEG qualities 90/70/50 with explicit 4:2:0 subsampling, Gaussian blur radii 0.5/1.0/1.5 pixels. Each corruption starts independently from native 32×32 RGB pixels before model preprocessing; no retraining or threshold tuning.
- **Statistics:** 10,000 paired bootstrap replicates for validation accuracy differences, with pointwise 95% percentile intervals and adjusted intervals for seven comparisons. Same sampled image rows for both models and all conditions.

This compares complete pipelines with different preprocessing and pretraining, rather than architecture alone.

## Reports and data

- [Project proposal](docs/proposal.md)
- [Dataset cleanup](docs/CIFAKE_CLEANUP_REPORT.md)
- [Model comparison](docs/MODEL_COMPARISON.md)
- [Robustness results](docs/ROBUSTNESS_REPORT.md)
- [Statistical and error analysis](docs/STATISTICAL_ERROR_ANALYSIS.md)
- [Custom-model blur adaptation](docs/BLUR_ADAPTATION_RESULTS.md)
- [Motion and defocus transfer](docs/MOTION_DEFOCUS_RESULTS.md)
- [Blur followed by JPEG](docs/COMBINED_DEGRADATION_RESULTS.md)
- [Five-pipeline comparison and custom-CNN improvement](docs/RESEARCH_QUESTIONS_RESULTS.md)
- [Final held-out test protocol](docs/FINAL_TEST_PROTOCOL.md)
- [Summary metrics](results/summary/)
- [All experiment/result archives](results/experiments/)
- [Checkpoint information](checkpoints/README.md)

Dataset source: [community Hugging Face mirror](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset), pinned to revision `6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31`. Original reference: [CIFAKE on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images). Images are downloaded from the source rather than redistributed in this repository.

The mirror's row-for-row correspondence with the original release is unverified. Exact duplicates were checked; near-duplicates remain untested. The original test set retains 38 extra repeated rows. Final test confidence intervals will therefore resample original-image hash clusters, with a prespecified unique-image sensitivity analysis.

## Locked test protocol

The portable protocol stores repository-relative checkpoint locations and the original checkpoint hashes. Its scientific settings and original finalization time are unchanged; the original local protocol hash is retained for provenance. Verify its checksum with:

```sh
cd protocols
shasum -a 256 -c final_test_protocol.sha256
```

The protocol was finalized before the held-out evaluation. That evaluation is now complete; see the [final test report](docs/FINAL_TEST_REPORT.md). The original protocol and checkpoint hashes remain unchanged.

## Step 6 — Final held-out evaluation

The finalized experiment was executed once using the original locked models. The runner
checks the protocol, checkpoint hashes, source/split identity, codec and package versions,
and inference code. Before accessing the test partition, it reproduces all saved original
validation predictions. It preserves original test row order and verifies all 38 known
extra repeated rows. New test settings or model tuning are not permitted by this protocol.

```sh
# Preflight only: no test images accessed.
python src/11_final_test.py

# Execute the finalized experiment only when original locked checkpoints are present.
python src/11_final_test.py --evaluate --device mps
```

The explicit evaluation command stops if a final run is already complete. Review the saved
predictions instead of repeatedly evaluating or tuning on test. On a fresh clone, the original
checkpoints and the local validation prediction/reference run must be restored; these local
artifacts are not bundled in this compact repository. Retraining produces new checkpoints
and does not reproduce the exact finalized experiment's identities.

Full local outputs are in `results/test/<timestamp>/`, including paired predictions with
content-hash clusters, unique-image indices, primary/sensitivity metrics, 20,000 bootstrap
replicates, pointwise and seven-comparison adjusted intervals, figures, source snapshots,
and integrity checks. `results/test/latest_run.json` points to the completed local run.
Compact tables, figures, and the report are exported under the tracked summary/docs folders.

Meaningful statistical checks can be run without accessing the dataset:

```sh
python -m unittest discover -s tests -v
```

## CIFAKE-only model extension

The original study, locked protocol, checkpoints, and test results remain preserved.
This separate development experiment adds ResNet18 and EfficientNet-B0 using the
same pinned CIFAKE source and cleaned training/validation indices:

```sh
python src/12_extend_cifake_models.py --device mps
```

Each additional model uses official ImageNet pretrained weights with a frozen
feature extractor and frozen BatchNorm statistics. ResNet18 trains a 512-to-2
linear head; EfficientNet-B0 trains dropout plus a 1280-to-2 linear head. Their
pretrained weights' own deterministic preprocessing is recorded in each config.
These are additional frozen-feature baselines, with no backbone fine-tuning and
no training augmentation. Those interventions should be tested separately.

Defaults match the initial study: Adam 0.001, batch size 128, maximum 15 epochs,
early-stopping patience 3, and selection by lowest original-image validation loss.
Seed 42 is the primary comparison for all four models. The two new models also
run seeds 43 and 44 to measure their classifier-training variability; the original
models remain single-seed references. Frozen features are extracted once per
model and reused across its classifier runs.

All seven original/JPEG/blur validation conditions are retained. The explicitly
chosen development summary is mean macro F1 across the seven conditions, alongside
clean accuracy and worst-condition FAKE recall. The result is a comparison of
complete pipelines, including different classifier heads and preprocessing.

Outputs under `results/model_extension/<timestamp>/` include configs, source
snapshots, per-seed checkpoints/history, all condition metrics, paired validation
predictions, a primary-seed comparison figure, and classifier-seed variability.
The most recent completed run is recorded in `results/model_extension/latest_run.json`.

The extension does not load or evaluate test images. Because the original test
has already informed the research discussion, further CIFAKE validation work is
exploratory development and does not establish a new independent held-out result
or a universally best model. It does not replace the original final report.

The completed comparison is in [CIFAKE_MODEL_EXTENSION.md](docs/CIFAKE_MODEL_EXTENSION.md).
It includes paired bootstrap intervals for the primary-seed development score.
MobileNet retains the best clean accuracy; EfficientNet-B0 improves the lowest
FAKE recall but has a near-tied average F1 across conditions. Its average-score
difference interval includes zero.

To reproduce the post-hoc analysis and verify seed-42 checkpoint predictions on
all 9,766 original validation images (no retraining or test evaluation):

```sh
EXTENSION_RUN=$(python -c 'import json; print(json.load(open("results/model_extension/latest_run.json"))["run_directory"])')
python src/13_extension_analysis.py --run "$EXTENSION_RUN" --verify-images
```

## Custom architecture: RGB and frequency CNN

The [custom architecture plan](docs/CUSTOM_ARCHITECTURE_PLAN.md) defines a small
native-32x32 RGB CNN and a gated RGB/frequency CNN. Both models are trained from
random weights, updating all learned parameters. This is a custom implementation
informed by published spatial/frequency methods, with no claim of established
research novelty. It keeps the same cleaned CIFAKE train/validation rows.

```sh
python -m unittest discover -s tests -v
python src/14_train_spatial_frequency.py --device mps --smoke-test
python src/14_train_spatial_frequency.py --device mps --variants rgb_only rgb_frequency --seeds 42 43 44 --epochs 30 --patience 5 --batch-size 128 --learning-rate 0.001
```

This phase uses clean training images only, Adam 0.001, unweighted cross entropy,
and checkpoint selection by lowest clean validation loss. Early stopping has
patience 5. There is no pretrained fine-tuning, training augmentation, or
consistency loss in this initial architecture comparison.

FFT preprocessing runs on CPU, with convolutions and the classifier on MPS.
At robustness evaluation, frequency features are recomputed from each degraded
image, so the RGB and frequency branches receive the same underlying pixels.
Both variants have the same spatial branch/head design; fusion has extra
parameters and does not isolate frequency information from additional capacity.

Each new run is saved separately under `results/custom_architecture/<timestamp>/`
with checkpoints, per-epoch histories, training curves, all seven validation
conditions, paired predictions, primary-seed score intervals and seed variability.
The custom experiment has its own `latest_run.json`; existing baseline, model
extension and test pointers are preserved. No new test evaluation is performed.

After training finishes, independently audit the saved predictions and checkpoints
and export the comparison report (including a Burmese explanation):

```sh
CUSTOM_RUN=$(python -c 'import json; print(json.load(open("results/custom_architecture/latest_run.json"))["run_directory"])')
python src/15_analyze_custom_architecture.py --run "$CUSTOM_RUN"
```

The exported report is `docs/CUSTOM_ARCHITECTURE_RESULTS.md`. Tables and figures
use the `custom_architecture_`/`custom_` prefixes to preserve previous results.

## Blur adaptation of the custom model

The [blur adaptation protocol](docs/BLUR_ADAPTATION_PLAN.md) compares clean-only
continuation, 50/50 clean-and-blur CE training, and the same CE training with
feature/prediction consistency. Each strategy starts from the same source
checkpoint for its seed. All learned weights are updated, Adam is reset at
0.0001, maximum epochs are 15, and patience is 5. Both branches use the same
underlying pixels; FFT inputs are recomputed after native-resolution blur.

```sh
python -m unittest discover -s tests -v
python src/16_train_blur_adaptation.py --device mps --smoke-test
python src/16_train_blur_adaptation.py --device mps --seeds 42 43 44 --epochs 15 --patience 5 --batch-size 128 --learning-rate 0.0001
```

Selection uses balanced clean/blur validation CE, restricted to checkpoints
whose clean validation accuracy is within one percentage point of the source
checkpoint. Epoch 0 is an eligible fallback. This explicitly adapts to known
blur conditions; it is exploratory validation work, not a new held-out result.
Source checkpoints, the original protocol and final PDF stay unchanged.

Run custom-model training first. By default, blur adaptation reads that completed
run's `results/custom_architecture/latest_run.json`; use `--source-run PATH` to
select an existing local source run explicitly. Historical run archives and
checkpoints are not included in Git. Fresh training reproduces the procedure,
not guaranteed identical checkpoint bytes or scores.

After training finishes, audit and export the report with a Burmese explanation:

```sh
BLUR_RUN=$(python -c 'import json; print(json.load(open("results/blur_adaptation/latest_run.json"))["run_directory"])')
python src/17_analyze_blur_adaptation.py --run "$BLUR_RUN"
```

Results are in `docs/BLUR_ADAPTATION_RESULTS.md`, with tables/figures using the
`blur_adaptation_` prefix. Every run remains in its own timestamped directory.

## Frozen-model transfer to motion and defocus blur

The [fixed evaluation plan](docs/MOTION_DEFOCUS_PLAN.md) tests whether the
Gaussian-trained custom models transfer to different synthetic blur families.
It preserves the same CIFAKE validation rows and checkpoints: no retraining,
threshold fitting or new test evaluation. Motion uses lengths 3/5/7 at angles
0/45/90 degrees; defocus uses disk radii 1/2/3. They are controlled synthetic
operators, not the exact CIFAR-C implementation or matched physical severities.

```sh
python -m unittest discover -s tests -v
python src/18_motion_defocus_validation.py --preview-only
python src/18_motion_defocus_validation.py --device mps
OPTICAL_RUN=$(python -c 'import json; print(json.load(open("results/motion_defocus/latest_run.json"))["run_directory"])')
python src/19_analyze_motion_defocus.py --run "$OPTICAL_RUN"
```

The scripts require the previously generated custom-model, Gaussian-adaptation
and MobileNet checkpoint/prediction archives; those remain local and are not
bundled in Git. New runs preserve all prior artifacts. Reports are exported to
`docs/MOTION_DEFOCUS_RESULTS.md`, with per-angle metrics, class recalls,
paired image-bootstrap intervals and three-seed variability. These new blur
families were absent from Gaussian-adaptation training, but validation images
were already used for development; this is exploratory transfer evidence.

## Blur followed by JPEG sharing simulation

The [compound-degradation plan](docs/COMBINED_DEGRADATION_PLAN.md) applies blur
first and JPEG quality 70/50 second at native 32x32. It includes three Gaussian
radii, three motion angles at support 5, and three defocus radii, yielding 18
compound conditions. Frozen checkpoints are compared with matched blur-only,
JPEG-only and clean controls. Spectra are recomputed from final decoded JPEG
pixels. Previously saved controls are verified through fresh clean inference
and fixed balanced control probes, with full recomputation on any probe drift.

```sh
python -m unittest discover -s tests -v
python src/20_combined_degradation_validation.py --preview-only
python src/20_combined_degradation_validation.py --device mps
COMPOUND_RUN=$(python -c 'import json; print(json.load(open("results/combined_degradation/latest_run.json"))["run_directory"])')
python src/21_analyze_combined_degradation.py --run "$COMPOUND_RUN"
```

Generate the prior motion/defocus and Gaussian-adaptation runs first; checkpoint
and prediction archives stay local. This phase performs no training or new test
evaluation. It is an exploratory synthetic sharing-chain simulation, not a
collected real-camera/social-platform evaluation. The report is exported to
`docs/COMBINED_DEGRADATION_RESULTS.md`, with per-condition metrics, losses and
recoveries, three-seed variability and paired accuracy intervals.

## Research questions: five pipelines and custom-CNN robustness

The [fixed plan](docs/RESEARCH_QUESTIONS_PLAN.md) separates two questions:

1. Which original clean-trained pipeline performs better: SmallCNN,
   MobileNetV3-Small, ResNet18, EfficientNet-B0 or the custom RGB/frequency CNN?
2. Does Gaussian-blur training, with or without consistency, improve the same
   custom CNN?

The completed comparison covers 37 conditions on the same 9,766 validation
images: clean, JPEG, Gaussian/motion/defocus blur, and blur followed by JPEG.
It contains 17 saved checkpoints and 629 model/seed/condition rows. Primary
comparisons use seed 42; available seeds 43/44 are reported separately.
All original checkpoints and earlier test outputs remain unchanged.

| Original clean-trained pipeline | Clean accuracy | Balanced degraded accuracy |
| --- | ---: | ---: |
| SmallCNN | 94.88% | 71.90% |
| MobileNetV3-Small | 95.46% | 74.70% |
| ResNet18 | 89.47% | 71.23% |
| EfficientNet-B0 | 91.54% | 78.49% |
| Custom RGB/frequency CNN | 95.59% | 69.15% |

| Custom-CNN training | Clean accuracy | Balanced degraded accuracy |
| --- | ---: | ---: |
| Original | 95.59% | 69.15% |
| Gaussian blur CE | 95.21% | 89.00% |
| Gaussian blur CE + consistency | 94.95% | 89.71% |

Balanced degraded accuracy gives each of seven degradation families equal
weight and excludes clean images. It is a chosen development summary, not an
estimate of deployment accuracy. Transfer models have frozen ImageNet features
and different preprocessing, so RQ1 compares saved pipelines rather than an
isolated architecture effect. Motion/defocus/JPEG are evaluation conditions;
only Gaussian blur was used for the custom-model adaptation training.

```sh
python -m unittest discover -s tests -v
python src/22_research_questions_validation.py --device mps
python src/23_analyze_research_questions.py
```

Generate the earlier training, Gaussian robustness, motion/defocus and compound
runs first. The scripts use their saved checkpoints and prediction archives;
they complete missing inference without retraining. On CPU-only systems use
`--device cpu`. Interrupted evaluations can resume using
`--resume results/research_questions/<run>`; an archive is replaced only after
its new contents have been written completely.

The [full report](docs/RESEARCH_QUESTIONS_RESULTS.md) includes macro-F1, per-class
recall, prediction bias, selected epochs, seed variation and 10,000-resample
paired intervals. RQ1/RQ2 comparisons are exploratory validation results; no
new held-out test images were evaluated. The raw predictions, bootstrap samples
and original run metadata are downloadable in [experiment bundles](results/experiments/).

## Complete experiment archives and publication integrity

The [archive index](results/experiments/README.md) includes dataset-preparation
reports/execution logs and completed current/historical runs for CNN, MobileNet,
validation robustness, statistical analysis, the locked original test, extra
backbones, custom architecture, Gaussian adaptation, motion/defocus, compound
degradations and the two research questions. Model weights, feature caches,
downloaded dataset images and virtual environments remain local.

Each ZIP/member has a SHA-256 digest in the [archive manifest](results/experiments/manifest.json).
The [current publication manifest](results/summary/publication_manifest.json)
records the repository snapshot's file hashes. Earlier `artifact_manifest.json`
files are preserved historical phase snapshots; their recorded README hashes
refer to those earlier publication versions.

To rebuild archive bundles from the existing local run folders:

```sh
python scripts/package_experiment_results.py
```
