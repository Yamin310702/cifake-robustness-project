# CIFAKE Robustness Project

Evaluating the robustness of AI-generated image detection using a CNN baseline and MobileNetV3-Small transfer learning.

**Status:** dataset cleanup, model training, validation robustness experiments, and statistical/error analysis are complete. The held-out test set has **not** been evaluated.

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
- [Final held-out test protocol](docs/FINAL_TEST_PROTOCOL.md)
- [Summary metrics](results/summary/)
- [Checkpoint information](checkpoints/README.md)

Dataset source: [community Hugging Face mirror](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset), pinned to revision `6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31`. Original reference: [CIFAKE on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images). Images are downloaded from the source rather than redistributed in this repository.

The mirror's row-for-row correspondence with the original release is unverified. Exact duplicates were checked; near-duplicates remain untested. The original test set retains 38 extra repeated rows. Final test confidence intervals will therefore resample original-image hash clusters, with a prespecified unique-image sensitivity analysis.

## Locked test protocol

The portable protocol stores repository-relative checkpoint locations and the original checkpoint hashes. Its scientific settings and original finalization time are unchanged; the original local protocol hash is retained for provenance. Verify its checksum with:

```sh
cd protocols
shasum -a 256 -c final_test_protocol.sha256
```

The protocol is finalized, but **test evaluation has not been run**. No script in this repository performs the final held-out test evaluation yet.
