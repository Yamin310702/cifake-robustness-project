# CIFAKE custom architecture: RGB and frequency fusion

Protocol written before this custom-model experiment is trained or evaluated.

The project keeps the original pinned CIFAKE mirror and cleaned indices: 88,936 training and 9,766 validation images. The original held-out test was evaluated previously; all further work here is exploratory validation development. No new test evaluation is part of this plan.

## Architecture and classification

Input is native 32x32 RGB. The spatial branch uses 3x3 convolutions with 32, 64 and 128 channels, ReLU and 2x2 max pooling at each stage. Adaptive pooling produces 2x2 features, projected to a 128-dimensional embedding.

The frequency branch starts from the same RGB pixels, forms luminance with coefficients 0.299/0.587/0.114, subtracts the per-image mean, then computes orthonormal FFT2, shifts its origin, takes log1p magnitude and standardizes per image with an SD floor of 1e-6. The full magnitude spectrum is used; phase is discarded. CPU preprocessing avoids dependence on complex FFT support in MPS. Frequency convolutions have 16, 32 and 64 channels, followed by pooling and a 128-dimensional embedding. No labels or dataset-level normalization statistics enter this transform.

A sigmoid gate computed from the concatenated embeddings assigns an elementwise weight to each branch. Fused feature = gate * RGB feature + (1-gate) * frequency feature. The classification head is Linear(128,64), ReLU, Dropout(0.3), Linear(64,2). Outputs are logits, with FAKE=0 and REAL=1. CrossEntropyLoss handles the logits directly; no softmax precedes the training loss.

The RGB-only ablation has exactly the same spatial branch and classification-head structure, omitting frequency and gating. It has fewer parameters, so it does not independently control for capacity. Any promising gain should later be checked against a matched-capacity spatial control.

## Training and checkpoint selection

- Train both variants from scratch, seeds 42/43/44, updating every learned parameter. There is no pretrained backbone and hence no fine-tuning stage.
- Use original clean training images only. This phase adds no augmentation or consistency loss, to keep training changes separate from the architecture experiment.
- Adam, learning rate 0.001, betas (0.9,0.999), eps 1e-8, weight decay 0; unweighted cross entropy; batch 128; no learning-rate scheduler.
- Maximum 30 epochs per model/seed; stop after five consecutive epochs without a strictly lower clean validation loss. The last smaller batch is included.
- Save the lowest clean-validation-loss checkpoint. Log train/validation loss and accuracy and the selected epoch. Report macro-F1 and both class recalls for that checkpoint.
- Explicit seeded shuffled training loader; fixed validation order. Exact cross-device reproducibility is not guaranteed.

## Validation robustness and comparison

After all training, evaluate the saved checkpoints on the same seven fixed conditions used earlier: original; JPEG qualities 90/70/50 (Pillow 4:2:0, optimize=False, progressive=False); Gaussian blur radii 0.5/1.0/1.5. Corruptions are independent and start from original 32x32 pixels. Recompute frequency inputs from each corrupted image; never supply a clean-image spectrum alongside corrupted RGB.

Primary comparison uses seed 42, with an equally weighted mean macro-F1 over all seven conditions, clean accuracy and worst FAKE recall. Report all new-model seeds and sample SD. Existing CNN/MobileNet results remain single-seed pipeline references with different architectures/training budgets; the new RGB-only variant is the closer training-policy control.

For fusion minus RGB-only and fusion minus MobileNet, calculate exploratory paired image-bootstrap intervals for the seven-condition mean macro-F1 difference: 10,000 draws, seed 42, 95% percentile intervals and Bonferroni intervals for the two specified comparisons. Reuse the same image-row draws across all conditions and models within each comparison. These intervals condition on selected checkpoints and exclude training/selection uncertainty. They do not establish a new independent held-out result.

## References and novelty

This is a project-specific implementation informed by published spatial/frequency fusion ideas, not an established novel research architecture. In particular:

- [FreqNet, AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/28310): frequency-domain learning for detection.
- [CO-SPY, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Cheng_CO-SPY_Combining_Semantic_and_Pixel_Features_to_Detect_Synthetic_Images_CVPR_2025_paper.html): complementary feature fusion.
- [MAFDNet / AIGI-26, 2026 preprint](https://arxiv.org/abs/2611.30236): complementary forensic and spectral descriptors.

No implementation or benchmark result is claimed to reproduce those papers. Any robustness improvement is a hypothesis to test. JPEG/blur can remove forensic evidence, so a frequency branch is not guaranteed to help.

## Run locally

From the project root with the existing virtual environment activated:

```sh
python -m unittest discover -s tests -v
python src/14_train_spatial_frequency.py --device mps --smoke-test
python src/14_train_spatial_frequency.py --device mps --variants rgb_only rgb_frequency --seeds 42 43 44 --epochs 30 --patience 5 --batch-size 128 --learning-rate 0.001
```

Outputs go to a fresh `results/custom_architecture/<timestamp>/` directory. The custom experiment has its own latest-run pointer. Original baselines, reports, figures, summaries and prior test artifacts are protected with hashes; no published summaries or final PDF are replaced.
