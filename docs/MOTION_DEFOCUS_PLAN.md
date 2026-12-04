# Motion and defocus transfer evaluation

Written before inference on these new corruptions. No retraining, threshold fitting or checkpoint selection is permitted in this phase. CIFAKE, the pinned source revision, the cleaned validation indices and the original test artifacts remain unchanged.

Evaluate the original custom RGB/frequency CNN, Gaussian-blur CE-adapted CNN and Gaussian-blur consistency-adapted CNN, each at its previously selected seeds 42/43/44 checkpoints. Include the original MobileNet as a single-seed reference. First reproduce every saved clean validation prediction through actual image-to-logit inference. All new corruptions start independently from the same original 9,766 validation images at native 32x32. Recompute spectra after degradation for both adapted and original custom models. Do not access test images.

## Fixed synthetic operators

- Motion: nominal support lengths 3, 5, 7 pixels, each at 0/45/90 degrees. A straight uniform line with displacement range [-(L-1)/2, +(L-1)/2] is rasterized with 257 equally spaced samples and bilinear pixel deposition, then normalized. Zero degrees is horizontal; positive 45 degrees slopes down/right in image coordinates. Length/angle combinations are all retained.
- Defocus: uniform circular disk radii 1, 2, 3 pixels, area-integrated using 32x32 subpixel samples per pixel, then normalized. Support is (2r+1) square pixels.
- Apply the same kernel to each RGB channel, float32 spatial convolution, SciPy reflect padding, nearest-integer rounding and clipping to uint8. No resizing, sharpening, noise, corruption chaining or spatially varying PSF is introduced.

These are simple controlled synthetic approximations; they do not reproduce all camera shake, depth-varying defocus or lens effects. They are not the exact CIFAR-C implementation or a calibrated equal-severity benchmark. Kernel length, disk radius and Gaussian radius are different parameters and must not be equated. Inspect fixed example images before running model inference; do not select settings based on accuracy.

## Analysis

Use seed 42 as the primary comparison, report all new-model seeds and sample SD. Report accuracy, macro-F1, FAKE/REAL recall, predicted REAL fraction and original-correct-to-corrupted-incorrect transitions for every condition. Motion family averages weight all nine length/angle combinations equally; defocus averages weight the three radii equally. Keep family averages separate. Show saved prior Gaussian results as historical references, without relabeling them as newly evaluated corruptions.

For each new blur family, compute paired bootstrap 95% intervals for mean macro-F1: Gaussian CE minus original, Gaussian consistency minus CE, and Gaussian consistency minus original. Use 10,000 shared image-row draws, seed 42. Include Bonferroni intervals for six planned family/comparison contrasts (quantiles 0.05/12 and 1-0.05/12). These condition on fixed selected checkpoints and omit training/selection uncertainty.

This assesses transfer to blur families not used by the custom Gaussian-adaptation training. The validation images themselves have already been used for development and checkpoint selection, and the original study test was previously examined. Results are exploratory, not an independent held-out or general real-world robustness claim. A mixed-blur training study, if needed, must be a separate later experiment.

Reference: [Common corruption robustness and CIFAR-C](https://arxiv.org/abs/1903.12261). We retain CIFAKE rather than changing datasets.
