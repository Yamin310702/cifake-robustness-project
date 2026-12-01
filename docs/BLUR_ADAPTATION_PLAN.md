# CIFAKE blur adaptation - prospective exploratory protocol

This plan is fixed before training. Keep CIFAKE, its pinned source revision and cleaned training/validation indices. The original test was already evaluated in the earlier study; this experiment is validation-only adaptation to a known corruption family, not an independent held-out or unseen-corruption claim.

## Starting models and matched interventions

Use the completed custom RGB/frequency experiment's best checkpoints, matched by seed 42/43/44. Every learned weight is trainable. Preserve the source run, original study artifacts and final PDF. Optimizer state is reset to Adam, learning rate 0.0001, betas (0.9,0.999), epsilon 1e-8, weight decay 0. Batch size 128 original images, at most 15 epochs, patience 5, no scheduler. No JPEG augmentation is added in this phase.

Keep the original source checkpoints as reference A. Add three continuation strategies:

1. `clean_continue`: two clean views of each training image, averaged CE. This controls for extra optimization. Independent dropout masks are applied to the two copies during training.
2. `blur_ce`: one clean view and one freshly blurred view, averaged CE, hence exactly 50% clean and 50% blurred supervised views.
3. `blur_consistency`: identical clean/blur pairs, shuffle schedule, radius RNG and CE objective as `blur_ce`, plus 0.1 * feature cosine distance + 0.1 * symmetric prediction KL divergence.

All strategies use the same 695 optimizer steps per full epoch. All perform a single concatenated 256-view forward pass per full batch, so CE view exposure is matched. Feature consistency uses the gated 128-dimensional embedding before classification-head dropout. Prediction consistency uses training logits, so it includes dropout variation. Both views receive gradients, with no frozen teacher. This is inspired by paired-consistency methods, not an exact reproduction of DCPT.

Use Pillow GaussianBlur at native 32x32; draw an independent radius uniformly in [0.2,1.5] for every training image every epoch. Draws are independent of class labels. Both learned branches receive features derived from the same blurred pixels: recompute FFT after blur, never reuse the clean spectrum for a blurred image. Use seeds 42/43/44 for each strategy's model/dropout, shuffle generator and separate NumPy blur generator. Retain a per-epoch view/radius digest for checking matched blur schedules.

## Checkpoint selection

Before optimization, evaluate each source checkpoint as epoch 0 on clean validation and blur radii 0.5/1.0/1.5. Fix the clean-accuracy floor to that seed's source clean accuracy minus 0.01 (one percentage point). Select the eligible checkpoint minimizing:

`0.5 * clean_validation_CE + 0.5 * mean(validation_CE at blur 0.5, 1.0, 1.5)`.

The epoch-0 checkpoint is an eligible fallback. Stop after five consecutive epochs without a strictly better eligible score; min_delta=0. This selection deliberately uses blurred validation views to target the research question. The floor applies to these validation images only and is not a guarantee for new data. No test data enters training, tuning or selection. All three strategies have identical selection rules.

## Evaluation and interpretation

Evaluate all saved checkpoints and source references on the same seven conditions: original; JPEG 90/70/50 (Pillow 4:2:0, optimize=False, progressive=False); blur 0.5/1.0/1.5, each independently applied to original native pixels. Preserve row pairing and labels. Include the original MobileNet as a single-seed reference.

Primary descriptive comparisons use seed 42. Report clean accuracy, mean macro-F1 across the three blur conditions, mean macro-F1 across all seven conditions, each class recall, predicted REAL fraction and clean-to-corruption error transitions. Report all three new-model seeds and sample SD; never choose the best seed as the headline.

For mean blur macro-F1, calculate paired percentile bootstrap intervals, 10,000 shared image-row draws, seed 42: `blur_ce minus clean_continue`, `blur_consistency minus blur_ce`, `blur_consistency minus source_original`. Report raw F1 differences and 95% intervals, plus Bonferroni intervals for these three planned comparisons (per-comparison quantiles 0.05/6 and 1-0.05/6). These intervals condition on selected models and exclude training/selection uncertainty; the same validation set selected the checkpoints, so they are exploratory.

## Reference

[Degradation-Consistent Paired Training, 2026 preprint](https://arxiv.org/abs/2604.10102): clean/degraded feature and prediction consistency. Its reported results are on other datasets and do not predict CIFAKE performance.
