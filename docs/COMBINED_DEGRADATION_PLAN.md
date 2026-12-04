# Fixed blur -> JPEG validation experiment

Set before model evaluation. No retraining, parameter/threshold tuning or checkpoint reselection. Keep the same pinned CIFAKE source, 9,766 cleaned validation indices, previously selected source/CE/consistency seeds 42/43/44 and the single-seed MobileNet. Test images remain unaccessed. All blur-adaptation models were trained with Gaussian blur only, not JPEG augmentation or these compound chains.

## Conditions and order

Start every condition from original uint8 RGB pixels at native 32x32. Apply blur first, then JPEG encode/decode at quality 70 or 50, 4:2:0 subsampling=2, optimize=False, progressive=False. Do not resize or apply JPEG before blur. Recompute the custom model's spectrum from the final decoded JPEG pixels.

Blur settings: Gaussian radii 0.5/1.0/1.5 using the previously locked Pillow filter; motion support 5 at angles 0/45/90 using the previous straight-line operator; defocus disk radii 1/2/3 using the previous area-integrated disk operator. This yields 18 compound conditions. Every family/quality average weights its three blur settings equally. Do not equate severity across families.

Controls are clean, JPEG-only qualities 70/50, and the nine corresponding blur-only conditions. Previous paired control predictions may be reused only after verifying checkpoint hashes, source/indices/labels, exact full clean inference, and fresh control predictions on a fixed label-balanced 32-image subset per model/condition. Mark cached controls explicitly in exported data. New compound predictions use all validation rows.

## Analysis fixed in advance

Report every condition's accuracy, macro-F1, both class recalls, predicted REAL fraction and error transitions from clean; for compound rows also report accuracy/F1 differences from matching blur-only and JPEG-only controls and blur-correct-to-compound-incorrect/recovery counts. Report all seeds and sample SD; primary comparison is seed 42.

For the consistency model, compare compound minus matching blur-only mean accuracy for each of three families x two JPEG qualities (six contrasts). Also compare consistency minus original model compound mean accuracy in these six conditions. Use 10,000 paired common image-row bootstrap draws, seed 42, 95% percentile intervals and Bonferroni intervals for 12 contrasts (quantiles 0.05/24 and 1-0.05/24). Resample rows jointly across all settings in a family and all contrasts. These intervals condition on fixed checkpoints, omitting training/selection uncertainty.

Both additional harm and recovery are possible; do not assume chaining must reduce performance. Retain all predefined conditions. These are synthetic image-processing chains approximating blur followed by JPEG sharing, not collected real-camera/social-platform photographs. Validation images were previously used for development, and the earlier study test was already examined. Conclusions are exploratory and cannot establish independent real-world generalization. Keep original checkpoints, reports, summaries and final PDF unchanged; save a separate run.
