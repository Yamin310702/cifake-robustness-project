# Checkpoints

Model weight files are excluded from Git. The original local `best.pt` files are preserved in timestamped run folders under `results/cnn/` and `results/mobilenet/`.

| Model | Selected epoch | Validation accuracy | SHA-256 |
| --- | ---: | ---: | --- |
| CNN | 8 | 94.88% | `af1d9d165fdf8447aa4ca2b4aa4943938109d282bd95b83b98de6fd745a018e5` |
| MobileNetV3-Small | 5 | 95.46% | `b302506364f3d190ef265249453914dae52e65a73eff7e84a11e6414b006a223` |

The [portable protocol](../protocols/final_test_protocol.json) refers to these eventual local locations:

```text
checkpoints/cnn/best.pt
checkpoints/mobilenet/best.pt
```

Those files are not included. To perform the exact finalized test experiment, obtain the original checkpoints and verify the listed hashes before placing them at those paths. A newly trained checkpoint is a new experiment and will not normally have the same hash.

For workflow reproduction, run `python src/07_train_cnn.py` and `python src/08_train_mobilenet.py` after dataset preparation. Their latest-run pointers allow the subsequent validation scripts to locate newly generated checkpoints. No pretrained binary classifier checkpoint is publicly downloadable from this repository at present.

## Custom model and blur adaptation

The custom RGB/frequency model has 256,386 trainable parameters and was trained
from random weights. Its later blur-adaptation runs update all learned weights
from the matching source checkpoint. Primary seed-42 checkpoint identities:

| Stage | Selected epoch | Clean validation accuracy | Mean blur validation accuracy | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Original custom RGB/frequency CNN | 11 | 95.59% | 65.72% | `20602b3630dbcd1878502aee36be33f7938eae177ea278548f142500c373821e` |
| Clean/blur CE training | 5 | 95.21% | 89.84% | `36a4264370c9a3166911f449e395b6422c313ab97a9ad81f4a3632098ceaed19` |
| Clean/blur CE + consistency | 11 | 94.95% | 91.13% | `0317e88686d399b211a8b018bb8ac767dc7f09fe070391888be1c325c0ca10a0` |

Mean blur accuracy averages native Gaussian blur radii 0.5, 1.0 and 1.5.
These are exploratory validation results after the original test study, not
new held-out results. All three seeds and checkpoint hashes are recorded in
[custom-model verification](../results/summary/custom_architecture_verification.json)
and [blur-adaptation verification](../results/summary/blur_adaptation_verification.json).

These binary weights remain local and are not bundled in Git. To reproduce the
procedure, generate the baseline/robustness artifacts, then run
`src/14_train_spatial_frequency.py` followed by `src/16_train_blur_adaptation.py`.
See the [repository instructions](../README.md#blur-adaptation-of-the-custom-model).
New runs use separate timestamped folders and their own latest-run pointers.
