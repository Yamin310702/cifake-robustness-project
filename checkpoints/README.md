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
