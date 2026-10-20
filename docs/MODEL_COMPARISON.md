# MobileNetV3-Small — frozen-feature transfer learning

ImageNet-pretrained backbone frozen; entire classifier trained. Device: mps. Seed: 42.

Same cleaned split as CNN: 88,936 training and 9,766 validation images.

Completed 8 epochs; selected epoch 5 by lowest validation loss.

| Validation metric | CNN baseline | MobileNetV3-Small |
| --- | ---: | ---: |
| Accuracy | 94.88% | 95.46% |
| Macro F1 | 0.9487 | 0.9546 |
| Loss | 0.1370 | 0.1236 |

MobileNet uses pretrained weights with resize to 256, center crop to 224, and ImageNet normalization; CNN uses 32x32 inputs scaled to [-1,1]. This compares complete pipelines, not architecture alone. Same sample identities, seed, optimizer defaults, batch size, epoch limit, and stopping rule. The baseline checkpoint and frozen MobileNet features/BatchNorm were verified unchanged.

Validation results are used for model selection, not final test performance. No test images were loaded or evaluated. JPEG and blur robustness remain untested. A single seed does not establish statistical significance. Near-duplicates and mirror correspondence with the original release remain unverified.
