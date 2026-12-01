# Custom CIFAKE architecture: verified results

## မြန်မာလို ရှင်းလင်းချက်

CIFAKE dataset နဲ့ cleaned split ကိုပဲ ဆက်သုံးထားပါတယ်။ RGB-only CNN နဲ့ RGB + frequency CNN ကို pretrained weights မသုံးဘဲ အစကနေ လေ့ကျင့်ထားပါတယ်။ Model တစ်ခုလုံးကို လေ့ကျင့်ခြင်းဖြစ်ပြီး fine-tuning မဟုတ်ပါဘူး။

Seed 42 ရဲ့ validation ရလဒ်များ —

| Model | မူလပုံ accuracy | Conditions ၇ ခု ပျမ်းမျှ macro-F1 | အနိမ့်ဆုံး FAKE recall |
| --- | ---: | ---: | ---: |
| rgb_only | 95.11% | 0.8368 | 32.35% |
| rgb_frequency | 95.59% | 0.7984 | 12.63% |
| cnn | 94.88% | 0.8238 | 27.68% |
| mobilenet | 95.46% | 0.8542 | 36.51% |

ပျမ်းမျှ macro-F1 က မူလပုံ၊ JPEG နဲ့ blur conditions အားလုံးကို တူညီတဲ့အလေးချိန်နဲ့ ပေါင်းတွက်ထားတာပါ။ Accuracy မြင့်ခြင်းတစ်ခုတည်းနဲ့ robustness ပိုကောင်းတယ်လို့ မဆုံးဖြတ်သင့်ပါဘူး။

## Paired development-score intervals

| Comparison, seed 42 | Mean macro-F1 difference | 95% paired interval | Interpretation |
| --- | ---: | --- | --- |
| rgb_frequency minus mobilenet | -0.05577 | [-0.06012, -0.05135] | Negative conditional validation difference; exploratory. |
| rgb_frequency minus rgb_only | -0.03838 | [-0.04160, -0.03511] | Negative conditional validation difference; exploratory. |

## အရေးကြီးသော တွေ့ရှိချက်

Model အသစ်ရဲ့ clean accuracy က 95.59% ဖြစ်ပါတယ်။ Conditions ၇ ခု ပျမ်းမျှ macro-F1 က 0.7984 ဖြစ်ပြီး MobileNet ရဲ့ 0.8542 ထက် နိမ့်ပါတယ်။ ဒါကြောင့် clean accuracy တစ်ခုတည်းနဲ့ model ပိုကောင်းတယ်လို့ မဆိုနိုင်ပါဘူး။

Blur radius 1.0 မှာ FAKE recall က 12.63% သာ ရှိပြီး ပုံအားလုံးရဲ့ 93.55% ကို REAL လို့ ခန့်မှန်းပါတယ်။ ဒါက ဒီ condition မှာ REAL ဘက်ကို ခန့်မှန်းမှု စောင်းသွားကြောင်း ပြပါတယ်။ Frequency branch က blur ကို ပိုခံနိုင်မယ်ဆိုတဲ့ ယူဆချက်ကို ဒီပထမစမ်းသပ်မှုက မထောက်ခံပါဘူး။

The measured failure is a useful negative result. A possible explanation is reliance on blur-sensitive spectral cues, but the current ablation does not prove that mechanism. A separately planned augmentation/paired-consistency experiment is a possible next step; it is not part of this completed run.

These are raw F1 units, not percentages. Bootstrap draws condition on fixed selected checkpoints and omit model-selection/training uncertainty. The complete CSV also provides Bonferroni intervals for the two comparisons.

## Training record

| Model | Seed | Parameters | Selected epoch | Epochs completed |
| --- | ---: | ---: | ---: | ---: |
| rgb_only | 42 | 167,298 | 8 | 13 |
| rgb_only | 43 | 167,298 | 8 | 13 |
| rgb_only | 44 | 167,298 | 9 | 14 |
| rgb_frequency | 42 | 256,386 | 11 | 16 |
| rgb_frequency | 43 | 256,386 | 9 | 14 |
| rgb_frequency | 44 | 256,386 | 8 | 13 |

The primary comparison was fixed to seed 42, not selected from the best seed. All other seeds and their sample SD are retained in the exported tables. The RGB-only control has fewer parameters, so an improvement cannot be attributed solely to frequency information. Existing CNN/MobileNet references have different architecture and training budgets.

The original test was already examined in the earlier study. This is exploratory validation development with no new test evaluation or claim of confirmed research novelty. Original artifacts were hash-verified unchanged before export.

Independent audit recomputed all 56 condition rows and strictly reloaded all 6 checkpoints, verifying best clean-validation-loss selection.

Full run: `results/custom_architecture/20261127_024102_959385`. Architecture and protocol: [CUSTOM_ARCHITECTURE_PLAN.md](CUSTOM_ARCHITECTURE_PLAN.md).

![Primary-seed robustness comparison](../results/figures/custom_architecture_robustness.png)

## Full per-seed comparison

# Custom RGB/frequency CNN - exploratory validation results

Both models were trained from random weights on the same cleaned CIFAKE rows. All learned parameters were updated; no pretrained fine-tuning, training augmentation, or paired-consistency loss was used.

| Model | Seed | Clean accuracy | Clean macro F1 | Mean macro F1, 7 conditions | Worst FAKE recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| rgb_only | 42 | 95.11% | 0.9510 | 0.8368 | 32.35% |
| rgb_only | 43 | 95.29% | 0.9529 | 0.8073 | 17.21% |
| rgb_only | 44 | 95.12% | 0.9511 | 0.8148 | 21.42% |
| rgb_frequency | 42 | 95.59% | 0.9558 | 0.7984 | 12.63% |
| rgb_frequency | 43 | 95.72% | 0.9572 | 0.8130 | 18.51% |
| rgb_frequency | 44 | 95.45% | 0.9545 | 0.8182 | 19.07% |
| cnn | 42 | 94.88% | 0.9487 | 0.8238 | 27.68% |
| mobilenet | 42 | 95.46% | 0.9546 | 0.8542 | 36.51% |

The primary seed is 42; all classifier and backbone weights vary across new-model seeds. Sample SD is reported in seed_variability.csv. Original CNN/MobileNet references are single-seed pipelines with different capacities and training budgets. The RGB-only ablation has fewer parameters than fusion, so a gain alone does not isolate frequency information from added capacity.

Checkpoint selection uses only original-image validation loss. JPEG and Gaussian blur are applied separately at native 32x32; the spectrum is recomputed after corruption. These are exploratory results because the original test was already examined in the earlier study. No test images were loaded or evaluated.

Paired percentile intervals in exploratory_score_intervals.csv use 10,000 common image-row resamples across all seven conditions, seed 42, and differences in raw macro-F1 units. They condition on selected checkpoints, exclude training/selection uncertainty, and are not independent confirmatory evidence. Bonferroni intervals allow for the two specified comparisons.

Run: `results/custom_architecture/20261127_024102_959385`. See each variant/seed folder for selected epochs, losses, checkpoints, training curves and parameter counts. No claim of research novelty or guaranteed improvement is made.

