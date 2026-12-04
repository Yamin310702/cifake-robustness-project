# Blur followed by JPEG: controlled compound degradation

## မြန်မာလို ရှင်းလင်းချက်

CIFAKE validation ပုံ ၉,၇၆၆ ပုံကို blur အရင်လုပ်ပြီး JPEG quality 70/50 နဲ့ ထပ်ချုံ့ထားပါတယ်။ Model တွေကို ပြန်မလေ့ကျင့်ထားသလို test set ကိုလည်း ထပ်မသုံးထားပါဘူး။ Gaussian training က blur + JPEG ပေါင်းစပ်မှုအတွက်ပါ အသုံးဝင်သလားဆိုတာ စစ်ခြင်းပါ။

Family တစ်ခုချင်းစီမှာ Gaussian radii 0.5/1.0/1.5၊ motion support 5 ရဲ့ angles 0/45/90၊ defocus radii 1/2/3 သုံးခုစီ ပါပါတယ်။ Family/quality တစ်ခုအတွက် setting သုံးခုကို တူညီတဲ့အလေးချိန်နဲ့ ပျမ်းမျှတွက်ထားပါတယ်။

## Primary seed 42: accuracy

| Blur family | JPEG quality | Original CNN compound | Gaussian CE compound | Gaussian consistency compound | MobileNet compound | Consistency change vs blur only (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gaussian | 70 | 64.94% | 87.56% | 88.69% | 72.06% | -2.44 |
| gaussian | 50 | 64.88% | 87.99% | 88.90% | 70.31% | -2.24 |
| motion | 70 | 69.92% | 87.75% | 87.71% | 69.55% | -0.89 |
| motion | 50 | 67.62% | 87.49% | 87.39% | 68.25% | -1.21 |
| defocus | 70 | 60.21% | 87.51% | 88.71% | 67.65% | -1.06 |
| defocus | 50 | 60.32% | 86.81% | 87.94% | 66.52% | -1.83 |

### အဓိက တွေ့ရှိချက်

Consistency model ရဲ့ matched blur-only controls နဲ့ နှိုင်းယှဉ်ရာမှာ JPEG ထပ်ချုံ့ပြီးနောက် ပျမ်းမျှ accuracy က -2.44 မှ -0.89 percentage points အထိ ပြောင်းပါတယ်။ မူလ clean-only CNN ထက် ပိုကောင်းနေခြင်းနဲ့ compression ထပ်ထည့်လို့ ထပ်ကျသွားခြင်းကို သီးခြားကြည့်ရပါမယ်။

Motion + JPEG မှာ CE-only နဲ့ consistency ရလဒ်တွေ နီးစပ်နေပါတယ်။ Consistency က condition အားလုံးမှာ အကောင်းဆုံးဖြစ်မယ်လို့ မယူဆသင့်ပါဘူး။ JPEG quality နဲ့ accuracy တို့ အမြဲတမ်း တစ်သမတ်တည်း တက်/ကျမယ်လို့လည်း မယူဆထားပါဘူး။ ဒီ experiment က synthetic chain ကို စစ်ထားတာဖြစ်ပြီး တကယ့် camera/social-platform ပုံစုအပေါ် စစ်ထားတာ မဟုတ်ပါဘူး။

နောက်ဆုံး column မှာ minus ဖြစ်ရင် JPEG ထပ်ချုံ့ပြီး accuracy ကျသွားတာပါ။ Plus ဖြစ်ရင် accuracy ပြန်တက်လာတာပါ။ Condition တစ်ခုချင်းစီမှာ မှန်ရာကမှားသွားတဲ့ ပုံတွေနဲ့ မှားရာကမှန်လာတဲ့ ပုံတွေကို သီးခြားရေတွက်ထားပါတယ်။ ဒါကြောင့် combined degradation က အမြဲတမ်းပိုဆိုးမယ်လို့ မယူဆထားပါဘူး။

## Clean and JPEG-only controls

| Model | Clean | JPEG70 only | JPEG50 only |
| --- | ---: | ---: | ---: |
| Original CNN | 95.59% | 95.41% | 93.01% |
| Gaussian CE | 95.21% | 95.20% | 93.48% |
| Gaussian consistency | 94.95% | 95.23% | 93.27% |
| MobileNet | 95.46% | 95.44% | 92.66% |

## Paired accuracy intervals: primary consistency model

Differences below are percentage points. Bootstrap: 10,000 paired common image-row draws over all three settings/family; intervals condition on fixed checkpoints, exclude training/selection uncertainty, and remain exploratory. Bonferroni bounds account for the 12 planned contrasts.

| Family | JPEG | Comparison | Difference (pp) | 95% interval (pp) | Adjusted interval (pp) |
| --- | ---: | --- | ---: | --- | --- |
| gaussian | 70 | compound_minus_blur | -2.44 | [-2.76, -2.13] | [-2.89, -1.99] |
| gaussian | 70 | consistency_minus_original_compound | +23.76 | [+22.97, +24.54] | [+22.64, +24.88] |
| gaussian | 50 | compound_minus_blur | -2.24 | [-2.57, -1.91] | [-2.70, -1.76] |
| gaussian | 50 | consistency_minus_original_compound | +24.02 | [+23.20, +24.84] | [+22.85, +25.20] |
| motion | 70 | compound_minus_blur | -0.89 | [-1.14, -0.65] | [-1.25, -0.53] |
| motion | 70 | consistency_minus_original_compound | +17.78 | [+17.02, +18.54] | [+16.70, +18.90] |
| motion | 50 | compound_minus_blur | -1.21 | [-1.54, -0.88] | [-1.70, -0.71] |
| motion | 50 | consistency_minus_original_compound | +19.78 | [+18.99, +20.57] | [+18.64, +20.98] |
| defocus | 70 | compound_minus_blur | -1.06 | [-1.31, -0.80] | [-1.42, -0.70] |
| defocus | 70 | consistency_minus_original_compound | +28.51 | [+27.61, +29.41] | [+27.22, +29.83] |
| defocus | 50 | compound_minus_blur | -1.83 | [-2.15, -1.50] | [-2.27, -1.36] |
| defocus | 50 | consistency_minus_original_compound | +27.62 | [+26.72, +28.51] | [+26.34, +28.91] |

## Across-seed accuracy

Sample SD across seeds 42/43/44; MobileNet is a single-seed reference. No seed was selected after observing these outcomes.

| Model | Family | JPEG | Mean accuracy | SD (pp) |
| --- | --- | ---: | ---: | ---: |
| source_original | gaussian | 70 | 66.98% | 1.804 |
| blur_ce | gaussian | 70 | 87.13% | 0.366 |
| blur_consistency | gaussian | 70 | 88.36% | 0.294 |
| source_original | gaussian | 50 | 67.06% | 1.928 |
| blur_ce | gaussian | 50 | 87.66% | 0.356 |
| blur_consistency | gaussian | 50 | 88.58% | 0.297 |
| source_original | motion | 70 | 71.56% | 1.486 |
| blur_ce | motion | 70 | 87.66% | 0.083 |
| blur_consistency | motion | 70 | 87.54% | 0.147 |
| source_original | motion | 50 | 69.44% | 1.623 |
| blur_ce | motion | 50 | 87.28% | 0.181 |
| blur_consistency | motion | 50 | 87.23% | 0.140 |
| source_original | defocus | 70 | 62.21% | 1.782 |
| blur_ce | defocus | 70 | 87.20% | 0.373 |
| blur_consistency | defocus | 70 | 88.30% | 0.398 |
| source_original | defocus | 50 | 62.16% | 1.647 |
| blur_ce | defocus | 50 | 86.49% | 0.297 |
| blur_consistency | defocus | 50 | 87.61% | 0.315 |

## Controls, integrity and interpretation

All ten checkpoints reproduced their complete clean validation predictions. Cached non-clean controls were checked by fresh inference on a fixed 32-image, label-balanced subset per model/condition; any mismatch triggered full control recomputation. Controls are explicitly marked by origin in the metrics CSV. Probe mismatches: 0.

These are synthetic blur-then-JPEG chains, not a collected real-camera or social-platform dataset. The chosen motion angles share support 5 and should not be compared directly with previous averages over lengths 3/5/7. Validation images were already used for development/selection, and the original study test was previously examined. Results do not establish new independent held-out, universal, or real-world performance. No retraining, threshold change, resizing, or reverse-order JPEG-then-blur evaluation was performed.

All 300 model/condition metric rows were independently count-audited. All source checkpoints and protected earlier study artifacts remained unchanged.

Run: `results/combined_degradation/20261203_173648_141253`. [Fixed plan](COMBINED_DEGRADATION_PLAN.md).

![Compound comparison](../results/figures/combined_degradation_comparison.png)

![Fixed examples](../results/figures/combined_degradation_examples.png)
