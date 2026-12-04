# Motion and defocus blur: frozen-checkpoint transfer evaluation

## မြန်မာလို ရှင်းလင်းချက်

Model တွေကို ပြန်မလေ့ကျင့်ဘဲ တူညီတဲ့ CIFAKE validation ပုံ ၉,၇၆၆ ပုံကို motion blur နဲ့ defocus blur ပြောင်းပြီး စစ်ထားပါတယ်။ Gaussian blur နဲ့ လေ့ကျင့်ထားတဲ့ model က မသင်ပေးရသေးတဲ့ blur အမျိုးအစားတွေကိုပါ ခံနိုင်သလားဆိုတာ စမ်းသပ်ခြင်းပါ။ Test ပုံတွေကို ထပ်မသုံးထားပါဘူး။

Motion blur မှာ lengths 3/5/7 နဲ့ angles 0/45/90 စုစုပေါင်း ၉ မျိုး၊ defocus blur မှာ disk radius 1/2/3 စုစုပေါင်း ၃ မျိုးပါပါတယ်။ Family တစ်ခုချင်းစီအတွင်း conditions ကို တူညီတဲ့အလေးချိန်နဲ့ ပျမ်းမျှတွက်ထားပါတယ်။ Family နှစ်ခုရဲ့ severity တူတယ်လို့ မယူဆထားပါဘူး။

## Primary seed 42 results

| Model | Motion mean accuracy | Motion mean macro-F1 | Defocus mean accuracy | Defocus mean macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Original CNN | 69.89% | 0.6523 | 59.84% | 0.5206 |
| Gaussian CE | 87.69% | 0.8756 | 88.31% | 0.8827 |
| Gaussian consistency | 87.90% | 0.8774 | 89.77% | 0.8974 |
| MobileNet | 75.62% | 0.7344 | 70.84% | 0.6904 |

motion: မူလ model ရဲ့ ပျမ်းမျှ accuracy 69.89% မှ Gaussian-consistency model ရဲ့ 87.90% သို့ ပြောင်းပြီး +18.01 percentage points ကွာခြားပါတယ်။

motion: Consistency နဲ့ Gaussian CE တစ်ခုတည်းကို နှိုင်းယှဉ်တဲ့ adjusted interval ထဲမှာ သုညပါဝင်ပါတယ်။ ဒါကြောင့် consistency ထပ်ထည့်ခြင်းက ဒီ family မှာ ရှင်းလင်းစွာ ပိုကောင်းတယ်လို့ မဆိုနိုင်သေးပါဘူး။

defocus: မူလ model ရဲ့ ပျမ်းမျှ accuracy 59.84% မှ Gaussian-consistency model ရဲ့ 89.77% သို့ ပြောင်းပြီး +29.93 percentage points ကွာခြားပါတယ်။

defocus: Consistency minus CE ရဲ့ adjusted interval က သုညအထက်မှာ ရှိပါတယ်။ ဒီ fixed-model validation နှိုင်းယှဉ်မှုမှာ consistency ရဲ့ ထပ်တိုးအကျိုးကို တွေ့ရပါတယ်။ Training/selection uncertainty မပါဝင်တဲ့ exploratory အထောက်အထားဖြစ်ပါတယ်။

## Prior Gaussian results: historical reference

These are saved results from the earlier Gaussian adaptation run, not newly inferred Gaussian conditions.

| Model | Mean Gaussian blur accuracy | Mean Gaussian blur macro-F1 |
| --- | ---: | ---: |
| Original CNN | 65.72% | 0.5979 |
| Gaussian CE | 89.84% | 0.8982 |
| Gaussian consistency | 91.13% | 0.9112 |
| MobileNet | 74.85% | 0.7306 |

## Paired exploratory intervals

Differences are raw macro-F1 units for the family average, seed 42; 10,000 paired image-row resamples. Quantile intervals condition on fixed selected models and exclude training/selection uncertainty. Bonferroni bounds cover the six planned contrasts.

| Family | Comparison | Difference | 95% interval | Bonferroni interval |
| --- | --- | ---: | --- | --- |
| motion | blur_ce minus source_original | +0.22324 | [+0.21638, +0.23021] | [+0.21413, +0.23277] |
| motion | blur_consistency minus blur_ce | +0.00184 | [+0.00012, +0.00355] | [-0.00043, +0.00412] |
| motion | blur_consistency minus source_original | +0.22509 | [+0.21808, +0.23220] | [+0.21586, +0.23488] |
| defocus | blur_ce minus source_original | +0.36217 | [+0.35313, +0.37137] | [+0.34991, +0.37498] |
| defocus | blur_consistency minus blur_ce | +0.01471 | [+0.01200, +0.01738] | [+0.01102, +0.01841] |
| defocus | blur_consistency minus source_original | +0.37687 | [+0.36776, +0.38616] | [+0.36465, +0.38955] |

## Across-seed variation

Sample SD across the three previously trained seeds; no new training is performed. MobileNet remains a single-seed reference.

| Model | Family | Mean accuracy | SD (percentage points) | Mean macro-F1 | SD |
| --- | --- | ---: | ---: | ---: | ---: |
| source_original | motion | 72.05% | 1.942 | 0.6833 | 0.0282 |
| blur_ce | motion | 87.71% | 0.128 | 0.8757 | 0.0012 |
| blur_consistency | motion | 87.77% | 0.158 | 0.8760 | 0.0018 |
| source_original | defocus | 61.93% | 1.865 | 0.5539 | 0.0304 |
| blur_ce | defocus | 88.32% | 0.152 | 0.8825 | 0.0015 |
| blur_consistency | defocus | 89.60% | 0.345 | 0.8955 | 0.0036 |

## Interpretation limits

These synthetic blur families were absent from the custom Gaussian-adaptation training. However, the same validation images were already used for development/selection, and the original test was examined in the earlier study. This is exploratory transfer evidence, not a fresh held-out or real-camera evaluation. Kernel lengths and radii are not severity-matched. Uniform straight-line motion and uniform disk defocus omit spatially varying depth, camera trajectories and lens aberrations. No mixed-blur fine-tuning, threshold selection or test evaluation was performed.

Every original clean prediction was reproduced through full image preprocessing and checkpoint inference. All checkpoint hashes and protected study artifacts were verified unchanged. Per-condition tables retain all angles, both class recalls, predicted REAL fraction, and clean-to-corruption error transitions.

Full run: `results/motion_defocus/20261203_172557_611719`. [Fixed protocol](MOTION_DEFOCUS_PLAN.md).

![Transfer comparison](../results/figures/motion_defocus_comparison.png)

![Fixed examples](../results/figures/motion_defocus_examples.png)
