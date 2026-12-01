# CIFAKE blur adaptation - validation results

## မြန်မာလို ရှင်းလင်းချက်

CIFAKE နဲ့ cleaned split မပြောင်းဘဲ မူလ RGB + frequency model ကို ဆက်လေ့ကျင့်ထားပါတယ်။ Clean-only ဆက်လေ့ကျင့်ခြင်း၊ clean/blur ပုံတွဲနဲ့ classification လေ့ကျင့်ခြင်း၊ consistency loss ထပ်ထည့်ခြင်းတို့ကို တူညီတဲ့ source checkpoint ကနေ စမ်းထားပါတယ်။

Clean accuracy က seed တစ်ခုချင်းစီရဲ့ မူလ accuracy ထက် 1 percentage point ထက်ပိုမကျတဲ့ checkpoint တွေထဲက clean/blur validation loss အကောင်းဆုံးကို ရွေးထားပါတယ်။ ဒါက validation ပေါ်က စည်းမျဉ်းဖြစ်ပြီး ပုံအသစ်တွေအတွက် အာမခံချက် မဟုတ်ပါဘူး။

အဓိက seed 42 ရလဒ်များ —

| Model / training | Clean accuracy | Mean blur accuracy | Mean blur macro-F1 | All 7 mean macro-F1 | Worst FAKE recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| source_original | 95.59% | 65.72% | 0.5979 | 0.7984 | 12.63% |
| clean_continue | 95.59% | 65.72% | 0.5979 | 0.7984 | 12.63% |
| blur_ce | 95.21% | 89.84% | 0.8982 | 0.9262 | 83.45% |
| blur_consistency | 94.95% | 91.13% | 0.9112 | 0.9312 | 87.64% |
| mobilenet | 95.46% | 74.85% | 0.7306 | 0.8542 | 36.51% |

### ရလဒ်ရဲ့ အဓိပ္ပာယ်

Consistency training ပြီးနောက် seed 42 ရဲ့ ပျမ်းမျှ blur accuracy က 65.72% ကနေ 91.13% သို့ ပြောင်းလာပါတယ်။ ကွာခြားချက်က +25.41 percentage points ဖြစ်ပါတယ်။ Clean accuracy က 95.59% ကနေ 94.95% သို့ ပြောင်းပြီး -0.63 percentage points ကွာပါတယ်။

ဒီရလဒ်က သင်ယူထားတဲ့ blur range အတွင်းရှိ တူညီသော validation ပုံတွေမှာ ရလာတာပါ။ မတွေ့ဖူးတဲ့ generator၊ dataset သို့မဟုတ် corruption အသစ်တွေအတွက် အလားတူရမယ်လို့ မဆိုနိုင်သေးပါဘူး။

Blur radius 1.0 မှာ FAKE recall က 12.63% ကနေ 91.82% သို့ ပြောင်းလာပြီး REAL recall က 90.28% ရပါတယ်။ ပုံအားလုံးထဲမှာ REAL လို့ ခန့်မှန်းတဲ့အချိုးက 93.55% ကနေ 50.22% သို့ ပြောင်းလာပါတယ်။ ဒီလို class နှစ်ခုလုံးရဲ့ recall ကို ကြည့်မှ accuracy တက်လာရတဲ့ အကြောင်းကို ပိုနားလည်နိုင်ပါတယ်။

Mean blur ဆိုတာ radius 0.5/1.0/1.5 ရလဒ်သုံးခုကို တူညီတဲ့အလေးချိန်နဲ့ ပျမ်းမျှယူထားတာပါ။ Seed 42 ကို ကြိုတင်သတ်မှတ်ထားပြီး အကောင်းဆုံး seed ကို နောက်မှ ရွေးထားတာ မဟုတ်ပါဘူး။

## Paired exploratory intervals: mean blur macro-F1

| Comparison | Difference | 95% interval | Conditional interpretation |
| --- | ---: | --- | --- |
| blur_ce minus clean_continue | +0.30022 | [+0.29233, +0.30828] | positive difference |
| blur_consistency minus blur_ce | +0.01306 | [+0.01047, +0.01563] | positive difference |
| blur_consistency minus source_original | +0.31328 | [+0.30517, +0.32157] | positive difference |

Intervals are in raw F1 units, conditional on selected checkpoints. There are 10,000 paired image-row draws, seed 42. They omit training and model-selection uncertainty; the same validation set selected checkpoints. Bonferroni intervals for the three comparisons are included in the CSV. These are exploratory, not confirmatory results.

## Class recalls under blur: primary seed 42

| Training | Blur radius | Accuracy | FAKE recall | REAL recall | Predicted REAL |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean_continue | 0.5 | 79.01% | 57.45% | 99.56% | 71.74% |
| blur_ce | 0.5 | 92.96% | 89.36% | 96.38% | 54.54% |
| blur_consistency | 0.5 | 93.45% | 90.87% | 95.90% | 53.55% |
| source_original | 0.5 | 79.01% | 57.45% | 99.56% | 71.74% |
| mobilenet | 0.5 | 91.54% | 84.24% | 98.50% | 58.12% |
| clean_continue | 1.0 | 57.08% | 12.63% | 99.44% | 93.55% |
| blur_ce | 1.0 | 89.78% | 89.45% | 90.10% | 51.28% |
| blur_consistency | 1.0 | 91.03% | 91.82% | 90.28% | 50.22% |
| source_original | 1.0 | 57.08% | 12.63% | 99.44% | 93.55% |
| mobilenet | 1.0 | 67.71% | 36.51% | 97.46% | 80.88% |
| clean_continue | 1.5 | 61.07% | 25.51% | 94.96% | 84.97% |
| blur_ce | 1.5 | 86.78% | 83.45% | 89.96% | 54.14% |
| blur_consistency | 1.5 | 88.92% | 87.64% | 90.14% | 52.18% |
| source_original | 1.5 | 61.07% | 25.51% | 94.96% | 84.97% |
| mobilenet | 1.5 | 65.30% | 45.34% | 84.32% | 69.84% |

## Selected checkpoints

| Strategy | Seed | Selected epoch | Epochs completed | Clean accuracy floor |
| --- | ---: | ---: | ---: | ---: |
| clean_continue | 42 | 0 | 5 | 94.59% |
| clean_continue | 43 | 0 | 5 | 94.72% |
| clean_continue | 44 | 0 | 5 | 94.45% |
| blur_ce | 42 | 5 | 10 | 94.59% |
| blur_ce | 43 | 7 | 12 | 94.72% |
| blur_ce | 44 | 9 | 14 | 94.45% |
| blur_consistency | 42 | 11 | 15 | 94.59% |
| blur_consistency | 43 | 14 | 15 | 94.72% |
| blur_consistency | 44 | 13 | 15 | 94.45% |

Epoch 0 means the original source checkpoint was retained. All trainable weights were eligible for updating; the architecture and number of parameters are unchanged. `clean_continue` uses the same two-view CE exposure and optimizer-step budget but two clean copies. `blur_ce` and `blur_consistency` use identical radii/shuffle schedules on shared epochs; different selected epochs/stopping times remain a limitation.

Training plots show averaged two-view training CE versus balanced clean/blur validation CE. Training accuracy averages both supervised views; plotted validation accuracy is clean-only. Full training objective, cosine distance and symmetric KL are recorded separately in history.csv.

## All-seed variation

| Strategy | Seeds | Mean clean accuracy | SD | Mean blur macro-F1 | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean_continue | 3 | 95.59% | 0.00133 | 0.6298 | 0.02922 |
| blur_ce | 3 | 95.31% | 0.00265 | 0.9001 | 0.00175 |
| blur_consistency | 3 | 95.09% | 0.00260 | 0.9125 | 0.00222 |
| source_original | 3 | 95.59% | 0.00133 | 0.6298 | 0.02922 |

SDs are sample SDs across matched source/model-training seeds, not confidence intervals. The original MobileNet is a single-seed reference with different architecture/training.

The original test was already examined in the earlier study. This adapts to known blur severities within the training range and uses blurred validation for selection; no generalization to unseen corruptions or generators is established. JPEG was not augmented and its full results remain in the condition table. No new test images were loaded or evaluated. Source checkpoints, original reports and final PDF were preserved.

Independent verification checked 91 condition rows, 9 checkpoint selections, clean floors, paired schedules and interval quantiles.

Full run: `results/blur_adaptation/20261127_064735_876332`. [Protocol](BLUR_ADAPTATION_PLAN.md).

![Validation comparison](../results/figures/blur_adaptation_robustness.png)

Training uses [paired consistency ideas from DCPT](https://arxiv.org/abs/2604.10102), with our stated weights and selection policy; this is not an exact reproduction or a novel-architecture claim.
