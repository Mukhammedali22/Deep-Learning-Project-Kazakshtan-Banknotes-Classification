# Can you trust your model outside the lab? Recognising tenge money

## Question and hypotheses

**Question:** how much does macro-F1 drop when models trained on public photos of tenge money are applied to my own phone photos, and can their confidence be trusted?

**Hypotheses (written before the experiments):** (1) a fine-tuned ResNet-18 beats a CNN trained from scratch on the phone photos; (2) both models score at least 0.05 lower in macro-F1 on the phone photos than on validation; (3) temperature scaling lowers ECE on the phone photos but does not remove all overconfidence.

## Data and method

- **11 classes:** 7 coins (1–200 ₸) and 4 banknotes (500, 1000, 5000, 10000 ₸).
- **Public data:** two Mendeley datasets, [KBID](https://data.mendeley.com/datasets/gyw87k93yb/1) (doi:10.1016/j.dib.2024.110076) and [Banknotes with Annotations](https://data.mendeley.com/datasets/dny3dgvvw8/1) (doi:10.1016/j.dib.2026.112634), 3092 train and 771 validation images. Exact copies were removed, and neighbouring shots of one series are never split between train and validation.
- **Test:** 212 of my own photos (vivo X300 FE), committed to git before training. No MD5 or dHash duplicates across train, validation and test. The public photos were also taken with phones, so the shift here means another device, backgrounds, light and angle.
- **Models:** a CNN from scratch (5 convolutional blocks, about 1M parameters, 30 epochs) and ResNet-18 with ImageNet weights (10 epochs). Input 320 px, AdamW, cosine schedule, 3 seeds each, best weights by validation macro-F1.

## Results

| Model | val macro-F1 | test macro-F1 | drop val − test [95% CI] |
|---|---|---|---|
| CNN from scratch | 0.948 ± 0.009 | 0.259 ± 0.014 | 0.689 [0.644, 0.741] |
| ResNet-18 | 0.994 ± 0.002 | 0.576 ± 0.031 | 0.418 [0.377, 0.470] |

ResNet-18 minus CNN on the test set (paired bootstrap, 2000 iterations): **+0.317, 95% CI [0.263, 0.370]**. Hypotheses 1 and 2 are confirmed.

**The errors are concentrated in coins** (share of correct answers, mean over 3 seeds):

| | coins, val | banknotes, val | coins, test | banknotes, test |
|---|---|---|---|---|
| CNN from scratch | 95.4% | 95.0% | **7.7%** | 80.5% |
| ResNet-18 | 99.3% | 99.8% | **37.5%** | 100% |

Validation alone does not show this: there coins and banknotes are recognised equally well.

## Calibration and abstention

ECE of ResNet-18 on the test set: **0.186 ± 0.053 before** temperature scaling and **0.266 ± 0.064 after**. Hypothesis 3 is **refuted**: it got worse for all three seeds. The temperature was fitted only on validation, where the model hardly makes mistakes, so T = 0.51–0.70 (below 1) and confidence went up, while on the test set it should have gone down.

<img src="results/reliability.png" width="100%">

Reliability diagram for seed 2026 (best by validation).

| threshold | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| test: coverage | 0.96 | 0.91 | 0.86 | 0.80 | 0.71 |
| test: accuracy of answered | 0.60 | 0.63 | 0.65 | 0.66 | 0.70 |

The rule "smallest threshold with accuracy ≥ 0.99 on validation" picks **0.5**. On the test set it gives only 0.60: like the temperature, the threshold does not transfer. Even at 0.9, 30% of the accepted answers are wrong, so the model is not ready for real use.

## Error analysis

86 errors of ResNet-18 (seed with the best validation), all on coins. Each got one main cause:

| Cause | Errors | Example | What may help |
|---|---|---|---|
| background | 52 | 200 ₸ on patterned fabric → 5000 ₸ | varied backgrounds in training |
| look-alike class | 15 | 10 ₸ → 5 ₸ | larger input, detect and crop the coin first |
| light | 11 | 50 ₸ on a dark surface → 20 ₸ | brightness and glare augmentation |
| angle | 8 | 50 ₸ standing on its edge → 5 ₸ | angled photos in training |
| label error | 0 | | |

Our hypothesis (not proven): public coin photos share a few backgrounds and the coin fills a small part of the frame, so the model relies on the background. Banknotes fill almost the whole frame and depend on it less.

## Negative results (seed 42)

| Experiment | val | test |
|---|---|---|
| normal fine-tuning | 0.994 | 0.546 |
| no strong augmentation | 0.992 | 0.539 |
| only the last layer trained | 0.862 | 0.422 |
| lr = 0.01 instead of 0.0001 | 0.647 | 0.199 |

**Strong augmentation gave almost nothing**: the 0.007 gap is smaller than the spread between seeds (0.031). Rotation, colour changes and cropping do not replace new backgrounds. The frozen backbone is worse because ImageNet features are not tuned to small digits and ornaments. The high learning rate destroys the pretrained weights.

## Follow-up experiments (post-hoc)

No model was trained on the test photos, but both ideas came from the test errors of the first run, so **the first run remains the main result**.

**v2: new backgrounds.** To test the background hypothesis, coins were cut out of training and web photos and pasted on programmatically generated backgrounds: 1050 images, 150 per coin ([synth.py](synth.py)). Test photos are never used for training. Same code, 3 seeds, results in `results_v2/`.

| | val macro-F1 | test macro-F1 | coins, test | banknotes, test |
|---|---|---|---|---|
| ResNet-18, main | 0.994 ± 0.002 | 0.576 ± 0.031 | 37.5% | 100% |
| ResNet-18, v2 | 0.993 ± 0.002 | **0.732 ± 0.015** | **59.5%** | 99.1% |
| CNN from scratch, v2 | 0.924 ± 0.006 | 0.348 ± 0.005 | 17.0% | 77.5% |

v2 minus main on the test set (paired bootstrap): **+0.156, 95% CI [0.116, 0.201]**, better for all three seeds. The domain drop of ResNet-18 shrinks from 0.418 to 0.261 [0.221, 0.309]. Of the 58 remaining errors (best seed) 37 are background, 11 look-alike, 6 light, 4 angle. ECE is lower than before (0.091 vs 0.186) but temperature scaling again makes it worse (0.140). At threshold 0.5 the test accuracy of answered photos is 0.76 at 0.93 coverage (main run: 0.60). This supports the background hypothesis, but v2 changed backgrounds and added web coins together. Coins are still far worse than banknotes.

**MobileNetV3-Large** (4.2M parameters, 3 seeds): val 0.987 ± 0.002, test **0.504 ± 0.033**, coins 29.6%. It is worse than ResNet-18 by 0.073 [95% CI 0.033, 0.112]: a lighter pretrained model does not help against the shift.

## Limitations

- The test set is small (17–23 photos per class), taken by one person with one phone.
- Confidence intervals cover the choice of photos, not the spread between seeds or the similarity of shots in a series.
- Validation shares backgrounds with train and therefore overstates quality.
- Error causes were judged by eye, one per photo.

**Reproduction:** `python run.py all`. All numbers come from `results/preds_*.csv` and `results/valpreds_*.csv`; the run log is `results/experiment_log.csv`.

## AI-use statement

I used Claude (Anthropic's Claude Code) throughout. **I did:** chose the topic and classes, took the 212 test photos, collected the web photos, wrote the hypotheses, chose the follow-up experiments and reviewed the results. **Claude did, under my direction:** wrote the code, ran the experiments, helped enrich the training data with the web photos I supplied (cut-outs of coins on generated backgrounds), and drafted the report and slides. The main numbers (macro-F1, bootstrap intervals, domain drop, ECE, coin and banknote accuracy) can be recomputed from the saved predictions with `python run.py metrics` and `KZT_RUN=v2 python run.py metrics`. The first also prints the v2 and MobileNet comparisons. I take responsibility for the content.
