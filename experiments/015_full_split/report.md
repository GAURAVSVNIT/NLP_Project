# Experiment 015: 10% random test split and cross-dialect training

Per Pruthwik Sir: hold out 10% of the full dataset as the test set, and try different dialect datasets.

## Setup
- Pool: combined TSV + old 100 test lines + Deshika corpus, deduped on normalised Prakrit text: 1,448 unique pairs.
- Split (seed 123): train 1,166 / val 129 / test 145 (113 Maharashtri, 32 Saman Suttam, 0 Agama). Train rows sharing English with a test row were dropped.
- Model: IndicTrans2 indic-en-1B full fine-tune, paper recipe (20 epochs, lr 1e-5, label smoothing 0.1, wd 0.01, best eval-loss checkpoint). Decode: beam 5, rep 1.3, no-repeat 3-gram.
- `run.py` env: SEED, TAG, TRAIN_DIALECTS, SKIP_ZS. Test set is always the full 145.

## Results (BLEU / chrF++)
| Training data | Seed | ALL | Maharashtri | Saman Suttam |
|---|---|---|---|---|
| none (zero-shot) | - | 1.30 / 12.42 | 1.23 / 12.52 | 1.45 / 12.00 |
| all dialects | 42 | 8.23 / 22.63 | 9.43 / 23.88 | 1.53 / 17.40 |
| all dialects | 1 | 8.94 / 23.40 | 10.38 / 25.37 | 1.05 / 15.22 |
| Maharashtri only | 42 | 8.69 / 22.29 | 10.34 / 25.45 | 0.24 / 9.59 |
| Maharashtri only | 1 | 8.09 / 21.66 | 9.52 / 24.48 | 0.28 / 10.44 |
| Saman Suttam only | 42 | 0.68 / 11.08 | 0.55 / 10.49 | 0.96 / 13.45 |

## Conclusions
- Seed noise is about 0.7 BLEU overall and about 1 BLEU on Maharashtri. Mixed vs Maharashtri-only on Maharashtri flips sign between seeds (seed 42: 9.43 vs 10.34; seed 1: 10.38 vs 9.52), so there is no real difference on Maharashtri. The single-seed bootstrap (+0.9, CI excluding 0) was misleading because it ignores training variance.
- Cross-dialect transfer does not work: Maharashtri-only training leaves Saman Suttam at 0.24-0.28 BLEU (below zero-shot).
- Saman Suttam gains from mixing (1.05-1.53 BLEU, 15-17 chrF++ vs 10 chrF++ for Maharashtri-only), but absolute scores are low and only 32 test verses exist.
- Saman Suttam alone (about 180 pairs) is too little data (0.96 BLEU).
- Agama (Ardhamagadhi) is not in the test set; it was deduped into train only.
- Numbers are not comparable to the old 100-line test (best 12.86 BLEU, paper recipe, single seed): different test set, and Deshika overlaps the old test.

## Next
More seeds (3+) for any claim of under 1 BLEU; a dialect-tagged or larger Saman Suttam/Agama corpus; per-dialect test sets of useful size.

## Update: seed 2 added (3 seeds per variant: 42, 1, 2)
| Training data | Seed 2 ALL | Seed 2 Mah. | Seed 2 Saman |
|---|---|---|---|
| all dialects | 8.87 / 22.74 | 10.32 / 24.58 | 1.01 / 15.08 |
| Maharashtri only | 8.68 / 22.29 | 10.22 / 25.28 | 0.29 / 10.28 |

Means over 3 seeds (BLEU / chrF++):
| Training data | ALL | Maharashtri | Saman Suttam |
|---|---|---|---|
| all dialects | 8.68 / 22.92 | 10.04 / 24.61 | 1.20 / 15.90 |
| Maharashtri only | 8.49 / 22.08 | 10.03 / 25.10 | 0.27 / 10.10 |

Conclusion (firm now): on Maharashtri the two are identical (10.04 vs 10.03 BLEU). Mixing neither helps nor hurts there. Mixing is what gives Saman Suttam any signal (+0.9 BLEU, +5.8 chrF++, consistent across all 3 seeds); Maharashtri-only is below zero-shot on it. So train on all dialects.
