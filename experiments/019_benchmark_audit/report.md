# Experiment 019: benchmark audit and the verse-only protocol

**Date:** 2026-11-14
**Scripts:** `audit_rescore.py` (re-scores saved outputs, no model run), `build_cv_data.py` (builds `data/cv019/`)
**Raw output:** `audit_output.txt`

## Question

Do the Prakrit→English scores from Exp 004–018 measure translation of Sattasai verses?

## What the data contains

The "Sattasai" files and the Deshika corpus mix two kinds of rows, and the Saman Suttam rows are a third.

| Kind | How to recognise it | Example |
|---|---|---|
| Sattasai verse | Two half-verses joined by a comma, no final danda | `थोरंसुएहि रुण्णं …,भुअसिहरं पइणो …` |
| Templated sentence | Short modern-style sentence, Prakrit side ends with a danda | `अहिंसा परमो धम्मो।` → "Non-violence is the supreme religion." |
| Saman Suttam row | Source `kaggle_saman_suttam` | Reference is romanised Prakrit or belongs to another verse |

- Templated rows are 52 of the old 100 test lines, 45 of the 145 split015 test rows and 779 of the 1,474 Deshika rows.
- Some templated rows use Sanskrit spellings that are not Prakrit (`पंचव्रतं`), and some have modern content ("this is true environmentalism").
- 18 of the 32 split015 Saman Suttam test references are romanised Prakrit fragments. Where the reference is English, spot checks show it belongs to a different verse.
- 21 of the 145 split015 test rows have a training row at 0.8 or higher similarity. All 21 are templated rows.

## Re-scored results (BLEU / chrF++)

Old 100-line test:

| System | All (100) | Verses (48) | Templated (52) |
|---|---|---|---|
| 014 IndicTrans2 full fine-tune, 3 seeds | 13.00 / 28.20 | 0.70 / 17.88 | 44.52 / 58.04 |
| 018 leakage-cleaned pool, 2 seeds | 13.19 / 28.38 | 0.82 / 18.04 | 45.31 / 58.63 |
| 016 NLLB-200 LoRA, 2 seeds | 11.12 / 27.25 | 0.85 / 18.23 | 37.60 / 53.63 |
| 017 NLLB-200 full fine-tune, 1 seed | 11.21 / 27.77 | 0.53 / 18.69 | 40.37 / 54.71 |

split015 test, Exp 015, 3 seeds:

| Training data | All (145) | Verses (68) | Templated (45) | Saman, English ref (14) | Saman, romanised ref (18) |
|---|---|---|---|---|---|
| All dialects | 8.68 / 22.93 | 0.82 / 16.72 | 52.02 / 65.40 | 0.36 / 8.36 | 1.66 / 29.63 |
| Maharashtri only | 8.49 / 22.08 | 0.98 / 17.23 | 51.08 / 65.42 | 0.47 / 9.75 | 0.19 / 10.73 |

## Findings

- **Every headline score is carried by the templated rows.** They score 38–52 BLEU; verses score 0.5–1.0 BLEU for every system.
- **No system so far translates Sattasai verses.** IndicTrans2 and NLLB, LoRA and full fine-tuning, are all within 0.5 BLEU and 2 chrF++ of each other on verses.
- **The Exp 015 dialect result was transliteration.** Mixed training raises the romanised-reference rows to 29.63 chrF++, and does nothing on the rows with English references (0.36 against 0.47 BLEU).
- **Exp 018 stands, with a narrower meaning.** Removing near-duplicates did not lower the old-test score, but that score was never about verses.

## New protocol (`data/cv019/`)

- `verses.tsv`: 693 deduplicated Sattasai verses with a fold number (5 folds, seed 123). This is the only scored set.
- `aux_train.tsv`: 504 templated sentences and 20 Agama pairs. Training only, never scored.
- `excluded.tsv`: 1,691 dropped rows with the reason (1,460 exact duplicates, 230 Saman Suttam rows, 1 repeated translation).
- Every experiment runs 5-fold cross-validation with `src/train_eval_cv.py`, so each verse is tested once by a model that never saw it. Scores are pooled over all 693 verses.

## Limitations

- The danda rule is a heuristic. One verse with a short translation was checked by hand; no other borderline rows were found.
- All verses come from one text and one translation, so this measures Sattasai translation only.
- There is no clean second-dialect test set yet. Saman Suttam needs re-alignment from the scanned book, and only 20 Agama pairs exist.

## File inventory

- `audit_rescore.py`: re-scores the saved hypotheses of Exp 014–018 by subset.
- `audit_output.txt`: its output, the source of the tables above.
- `build_cv_data.py`: builds `data/cv019/` from the same pool as Exp 015.
