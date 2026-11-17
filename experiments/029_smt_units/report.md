# Experiment 029: phrase-based SMT with word, syllable and character units (Prakrit -> English)

**Date:** 2026-11-17. **Code:** `run.py` (units, n-gram LM, monotone decoder; experiment 009's IBM 1,
symmetrisation and lexical weights), `floor.py`. **Logs:** `logs/`, outputs in `out/`.
**Why:** the supervisor asked for "SMT char to char" for Prakrit <-> Sanskrit or English. Prakrit ->
Sanskrit is experiment 027 (48.9% exact word match on held-out dictionary words). This is the English side.

Protocol: the neural models' 5 folds of real verses; Sattasai also trains on the 504 templated + 20
Agama aux rows. Weights tuned once on chrF++ over 60 dev verses from fold 0's training part.
Unseen source units are dropped. Run on the laptop CPU (pure Python, 0.3-3.6 min per setting).

## Results (pooled over all verses)

| Units (source -> target) | Sattasai BLEU / chrF++ | Uttarajjhaya BLEU / chrF++ | length vs reference |
|---|---|---|---|
| word -> word | 0.01 / 4.03 | 0.02 / 6.29 | very short |
| orthographic syllable -> word | 0.07 / 18.38 | 0.25 / 19.47 | 1.10 |
| character -> word | 0.12 / 19.19 | 0.23 / 20.94 | 1.66 |
| character -> character | 0.00 / 7.09 | 0.01 / 5.62 | 0.44 |
| **constant output** (`floor.py`) | 0.04 / 14.03 | 0.06 / 14.51 | |
| IndicTrans2, no pretraining (neural baseline) | 1.26 / 17.20 | 3.70 / 21.62 | |
| IndicTrans2, best (3-pass rewritten Sanskrit) | 2.28 / 21.19 | 6.69 / 26.83 | |

## Reading

- **chrF++ has a floor of about 14 here.** Printing the ~28 most frequent English words for every
  verse scores 14.0 / 14.5 chrF++ (15.2 on Setubandha). Every chrF++ number in the paper should be
  read against it: the neural baseline is about 3 points above the floor, the best system about 7
  (Sattasai) and 12 (Uttarajjhaya).
- **Syllable and character SMT reach chrF++ 18-21 with word salad.** Their outputs are strings of
  frequent words, up to 1.7 times longer than the references (tuning on chrF++ rewards length); BLEU
  stays at the floor (0.07-0.25 vs 0.04-0.06). They translate essentially nothing. BLEU, not chrF++
  alone, separates them from the neural systems (1.26-6.69).
- **Word units fail outright** (about 510 phrase pairs survive from ~1,200 verses; almost every test
  word is unseen and dropped), and **character -> character** produces letter strings below the floor.
- Conclusion for the paper: character-level SMT is useful between Prakrit and Sanskrit (related
  languages, same script, regular sound correspondences; experiment 027), not from Prakrit to English
  with a thousand verses.

## Limitations

Monotone decoding, no reordering model, small n-gram LM on ~1,200 references, a single tuning split.
A length penalty or BLEU tuning would shorten the salad but would not make it a translation.
