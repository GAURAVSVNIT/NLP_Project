# Exp 033: back-translation of the 49k-line Prakrit corpus (stage 1c)

**Question.** Exp 032 showed that reading real Prakrit through a masked objective on the encoder does not
reach translation. This experiment puts the same corpus where the gradient reaches the English-writing half:
the stage-1 model (which has never seen a benchmark verse) translates the corpus into English, and the model
pretrains on those synthetic Prakrit→English pairs before the usual five folds.

**Setup** (branches `orx/back-translation-49k-prakrit-lines-through-stage` for Uttarajjhaya and `...-stage-2`
for Sattasai; code in `src/train_eval_cv.py`, `bt_pairs` / `bt_stage`):

- Teacher: the cached 3-pass sa2pra stage-1 model (`stage1_cache/316431f2f5577429.pt`).
- 40,000 of the 49,194 lines of `data/mono/prakrit_mono.tsv`, beam 4, no-repeat 3-grams, repetition penalty 1.2.
- Screen: drop output shorter than 3 words, loops (under 35% distinct words), and pairs whose
  English/Prakrit word ratio is outside 0.3-3.0.
- 15,289 pairs kept, 24,711 dropped (24,709 on ratio, 2 as too short). The kept pairs have a median ratio
  of 2.38, so the 3.0 ceiling cuts into the body of the distribution, not only the loops.
- One epoch of pretraining on the kept pairs, then the five verse-only folds unchanged.
- Decoding took 133.5 min on node2. The pairs and the stage-1c weights are cached in
  `models/stage1_cache/btp_92b9e5f09afe65f4.tsv` and `bt_92b9e5f09afe65f4.pt`, so the Sattasai twin reuses them.

## Uttarajjhaya (run 7934515f, parent 6838d919)

| | BLEU | chrF++ |
|---|---|---|
| stage 1 alone | 2.31 | 23.48 |
| after stage 1c, before fine-tuning | 2.44 | 23.22 |
| fine-tuned, pooled over 766 verses | 6.58 | **26.95** |
| parent fine-tuned | 6.69 | 26.83 |

Per fold, chrF++ against the parent: +1.21, -0.37, +0.06, -0.53, +0.23.

**Paired bootstrap** over the 766 verses (1,000 resamples): chrF++ **+0.12, 95% interval [-0.17, +0.40]**;
80% of resamples favour back-translation.

**Reading.** Unlike the masked stage, back-translation does not damage direct translation before fine-tuning
(23.48 → 23.22, against the masked stage's 23.48 → 19.15), and its final score is on the right side of the
parent. But the gain is inside the benchmark's noise, as every change since the 3-pass stage 1 has been.
The teacher is weak (stage 1 alone is 23.5 chrF++), so its English carries a lot of noise; two cheap levers
remain before giving up on this route: relax the ratio ceiling to about 4.0 (more and longer pairs), and
iterate once by using the fine-tuned model as the teacher.

## Sattasai (run 8ec54ac6, parent 16528b76)

Same cached pairs and stage-1c weights; only the folds differ (58.5 min in all).

| | BLEU | chrF++ |
|---|---|---|
| stage 1 alone | 0.83 | 20.37 |
| after stage 1c, before fine-tuning | 1.05 | 20.31 |
| fine-tuned, pooled over 693 verses | 2.27 | **21.32** |
| parent fine-tuned | 2.28 | 21.19 |

Per fold, chrF++ against the parent: +0.15, +0.25, -0.36, +0.19, +0.44.

**Paired bootstrap** over the 693 verses (1,000 resamples): chrF++ **+0.13, 95% interval [-0.13, +0.39]**;
83% of resamples favour back-translation. BLEU -0.04 [-0.36, +0.28].

## Both dialects

The two texts agree: +0.12 and +0.13 chrF++, each interval crossing zero, each with 80-83% of resamples on
the side of back-translation, and neither stage costs direct translation before fine-tuning. That is the
first use of the 49k corpus pointing the right way on both texts, but it is not yet a demonstrated gain.
The cheap next steps are the two above: a looser ratio ceiling (about 4.0) for more pairs, and a second
round with a fine-tuned model as the teacher.
