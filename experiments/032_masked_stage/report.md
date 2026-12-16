# Experiment 032: a masked stage on 49k real Prakrit lines

**Date:** 2026-12-16
**Status:** closed. The masked stage trains as intended — three epochs read real Prakrit measurably better
than one — and neither dose moves translation: Uttarajjhaya +0.04 chrF++, Sattasai −0.26, both intervals
across zero.
**Experiments:** `ardhamagadhi-masked-prakrit-stage-on-49k-real-li` (run `e29dd984`, one epoch),
`masked-prakrit-stage-on-49k-real-lines` (run `579f4b43`, Sattasai), `masked-stage-3-epochs` (run `92b148cb`).
**Corpus:** `data/mono/prakrit_mono.tsv`, 49,194 lines (Exp 031).

## Question

Does reading real Prakrit in quantity, before the folds, move a system that has only ever seen the
converter's rewritten Sanskrit? Exp 031 built 49k lines of real Prakrit with every benchmark verse
removed; this is its first use.

## Design

A stage between stage 1 and the fine-tune: 15% of a line's pieces are masked and the encoder fills them in,
and one translation batch after each masked batch keeps the English-writing half in step. Denoising in the
ordinary sense is impossible, because IndicTrans2's decoder vocabulary is English and holds 69 Devanagari
pieces — the model cannot write Prakrit at all, so the monolingual side has to be scored on the encoder.

One epoch is 1,537 optimizer steps (batch 16, gradient accumulation 2); three epochs are 4,611. The stage
caches its weights by stage-1 cache plus the mono config, so the one-epoch result stays reproducible while
the three-epoch run trains from scratch.

## Result — Uttarajjhaya

| stage | one epoch | three epochs | parent (`6838d919`) |
|---|---|---|---|
| stage 1 only | 23.48 | 23.48 | 23.48 |
| stage 1b only (masked, no fine-tune) | 19.15 | **19.92** | — |
| fine-tuned pooled chrF++ | 26.63 | **26.86** | **26.83** |
| fine-tuned pooled BLEU | 6.36 | 6.37 | 6.69 |

Per fold, chrF++, masked against the parent's same fold:

| fold | parent | one epoch | three epochs |
|---|---|---|---|
| 0 | 27.36 | 27.51 | 27.20 |
| 1 | 26.42 | 25.93 | 26.42 |
| 2 | 27.54 | 27.26 | 27.87 |
| 3 | 25.45 | 25.44 | 25.88 |
| 4 | 27.35 | 27.01 | 26.92 |
| mean | 26.83 | 26.63 | 26.86 |

The masked objective itself does improve with the dose: over 4,611 steps masked loss went 9.66 → 4.66 and
masked accuracy 0.052 → 0.281 (one epoch stopped at 5.33 / 0.216), and the held-out stage-1b score rose
19.15 → 19.92 chrF++. None of that reaches the folds.

## Result — Sattasai, one epoch

| stage | masked | parent (`16528b76`) |
|---|---|---|
| stage 1 only | 20.37 | 20.39 |
| stage 1b only | 17.66 | — |
| fine-tuned pooled | **20.93** (2.19) | **21.19** (2.28) |

Per fold chrF++: 20.94/21.19, 21.33/21.57, 20.54/21.15, 20.77/21.34, 21.07/20.69 — four of five down,
mean −0.26. The run reused the cached one-epoch masked weights (same corpus, same config), so this is a
faithful second reading of the same condition on a second dialect.

## What it means

- **The dose is not the problem.** Tripling the stage takes masked accuracy from 21.6% to 28.1% and the
  stage's own translation score up by 0.77 chrF++, and the fine-tuned system does not move
  (+0.04 chrF++, 95% interval [−0.32, +0.42], 59% of 2,000 resamples favouring it — a coin flip). The
  fine-tune runs 9-12 epochs against the stage's 3, so whatever the encoder learns about reading Prakrit is
  re-specialised away before the weights reach the test verses.
- **Both corpora agree on the shape, not on the sign.** Sattasai at one epoch is −0.26 chrF++
  [−0.56, +0.04] with only 4.5% of resamples favouring it; Uttarajjhaya at one epoch is −0.19 [−0.51, +0.15].
  The two together say the stage costs a little at worst and buys nothing at best, over 1,459 held-out verses.
- **The masked stage does cost the model its direct translation ability** (23.48 → 19.92 before any
  fine-tuning, 20.37 → 17.66 on Sattasai) and fine-tuning recovers all of it and no more. That is the
  expected shape when an auxiliary objective moves the encoder somewhere translation does not need.
- Therefore this corpus, in this form, is not the lever. Exp 031's 49k lines stay useful, but a stage that
  reads them without writing them cannot pass the reading on; a stage that makes the model *produce* Prakrit
  (back-translation into the corpus, or self-training on translated verses) puts the corpus where the
  gradient reaches the output side.

## Cost

Idle node2: masked stage 46.0 min for three epochs (one epoch: 15 min), stage-1 pass 6.0 min, total 80.2
min. The same protocol on contended node1 ran 202.6 min in round 6's first attempt, with the stage-1b scoring
pass alone at 98.0 min: the masked model writes long, repetitive output that beam search does not finish
quickly. Sattasai's identical one-epoch protocol took 87.9 min on node1 with a 10.3 min stage-1b pass.

## Reproduce

`bash scripts/run.sh` on the experiment's branch, with `configs/experiment.json` as committed there:
`{"mono": {"epochs": 3, "mask_prob": 0.15, "lr": 3e-05, "batch": 16, "grad_accum": 2, "mix": 1,
"trans_batch": 8, "trans_rows": 20000}}` on top of `data/cv_utt`. Per-verse hypotheses:
`artifacts/round6-utt/hyps_92b148cb.tsv` (three epochs), `hyps_e29dd984.tsv` (one epoch) and
`hyps_parent_6838d919.tsv`; Sattasai in `artifacts/round6-sattasai/`. Every stage's pooled score:
`metrics_92b148cb.json`.
