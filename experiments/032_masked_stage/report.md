# Experiment 032: a masked stage on 49k real Prakrit lines

**Date:** 2026-12-16
**Status:** first result in (Uttarajjhaya, one epoch): no gain. Sattasai (same config) and a three-epoch
variant are running.
**Experiments:** `ardhamagadhi-masked-prakrit-stage-on-49k-real-li` (run `e29dd984`),
`masked-prakrit-stage-on-49k-real-lines` (run `579f4b43`), `masked-stage-3-epochs` (run `92b148cb`).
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

One epoch is 1,537 optimizer steps (batch 16, gradient accumulation 2) and took 31 min on node1 while two
other users' jobs shared the card: masked loss 9.66 → 5.33, masked accuracy 0.052 → 0.216. Guessing one
masked piece out of a source vocabulary of ~8k pieces would be near 0%, so the stage does learn to read.

## Result — Uttarajjhaya, one epoch

| stage | BLEU | chrF++ | parent (`6838d919`) |
|---|---|---|---|
| stage 1 only | 2.31 | 23.48 | 2.31 / 23.48 |
| stage 1b only (masked, no fine-tune) | 0.46 | 19.15 | — |
| fine-tuned pooled | 6.36 | **26.63** | 6.69 / **26.83** |

Per fold, chrF++ against the parent's same fold:

| fold | parent | masked | delta |
|---|---|---|---|
| 0 | 27.36 | 27.51 | +0.15 |
| 1 | 26.42 | 25.93 | −0.49 |
| 2 | 27.54 | 27.26 | −0.28 |
| 3 | 25.45 | 25.44 | −0.01 |
| 4 | 27.35 | 27.01 | −0.34 |

## What it means

- **No gain.** Pooled −0.20 chrF++ and −0.33 BLEU, and four of five folds are down; the one that is up is
  up by less than the run-to-run spread of this benchmark (seed sd 0.18 on chrF++). This is a null result, not
  a demonstrated harm. Paired bootstrap over the 766 verses (2,000 resamples, seed 0, sacrebleu's own segment
  statistics): **−0.19 chrF++, 95% interval [−0.51, +0.15]**, and 86% of resamples favour the parent.
- **The masked stage costs the model its direct translation ability** — 23.48 → 19.15 chrF++ before any
  fine-tuning — and fine-tuning recovers all of it and no more. That is the expected shape when an auxiliary
  objective moves the encoder somewhere translation does not need, and it means the stage has to pay for
  itself in the folds, where it did not.
- The dose is small: one epoch, half of every step still spent on translation. So this says "this dose does
  not help", not "masked reading cannot help". `masked-stage-3-epochs` changes the dose and nothing else.

## Sattasai, the same stage so far

`579f4b43` reuses the same cached stage-1 and stage-1b weights: stage 1 alone 20.37 chrF++ on its 693 verses,
after the masked stage 17.66 — a −2.71 drop, the same shape as Uttarajjhaya's −4.33. Folds are running.

## Cost on a shared node

`TOTAL minutes=202.6` against 29.7 min for the same protocol on an idle node: stage-1 scoring pass 43.9 min,
stage-1b scoring pass 98.0 min, folds 10.1-15.4 min each. The stage-1b pass is the expensive one because the
masked model writes long, repetitive output that beam search does not finish quickly.

## Reproduce

`bash scripts/run.sh` on the experiment's branch, with `configs/experiment.json` as committed there:
`{"mono": {"epochs": 1, "mask_prob": 0.15, "lr": 3e-05, "batch": 16, "grad_accum": 2, "mix": 1,
"trans_batch": 8, "trans_rows": 20000}}` on top of `data/cv_utt`. Per-verse hypotheses:
`artifacts/round6-utt/hyps_e29dd984.tsv`; every stage's pooled score: `metrics_e29dd984.json`.
