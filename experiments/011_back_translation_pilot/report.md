# Experiment 011: back-translation pilot (Hindi → Prakrit)

**Date:** 2026-11-04
**Status:** complete for the parallel and BT configs on all 5 drill folds. The zero-shot and warm-start configs were run on fold 0 only.
**Paper:** Bathla, Singla & Singla, "Back-Translation Still Matters" (arXiv:2610.18818v3)
**Scripts:** `build_mono_pool.py` (monolingual pool), `run_bt_pilot.py` (training, evaluation, scoring)
**Results:** `bt_results.jsonl` (one row per config and fold)

## Question

The paper reports that back-translation (BT) with an instruction-tuned LLM beats parallel-only fine-tuning when the target is the low-resource language. Does a scaled-down version help on our drill data, translating into Prakrit?

## Setup

- **Backbone:** IndicTrans2 indic-indic 1B with LoRA (r=16, q/v), the same stack as Exp 001–008. The paper uses LLaMA-3.2-3B.
- **Folds:** the 5 folds from Exp 008 (seed 123), so the test sets match Exp 008.
- **Seed:** drill pairs of the training folds, both directions. 20 seed pairs are held out for validation, the same for every config.
- **Monolingual pool:** 1,870 Prakrit verse lines from the GRETIL Vajjalagga. The source is romanized, so `build_mono_pool.py` transliterates it to Devanagari with a heuristic converter. Its error rate is not measured.
- **BT:** 3 cycles. Each cycle draws 1,000 pool sentences, generates pivots with the current model (greedy), and trains pivot → sentence. One supervised step after every 4 BT steps (the paper's r=4).
- **Parallel:** 8 epochs of supervised training on the seed, both directions.
- **Evaluation:** Hindi → Prakrit on the held-out fold, beam 5, repetition penalty 1.3, no-repeat 3-gram. Raw decoded text is scored against the raw drill references.

## Results

Pooled over the 5 folds, n=267 test pairs (Hindi → Prakrit):

| Config | BLEU | chrF++ | Notes |
|---|---|---|---|
| Parallel-only | **0.81** | **25.61** | Seed only |
| BT (from scratch) | 0.12 | 10.55 | Pivots from the untrained model in cycle 0 |

Per fold (BLEU / chrF++):

| Fold | Parallel | BT |
|---|---|---|
| 0 | 0.88 / 23.20 | 0.33 / 9.29 |
| 1 | 1.60 / 23.57 | 0.40 / 10.64 |
| 2 | 0.97 / 22.31 | 0.36 / 10.44 |
| 3 | 2.31 / 27.43 | 0.44 / 11.35 |
| 4 | 2.41 / 32.18 | 0.48 / 11.08 |

Fold 0 only:

| Config | BLEU | chrF++ |
|---|---|---|
| Zero-shot | 0.22 | 9.16 |
| BT warm-started from parallel | 0.65 | 16.78 |

BT loses on every fold. The warm-start variant (seed training first, then BT cycles) recovers part of the gap on fold 0 but is still below parallel-only.

## Interpretation

- The paper's gain does not appear in this setup. The paper's setup differs in backbone (LLM vs. IndicTrans2), monolingual scale (40K vs. 1,870 sentences), and BT direction coverage (both directions vs. Prakrit only).
- The validation loss ends higher for BT (fold 0: 5.03 vs 3.16 for parallel). The BT updates pull the model away from the drill domain, so the monolingual text is not helping this model.
- The pool is noisy. It is transliterated Vajjalagga verse, not drill-style sentences, and the converter has no reference check.

## Deviations from the paper

1. IndicTrans2 instead of an LLM.
2. One adapter for both directions. The model has no Prakrit tag, so `san_Deva` stands in for Prakrit.
3. BT only into Prakrit. No Hindi monolingual pool was available.
4. Pivots are greedy and refreshed once per cycle. The paper generates them on the fly with beam search or sampling.
5. Fixed training budget with no checkpoint selection.

## Caveats

- 54 test pairs per fold. The per-fold gaps are consistent, but the absolute scores are low for both configs.
- The pool is about 1,870 lines, far smaller than the paper's 40K per language.
- Hypotheses and references are not compared under the same postprocessing. The IndicProcessor postprocess call deadlocked on the second batch in this environment, so generation uses raw decoded text. The references are raw TSV text too, so the comparison is fair, but Exp 001–008 numbers used a different decode path.
- Parallel-only numbers here are for Hindi → Prakrit. Exp 008 scored Prakrit → Hindi, so the two are not comparable.

## Next steps (not run)

1. Check the transliterated pool against a reference Devanagari sample before trusting it.
2. Add a Hindi monolingual pool so BT covers both directions, as in the paper.
3. Use beam-decoded pivots, which the paper found better.
4. Try BT on a stronger backbone before concluding that BT doesn't help on this task.
