# Prakrit MT: consolidated status

Last updated: 2026-10-11. This file is the single entry point. Each experiment's
`report.md` has the detail; the index is `README.md`.

## 1. Where the project stands

- **Best Prakrit→English:** Exp 004, LoRA on IndicTrans2 indic-en-1B: 9.81 BLEU / 25.30 chrF++ on the 100-line test.
- **Best Prakrit→Hindi on the drill domain, by cross-validation:** Exp 008, drill-only LoRA: 4.57 BLEU / 20.96 chrF++, pooled over all 267 drill pairs.
- **Best non-neural baseline:** Exp 009, tuned phrase-based SMT with copy-through off: 4.43 BLEU / 16.12 chrF++ (same folds).
- **Resolved:** the domain mix is worse on the drill domain, and the checkpoint-selection explanation is ruled out. The drill-validated run (`mixdv`, all 5 folds) scores 1.22 BLEU / 16.22 chrF++, against 1.37 / 17.74 for mix and 4.57 / 20.96 for drill-only.

## 2. Results table

BLEU / chrF++. "Copies" = outputs that are exact copies of the source.

| Exp | Direction / test | Result | Notes |
|---|---|---|---|
| 001 | PR→HI, synthetic targets | 0.56 / 8.64 fine-tuned (zero-shot 0.45 / 8.31) | Synthetic Hindi targets from opus-mt-en-hi |
| 002 | PR→HI, decoding only | 3.73 / 17.30 | repetition_penalty=1.3, no_repeat_ngram_size=3 |
| 003 | PR→HI, real gold test | 1.39 / 19.11 | Jain-prose domain does not transfer to Sattasai |
| 004 | PR→EN, 100-line test | 9.81 / 25.30 | Best English result |
| 005 | PR→HI, drill test (20) | 5.06 / 25.15 | Domain mix; 20 examples, too small to decide |
| 006 | Vajjalagga gathas | 20 pairs extracted | Data only, no model |
| 007 | PR→HI, drill test (20) | 3.71 / 20.37 | Drill-only; below domain mix on 20 examples |
| 008 | PR→HI, 5-fold CV (267) | drill 4.57 / 20.96; mix 1.37 / 17.74 | Reverses the 20-example result; mixdv (complete): 1.22 / 16.22 |
| 010 | PR→HI, narrative prose (47) | zero-shot 0.75 / 13.69; mix 0.66 / 14.92; drill 0.69 / 12.73 | No model generalizes to narrative |
| 009 | PR→HI, 5-fold CV (267) | SMT tuned, no copy: 4.43 / 16.12 | Copy-through on: 7.45 / 19.27 with 28% copies |

## 3. How to reproduce

All commands run from the project root with `.venv/Scripts/python.exe -X utf8`.

- **Exp 005 training:** `experiments/005_grammar_drills_and_domain_mix/finetune_lora_domain_mix.py`
- **Exp 007 training:** `experiments/007_grammar_drill_only/build_drill_only_dataset.py`, then `finetune_lora_drill_only.py`
- **Exp 008 cross-validation:** `sh experiments/008_drill_kfold_cv/run_all_folds.sh` (set the config list in the script first). The driver is resumable.
- **Exp 009 SMT:** `python experiments/009_phrase_smt_baseline/run_smt_cv.py [--no-copy] [--untuned]`

GPU use: one training run at a time. A training run takes about 2 minutes per fold on the RTX 4050 when the GPU and RAM are free. If training is 50 to 100 times slower than that, check for other GPU or RAM users before doing anything else.

## 4. Known problems

1. **DevLys damage in the references.** The decoded drill references contain spacing and matra errors, for example "छिपगे ा।" and "दाने ांे". Every system is scored against them, so all BLEU values are depressed, and the ranking may also be affected. This is the highest-value data fix.
2. **Copy-through inflates BLEU** for SMT. Prakrit and Hindi share tokens, so copying earns credit. Report the no-copy row.
3. **Tiny test sets.** The Exp 005/007 drill test has 20 examples and the Agama gold test has 4. Use the cross-validation numbers for decisions.
4. **Checkpoint-selection confound** in the `mix` config (Agama validation rows). Tested by `mixdv`: ruled out.
5. **Logging:** the Exp 007 eval log prints "(domain mix)" by mistake. The result files are labeled correctly.

## 5. Open items, in order

1. Clean the DevLys-damaged references and rerun Exp 008 and 009 on the cleaned set.
2. Paired bootstrap significance tests on the saved per-sentence outputs (LoRA vs SMT vs mix).
3. Align the Vajjalagga prose stories (Exp 006) to get more pairs.
4. Back-translation (the plan in `Iterative-Back-Translation-...docx`), which has no code yet.

## 6. Housekeeping

- `models/cv_008/` holds intermediate fold outputs and can be deleted once Exp 008 is final.
- `experiments/009_phrase_smt_baseline/__pycache__/` and `experiments/008_drill_kfold_cv/__pycache__/` are Python caches.
- `scripts/` duplicates scripts in `experiments/`. Pick one copy as canonical.
- `prakrit_mlm_architectures_1.md` is an identical copy of `prakrit_mlm_architectures.md`.
- A separate `run_real.py --config smoke` process (not from this project) was using GPU memory on 2026-10-11. It has since exited.

## 7. Experiments 013-015 (HPC H100 shard, 2026-11)

- 013 NLLB-200 3.3B LoRA, old 100-line test: 10.74 BLEU / 27.05 chrF++.
- 014 IndicTrans2 full FT: 10.62/25.78 (default recipe); paper recipe (20 ep, LS 0.1) 12.86/28.20, best on the old test (single seed).
- 015 new 10% random split (145 test) and cross-dialect runs: see `experiments/015_full_split/report.md`. Seed noise about 0.7 BLEU; no Maharashtri-vs-mixed difference; no transfer to Saman Suttam.
- HPC quota (500G) fills easily: delete `models/015_*` checkpoints after each run. Two-job limit per account.
- 014 paper recipe, 3 seeds on the old 100-line test: 12.86 / 12.93 / 13.20 BLEU (mean 13.00), chrF++ 28.20 / 27.90 / 28.51 (mean 28.20). Stable, so ~13.0 BLEU is the confirmed best.
- 016 NLLB-200 3.3B LoRA, paper recipe (20 ep, LS 0.1), old 100-line test: seed 1 10.04/26.66, seed 2 12.19/27.85 (mean 11.1 BLEU). Below IndicTrans2 full FT (13.00). High seed variance (2 BLEU).
- 017 NLLB-200 full FT (shard:64) was cancelled by root (admin) after 37 s; not retried yet.
- 017 NLLB-200 3.3B full FT (Adafactor, 12 ep, LS 0.1, shard:40), old 100-line test: 11.21 BLEU / 27.77 chrF++ (single seed). Same as NLLB LoRA (mean 11.1), below IndicTrans2 (13.00). NLLB route is not beating IndicTrans2.
- Note: `evaluate.load` needs the Hub; after the HF cache was cleared it crashed offline. All run.py now use `sacrebleu` directly (same scores).
- 015 3 seeds: mixed 8.68/22.92 vs Maharashtri-only 8.49/22.08 overall; identical on Maharashtri (10.04 vs 10.03 BLEU); mixed gives Saman Suttam 1.20/15.9 vs 0.27/10.1. Use all-dialect training.
- 018 leakage-cleaned pool (old test lines and near-duplicates removed from training), paper recipe, old 100-line test: seed 42 12.66/28.21, seed 1 13.73/28.55 (mean 13.20/28.38). No drop against 014 (13.00), so exact or near-duplicate leakage is not what holds the score up.

## 8. Benchmark audit (2026-11-14): read before using any number above

Re-scoring the saved outputs by subset shows the headline scores are carried by short templated sentences, not by Sattasai verses.

- **Templated rows.** Rows whose Prakrit side ends with a danda are short modern-style sentences ("अहिंसा परमो धम्मो।"), not Sattasai verses. They are 52 of the old 100 test lines, 45 of the 145 split015 test rows, and 779 of the 1,474 Deshika rows.
- **Old 100-line test, 014 paper recipe (3 seeds):** all 13.00 BLEU / 28.20 chrF++; templated 44.52 / 58.04; verses 0.70 / 17.88. NLLB (016, 017) and 018 show the same pattern (verses 0.5-0.9 BLEU).
- **split015 test, all-dialect training (3 seeds):** all 8.68 / 22.93; templated (45) 52.02 / 65.40; Sattasai verses (68) 0.82 / 16.72.
- **Saman Suttam references.** 18 of the 32 split015 Saman Suttam test references are romanised Prakrit fragments, not English (85 of 180 in train). The "mixing helps Saman Suttam" result in 015 is the model learning to transliterate: on the 14 rows with real English, mixed training scores 0.36 BLEU against 0.47 for Maharashtri-only.
- **Near-duplicates.** 21 of the 145 split015 test rows have a training row at 0.8 or higher similarity; all 21 are templated rows.

Consequence: real Sattasai verse translation is at about 0.8 BLEU / 17 chrF++ for every system so far. New experiments use a verse-only, cross-validated protocol (see the experiment tree).
