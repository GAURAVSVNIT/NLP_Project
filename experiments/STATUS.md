# Prakrit MT: consolidated status

Last updated: 2026-12-16. This file is the single entry point. Each experiment's
`report.md` or `results.txt` has the detail; the index is `README.md`; the paper draft
(`paper.tex`) has every number with its significance test. **LInDA @ EACL 2027 (deadline 15 Dec 2026) is
off:** the masked-corpus line of work (round 6) is unfinished, and the draft becomes a submission for a later
venue once it settles.

Sections 1-8 are the history up to the benchmark audit of 14 Nov. **Every score before
section 8 is inflated by templated test rows: use sections 0 and 9 for current numbers.**

## 0. Where the project stands (2026-12-12)

- **Protocol:** genuine verses only, 5-fold cross-validation, pooled BLEU / chrF++, paired bootstrap
  (1,000 resamples, `tools/compare_runs.py`). Benchmarks: Sattasai, 693 Maharashtri verses (`data/cv019`);
  Uttarajjhaya, 766 Ardhamagadhi verses (`data/cv_utt`); Setubandha, 135 verses, test only (`data/cv_setu`).
- **Best system:** IndicTrans2 indic-en-1B, full fine-tune, `san_Deva` source tag, stage 1 = three passes
  over 75,161 Itihasa Sanskrit-English verses rewritten into Prakrit spelling by the learned sound-change
  converter (`src/soundchange.py`), then the 5-fold fine-tune.
  - Sattasai: **2.28 / 21.19** (seed 2: 2.08 / 21.09).
  - Uttarajjhaya: **6.69 / 26.83** (seed 2: 6.77 / 27.01).
- **Floor:** a constant string of frequent English words scores 14.0 (Sattasai) and 14.5 (Uttarajjhaya)
  chrF++ (`experiments/029_smt_units/floor.txt`).
- **What did not beat the best system:** input Sanskritisation, both views, vocabulary extension (any
  initialisation, with or without warm-up), dictionary pairs, 6 pretraining passes, dialect-matched spelling,
  phrase-based SMT. Details in section 9.

- **Plan since 14 Dec:** no LInDA submission; research continues. Next lever: the monolingual corpus of Exp 031
  (49,194 lines of real Prakrit in benchmark spelling, test verses removed), for denoising, back-translation
  and self-training.

- **Round 6 (15-16 Dec):** the first use of that corpus is a masked-piece stage (stage 1b) between
  stage 1 and the folds: the encoder fills in masked pieces of real Prakrit lines, and one translation batch
  after each masked batch keeps the reading half in step with the English-writing half. Denoising in the usual
  sense is impossible, because IndicTrans2's decoder vocabulary is English and holds 69 Devanagari pieces, so
  the model cannot write Prakrit at all. Two experiments, each a child of its dialect's best system: Sattasai
  (`masked-prakrit-stage-on-49k-real-lines`) and Uttarajjhaya (`ardhamagadhi-masked-prakrit-stage-on-49k-real-li`).
  **The stage trains and the first result is a null: Uttarajjhaya one epoch gives 26.63 chrF++ against the
  parent's 26.83, four of five folds down, and the masked model before fine-tuning falls from 23.48 to 19.15**
  (Exp 032). The paired bootstrap over the 766 verses gives -0.19 chrF++ [-0.51, +0.15], with 86% of
  resamples favouring the parent, so it is no gain rather than harm, but it is not the improvement the corpus
  was built hoping for. Sattasai shows the same shape so far: its stage 1 alone is 20.37 chrF++ and the masked
  model before fine-tuning is 17.66. The dose was the suspect: one epoch is 1,537 steps and half of every step
  is still translation, so `masked-stage-3-epochs` ran the same objective for three epochs and nothing else
  different. **It changes nothing either: 26.86 chrF++ against 26.83, +0.04 [-0.32, +0.42] over 2,000
  resamples with 59% favouring it.** The stage itself does improve with the dose — masked accuracy
  21.6% → 28.1%, masked loss 9.66 → 4.66, and the masked model before fine-tuning 19.15 → 19.92 chrF++ — so
  it is not a stage that failed to train: the reading does not survive the 9-12 fine-tune epochs that follow.
  Sattasai closes the same way, 20.93 against 21.19, -0.26 [-0.56, +0.04], four of five folds down; over
  1,459 held-out verses the stage costs a little at worst and buys nothing at best.
  **The corpus in this form is not the lever.** A stage that reads Prakrit without writing it cannot pass the
  reading on, so the corpus has to enter where the gradient reaches the output side — back-translation into
  it, or self-training on translated verses.
  `src/train_eval_cv.py` now reports stage, step and score itself with `::orx::` lines through the vendored
  `src/orx_run.py`, and keeps each stage's per-verse output, so the comparison to the parent is a saved table
  rather than a log line.

- **Round 7 (16 Dec): back-translation (Exp 033).** The stage-1 model translates 40,000 corpus lines into
  English; 15,289 pairs survive the screen (short output, loops, English/Prakrit length ratio outside
  0.3-3.0) and the model pretrains on them for one epoch before the folds. **Uttarajjhaya: 26.95 chrF++
  against 26.83, +0.12 [-0.17, +0.40], 80% of resamples favouring it.** Unlike the masked stage it does not
  hurt direct translation before fine-tuning (23.48 -> 23.22), but the gain is inside noise. **Sattasai:
  21.32 against 21.19, +0.13 [-0.13, +0.39], 83% favouring it, four of five folds up.** Same direction and
  size on both texts, neither significant. Next cheap levers: ratio ceiling ~4.0 (the kept pairs' median is
  2.38, so 3.0 drops ordinary long lines) and a second round with the fine-tuned model as teacher.

## 1. Where the project stood (2026-10-11)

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
4. Back-translation: built and first measured in Exp 033 (round 7).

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

## 9. Rounds 3-5 on the verse-only protocol (2026-11-14 to 2026-12-09)

BLEU / chrF++, 5-fold CV, seed 42 unless stated. "Sig." = 95% paired-bootstrap interval excludes 0.

| Exp | Question | Sattasai | Uttarajjhaya | Verdict |
|---|---|---|---|---|
| 019 | Baseline, no pretraining, Hindi tag / Sanskrit tag | 1.26 / 17.20; 1.11 / 17.85 | - ; 3.70 / 21.62 | Sanskrit tag better (+0.65, sig.) |
| 020 | Dictionary entries as training pairs | 1.28 / 17.93 | - | No gain |
| 021 | Stage 1 on Sanskrit, 1 pass / 3 passes | 1.39 / 19.27; 1.50 / 19.75 | 4.84 / 23.93; 5.52 / 24.92 | Helps |
| 021 | Stage 1 on randomly edited Sanskrit (control) | 1.38 / 19.19 | - | Same as plain Sanskrit |
| 021 | Stage 1 on converter-rewritten Sanskrit, 1 / 3 / 6 passes | 1.83 / 20.43; **2.28 / 21.19**; 1.95 / 21.17 | 5.89 / 25.56; **6.69 / 26.83**; - | Best; 3 passes, sig. over plain Sanskrit |
| 022 | Uttarajjhaya benchmark (Jacobi, SBE 45) | | 766 verses | Data |
| 023 | Setubandha test set (Handique) | | | 135 verses, test only |
| 024 | English->Prakrit on Choksi et al.'s setting | | | Not comparable (their test set unpublished) |
| 025 | Significance of the 3-pass results | | | `experiments/025_significance/results.txt` |
| 026 | Tokenizer fertility | 2.82 pieces/word | 2.44 | Prakrit splits more than Sanskrit (2.55) |
| 027 | Input Sanskritised by a char-level Prakrit->Sanskrit SMT | 20.50 (Sanskrit PT) | 26.13 (Sanskrit PT) | Helps plain-Sanskrit PT, below rewritten-data PT (-0.69, sig.) |
| 027 | Both views (raw + Sanskritised) | 20.88 | 26.44 | Below best (-0.31, -0.39, sig.) |
| 028 | Vocabulary +8k Prakrit pieces, no PT: random / mean / Sanskrit-grounded | 17.27 / 17.36 / 17.86 | 19.85 / 20.45 / 21.45 | Only Sanskrit-grounded is free; none beats unextended |
| 028 | +8k with 3-pass PT: random / mean / Sanskrit-grounded / rescaled / warmed up | 19.77 / 20.46 / 20.94 / 20.61 / 20.68 | - | All below unextended 21.19 |
| 029 | Phrase-based SMT, word / syllable / char units | 0.01 / 4.03 ... 0.12 / 19.19 (char) | 0.23 / 20.94 (char) | Long frequent-word strings, BLEU near the floor |
| 030 | Dialect-matched spelling: input respelled like the corpus / corpus respelled like the text | - | 6.68 / 27.08; 6.68 / 27.15 | +0.25, +0.33 chrF++, not sig.; size of the seed spread (0.18) |

Ideas checked and dropped on 9 Dec: Pali-English pretraining data (the translator asked that their work
not be used for AI); consensus decoding over runs (changes the metric, not the translation).

Code for 030's corpus respelling stays on branch `orx/ardhamagadhi-corpus-respelled-like-the-text-init`:
merging it would change `src/soundchange.py`, which is part of the stage-1 cache key, and force every later
experiment to redo the 1.5-hour stage 1.

## 10. HPC layout (SVNIT, `pruthwikmishra@172.21.0.10`)

- Partition `gpu`, two nodes, one H100 each split into 94 shards (~1019 MiB each); jobs ask `--gres=shard:24`.
  A root watchdog cancels a job whose GPU memory stays above its shards ("CANCELLED by 0"). Two jobs per account.
- **Since 2026-12-09 data and models live on `/data`**, which is NFS-exported to the nodes like `/home`:
  `~/prakrit_pp/models`, `~/prakrit_pp/data` and `~/prakrit_pp/data_ext` are symlinks to
  `/data/test-code/pruthwikmishra/prakrit_pp/` (49 GB moved; `/home` is a shared 14 TB disk at 100%).
  Code, job scripts, `.venv` (7 GB) and `orx_out` stay in `~/prakrit_pp`. Paths in `scripts/run.sh`
  (`PRAKRIT_HOME`, default `$HOME/prakrit_pp`) are unchanged. Put new model folders under `/data`, not `/home`.
- `models/stage1_cache/` holds seven 4 GB stage-1 checkpoints keyed by setup; `316431f2f5577429.pt` is the
  3-pass rewritten-Sanskrit stage 1 of the best system. `models/release/` holds the 2 GB demo model.
- Since 2026-12-09 both nodes reported an NVML driver/library mismatch. `scripts/run.sh` falls back to
  `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` on such a node. **node1 is usable again (15 Dec):** two other
  users' jobs were running there and our own masked-stage run trained on it normally, so runs no longer pass
  `--exclude node1`. node2 was blocked for nine hours on 15 Dec by a cancelled job stuck in `COMPLETING`; only an
  operator can clear that (`scontrol update nodename=node2 state=resume`), a normal user gets "Invalid user id".
  A queued job's node constraint can be changed by its owner with `scontrol update jobid=… excnodelist=`.
- **node1 is slow while other users share it (15 Dec):** the same scoring pass took 38.2 min there against 4.9 min
  on an idle node, about 7.8x, with four other jobs on the GPU. Plan HPC timings from the node that will run them,
  not from an earlier benchmark's minutes.
- **Log in with a key (15 Dec):** this machine's `id_ed25519.pub` is now in the account's `authorized_keys`, so
  `ssh` needs no password. `orx` still refuses to open an SSH session without a terminal (`connect requires a
  terminal`), so `orx compute connect ssh --host 172.21.0.10` must be run once in the user's own terminal after a
  session lapses; nothing else can restore it (`--credentials-file` accepts only token/key/Modal shapes).
