# Round 5 plan: Sanskrit-grounded embeddings and character-level SMT (17 Nov to 15 Dec 2026)

Source: the supervisor's note ("Can we generate better embeddings for new subwords? / how did you
extend the vocabulary? / SMT char 2 char / IndicTrans2") and three papers he sent: terminology
injection (Dougal and Lonsdale, LREC 2020), unsupervised MT from monolingual corpora (Lample et al.,
ICLR 2018), and LLM-generated synthetic data for low-resource MT (de Gibert et al., 2025).

Paper framing for LInDA: **one linguistic resource, three uses.** The Sanskrit-Prakrit cognate
pairs of the Paia-sadda-mahannavo give (1) training data (Sanskrit rewritten into Prakrit, done),
(2) input normalisation (Prakrit rewritten into Sanskrit by a character-level SMT model), and
(3) embeddings for new Prakrit subwords taken from their Sanskrit sources.

## Answers to the note

- **How did we extend the vocabulary?** We did not. Prakrit goes through IndicTrans2's existing
  128,000-piece source SentencePiece model. Experiment 026 measures the cost: no unknown pieces,
  verses fit in 128 tokens, but 23-29% of the pieces on Prakrit verses are single characters,
  against 13% on Sanskrit (Itihasa) and 1% on Hindi.
- **SMT char to char:** read as Prakrit <-> Sanskrit at the character level, the classic setting
  for closely related languages (Kunchukuttan and Bhattacharyya, EMNLP 2016). Built in
  `src/sanskritize.py` (experiment 027). Confirmed by the supervisor on 17 Nov: Prakrit <-> Sanskrit
  or English. The English side is experiment 029 (word / syllable / character units): it does not
  beat a constant output on BLEU, so character-level SMT is a Prakrit-Sanskrit tool here.
- **chrF++ floor:** printing the most frequent English words for every verse scores 14.0 (Sattasai),
  14.5 (Uttarajjhaya) and 15.2 (Setubandha) chrF++ (`experiments/029_smt_units/floor.py`). Report it
  beside every chrF++ number, and always report BLEU too.

## Work items

| # | Item | Where it runs | Output |
|---|------|---------------|--------|
| A | Tokeniser diagnostic (done) | laptop CPU | 026 table |
| B | Character-level Prakrit -> Sanskrit SMT: phrase table from the aligned dictionary pairs, Sanskrit phoneme LMs (dictionary + Itihasa), n-best reranking tuned on a dev split; against leaving the word unchanged and reverse lookup of attested Sanskrit words | laptop CPU | 027, held-out exact match and edit distance on the converter's test split |
| C1 | Sanskritised input, zero-shot: IndicTrans2 base on raw vs Sanskritised verses | laptop GPU | quick signal |
| C2 | Sanskritised input, 5-fold CV: source rewritten by B, stage 1 on plain Sanskrit (cached 3-pass weights) vs the current best (raw source, rewritten-Sanskrit stage 1) | HPC | node per dialect |
| C3 | Both views in training (raw + Sanskritised rows) | HPC | node |
| D1 | Vocabulary extension: K new Prakrit pieces (4k, 8k) learned from the rewritten Itihasa corpus (no test verse involved), added to model.SRC / dict.SRC, encoder embeddings resized | laptop (code), HPC (runs) | fertility after extension |
| D2 | Initialisation of the new rows: random; mean of the old pieces of the same string; **Sanskrit-grounded** (the Sanskrit span each piece came from, located through the converter's phoneme alignment in the rewritten corpus, or through B for real Prakrit words, embedded with the old pieces); optionally a similarity-weighted mix in the style of WECHSEL / FOCUS | HPC | 5-fold CV with and without stage 1 (initialisation should matter most without it) |
| E1 | Terminology injection: dictionary glosses inline in the source (different from the earlier dictionary-rows experiment, which gave no gain) | HPC | node, if time |
| E2 | LLM synthetic data: small pilot only, needs an API budget decision | - | optional |

Unsupervised MT (Lample et al.) needs large monolingual corpora on both sides; local monolingual
Prakrit is about 1,900 lines, so it is related work, not an experiment here.

## Timeline

- 17-19 Nov: A, B, C1.
- 19-24 Nov: C2, C3 on the HPC (two jobs at a time, about 45 min each with cached stage 1).
- 20-28 Nov: D1 code and laptop tests, then D2 runs (new vocabulary means stage 1 is re-run, about
  1.5-2 h per setup).
- 29 Nov-5 Dec: second seed, second dialect, paired bootstrap, E1 if time.
- 6-15 Dec: paper (new sections in paper.tex), Overleaf compile, submission.

## Risks

- Stage 1 retrains embeddings on 75k pairs, so initialisation differences may wash out; the
  no-stage-1 setting and learning curves show where they matter. A clean null result is still
  reportable.
- Errors of B propagate into C and D2; B's held-out accuracy is reported first.
- HPC runs need the user to press Connect after an app restart.
