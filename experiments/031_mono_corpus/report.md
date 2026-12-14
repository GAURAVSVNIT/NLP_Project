# Experiment 031: clean monolingual Prakrit corpus

**Date:** 2026-12-14
**Status:** corpus built and checked; not yet used for training.
**Script:** `build_mono.py` (uses `src/roman2deva.py`). **Output:** `build_output.txt`, `data/mono/`.

## Question

How much usable monolingual Prakrit do we have, in the same Devanagari spelling as our benchmarks, with
no test verse in it? The round-5 plan counted only the 1,870-line Vajjalagga pool of Exp 011 and missed the
97,139-line raw corpus in `data/archive/prakritnlp_text_corpus.json` (36 texts from GRETIL and Andrew
Ollett's prakrit_texts, CC BY-SA 4.0).

## Result

| File | Lines | Words | Contents |
|---|---|---|---|
| `data/mono/prakrit_mono.tsv` | 49,194 | 433,494 | Maharashtri / Jain Maharashtri 33,911 lines, Ardhamagadhi 15,283 |
| `data/mono/apabhramsha_mono.tsv` | 14,958 | 103,066 | Svayambhu's Paumacariu (GRETIL), Prakrta-paingala |
| `data/mono/overlap_removed.tsv` | 194 | | Lines dropped for overlap with a benchmark verse |

Columns: `id, text, variety, devanagari, roman`. The largest sources are Vimala's Paumacariya (16,397 lines)
and the Surasundaricariya (7,513); the Agamas give about 15,000 lines.

## What was removed

- **Benchmark texts, whole:** Gathasaptashati and Uttarajjhaya (both present twice, once per source) and
  Setubandha. They are never trained on.
- **Lines overlapping a benchmark verse:** 194 lines elsewhere that share half or more of their character
  5-grams with one benchmark verse: 138 Sattasai verses quoted in the anthologies (Vajjalagga 65,
  Gaharayanakosa 63, a few in Chappannaya and Subhasiya-gaha-samgaha) and 56 Uttarajjhaya verses repeated in other Agamas (Dasaveyaliya 32,
  Ayaranga, Isibhasiyaim, Suyagada). The threshold is
  deliberately loose: a few removed lines only share a formula with a verse.
- **Sanskrit:** Vararuci's and the Prakrta-prakasa grammars, Hemacandra's Desinamamala (Sanskrit
  commentary), and any line with a sound Prakrit lacks (ś ṣ ḥ ṛ).
- **Noise:** GRETIL header text, references (`// GāSa.1`), bracketed notes, verse numbers, lines under 3 words.
- **Duplicates:** texts held by both sources (Ayaranga, Suyagada, Dasaveyaliya, Dhurtakhyana) are deduplicated
  line by line on a normalised key per half-line, preferring Ollett's copy; lines where the two copies differ
  in wording or line breaks survive in both.

Correction to the earlier estimate (52,000 lines after "duplicates"): the GRETIL file labelled
"Pauma Chariya (Vimala Suri)" is Svayambhu's Apabhramsha Paumacariu, a different text from Vimala's Prakrit
Paumacariya in Ollett's collection. It is kept, but separately, as Apabhramsha.

## Transliteration check

The benchmark texts' own romanised copies were transliterated and matched to our Devanagari editions
(spaces and punctuation ignored):

| Text | Verses matched | Exact | CER < 5% | Mean CER |
|---|---|---|---|---|
| Sattasai | 691 / 693 | 86% | 90% | 0.047 |
| Uttarajjhaya | 765 / 766 | 94% | 95% | 0.025 |
| Setubandha | 124 / 135 | 56% | 58% | 0.187 |

The remaining differences are mostly edition readings (विनीए / विणीए, initial न / ण, कआ / कया), not
conversion errors. The Setubandha figure is lower because the romanised copy and the edition we use
differ more in their readings.

## Known limits

- Word division follows the romanised source, so a final m before a vowel is sometimes written apart
  (इमम् अवसाणं where the editions write इममवसाणं).
- Variety labels are by text: Jain Maharashtri narrative (Paumacariya, Surasundaricariya) is labelled
  Maharashtri.

## Next

Use the corpus in training: a denoising stage on real Prakrit between converter pretraining and fine-tuning;
back-translation into English; self-training with the best model. Compare each with the best system
(Sattasai 21.19, Uttarajjhaya 26.83 chrF++) by paired bootstrap.
