"""
Experiment 021: learn the Sanskrit -> Prakrit sound-change converter and measure it.

Input : data/lexicon/psm_lexicon.tsv (Sanskrit source form and Prakrit headword per entry)
Output: data/lexicon/sa2pra_rules.json (rules used by src/soundchange.py)

Held-out test: 10% of the cognate pairs (seed 0). Reported: exact-match rate and mean
phoneme edit distance, against the do-nothing baseline (Sanskrit form left unchanged).

Usage (from project root): python experiments/021_sound_change/train_converter.py
"""
import csv
import random
import re
import sys
from collections import Counter

sys.path.insert(0, "src")
from soundchange import Converter, devanagari, edit_distance, normalise_prakrit, phonemes  # noqa: E402

LEX = "data/lexicon/psm_lexicon.tsv"
OUT = "data/lexicon/sa2pra_rules.json"
WORD = re.compile(r"^[\u0905-\u0939\u093e-\u094d\u0902\u0903\u0901]+$")


def load_pairs():
    pairs, seen = [], set()
    with open(LEX, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sa, pr = r["sanskrit"].strip(), r["headword"].strip()
            if r["see"] or not WORD.match(sa) or not WORD.match(pr) or (sa, pr) in seen:
                continue
            seen.add((sa, pr))
            s, t = phonemes(sa), normalise_prakrit(phonemes(pr))
            if len(s) < 2 or len(t) < 2 or not 0.5 <= len(t) / len(s) <= 1.6:
                continue
            # The dictionary also glosses desi verbs with an unrelated Sanskrit root (दृश् for अवअक्ख).
            # Those are substitutions, not sound change: keep pairs that share most of their phonemes.
            if edit_distance(normalise_prakrit(s), t) / max(len(s), len(t)) > 0.6:
                continue
            pairs.append((s, t, sa, pr))
    return pairs


def evaluate(conv, test):
    exact = dist = base = 0
    for s, t, _, _ in test:
        h = normalise_prakrit(conv.convert_phonemes(s))
        exact += h == t
        dist += edit_distance(h, t) / max(len(t), 1)
        base += edit_distance(normalise_prakrit(s), t) / max(len(t), 1)
    n = len(test)
    return exact / n, dist / n, base / n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pairs = load_pairs()
    random.Random(0).shuffle(pairs)
    n_test = len(pairs) // 10
    test, train = pairs[:n_test], pairs[n_test:]
    conv = Converter.train([(s, t) for s, t, _, _ in train])
    ex, dist, base = evaluate(conv, test)
    same = sum(1 for s, t, _, _ in test if normalise_prakrit(s) == t) / len(test)
    print(f"cognate pairs={len(pairs)} train={len(train)} test={len(test)} {conv.stats}")
    print(f"HELD-OUT exact match: converter={ex:.3f}  unchanged Sanskrit={same:.3f}")
    print(f"HELD-OUT mean phoneme edit distance (normalised): converter={dist:.3f}  unchanged Sanskrit={base:.3f}")
    print("held-out examples (Sanskrit -> predicted | dictionary form):")
    for s, t, sa, pr in test[:14]:
        print(f"  {sa} -> {devanagari(normalise_prakrit(conv.convert_phonemes(s)))} | {devanagari(t)}")

    full = Converter.train([(s, t) for s, t, _, _ in pairs])
    full.save(OUT)
    print(f"saved {OUT} with {len(full.rules)} rules (trained on all {len(pairs)} pairs)")
    by_src = Counter()
    for (a, c), n in full.table.items():
        if a != "^" and tuple([a]) != c and n >= 60:
            by_src[(a, "".join(c) or "∅")] = n
    print("most frequent changes (source phoneme -> emission, count):")
    print("  " + ", ".join(f"{a}->{c} ({n})" for (a, c), n in by_src.most_common(40)))
    sent = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः । मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥"
    print("sample text:", sent)
    print("converted  :", full.convert_text(sent))


if __name__ == "__main__":
    main()
