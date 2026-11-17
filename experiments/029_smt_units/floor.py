"""chrF++ / BLEU floor: every test verse gets the same output, the most frequent English words of the
other folds' references (as many as the mean reference length). A system has to beat this to show
it translates anything.

    python experiments/029_smt_units/floor.py
"""
import csv
import re
import statistics
from collections import Counter
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[2]
for d in ["data/cv019", "data/cv_utt", "data/cv_setu"]:
    with open(ROOT / d / "verses.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    hyps, refs = [], []
    for k in sorted({r["fold"] for r in rows}):
        train = [r["english"] for r in rows if r["fold"] != k] or [r["english"] for r in rows]
        test = [r["english"] for r in rows if r["fold"] == k]
        words = Counter(w.lower() for t in train for w in re.findall(r"[A-Za-z]+", t))
        n = round(statistics.mean(len(re.findall(r"[A-Za-z]+", t)) for t in train))
        const = " ".join(w for w, _ in words.most_common(n))
        hyps += [const] * len(test)
        refs += test
    b = sacrebleu.corpus_bleu(hyps, [refs]).score
    c = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    print(f"{d}: constant output BLEU={b:.2f} chrF++={c:.2f} ({n} words: {const[:80]} ...)")
