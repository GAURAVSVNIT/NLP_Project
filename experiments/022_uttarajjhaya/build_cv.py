"""
Experiment 022: cross-validation data for the Uttarajjhaya pairs, in the format of data/cv019.

Input : data/uttarajjhaya/pairs.tsv (build_pairs.py)
Output: data/cv_utt/verses.tsv     id, prakrit, english, source, fold   (5 folds, seed 123)
        data/cv_utt/aux_train.tsv  header only: this set has no training-only rows
        data/cv_utt/excluded.tsv   repeated verses that were dropped

The text repeats formulaic verses (lists of kings, refrains). A verse at 0.8 or higher similarity
to an earlier one, or with the same English, is dropped, so a repeat cannot sit in both the
training and the test fold.

Usage (from project root): python experiments/022_uttarajjhaya/build_cv.py
"""
import csv
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

SRC = Path("data/uttarajjhaya/pairs.tsv")
OUT = Path("data/cv_utt")
SEED, FOLDS, NEAR_DUP = 123, 5, 0.8


def norm(s):
    return re.sub(r"[^\w]", "", s, flags=re.U).lower()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(SRC, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    kept, keys, eng_seen, excluded = [], [], set(), []
    for r in rows:
        k, ek = norm(r["prakrit"]), norm(r["english"])
        reason = None
        if ek in eng_seen:
            reason = "same_english_as_kept_verse"
        else:
            for k2 in keys:
                sm = SequenceMatcher(None, k, k2, autojunk=False)
                if sm.real_quick_ratio() >= NEAR_DUP and sm.quick_ratio() >= NEAR_DUP and sm.ratio() >= NEAR_DUP:
                    reason = "near_duplicate_verse"
                    break
        if reason:
            excluded.append((r["id"], r["prakrit"], r["english"], reason))
            continue
        kept.append(r)
        keys.append(k)
        eng_seen.add(ek)

    order = list(range(len(kept)))
    random.Random(SEED).shuffle(order)
    fold_of = {idx: pos % FOLDS for pos, idx in enumerate(order)}

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "verses.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "prakrit", "english", "source", "fold"])
        for i, r in enumerate(kept):
            w.writerow([r["id"], r["prakrit"], r["english"], f"uttarajjhaya_lecture_{int(r['lecture']):02d}",
                        fold_of[i]])
    with open(OUT / "aux_train.tsv", "w", encoding="utf-8", newline="\n") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerow(["id", "prakrit", "english", "source", "subset"])
    with open(OUT / "excluded.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "prakrit", "english", "reason"])
        w.writerows(excluded)
    print(f"pairs={len(rows)} kept={len(kept)} folds={dict(sorted(Counter(fold_of.values()).items()))}")
    print(f"excluded={len(excluded)} reasons={dict(Counter(x[3] for x in excluded))}")
    for x in excluded[:4]:
        print("  dropped:", x[0], x[1][:70], "|", x[2][:60])


if __name__ == "__main__":
    main()
