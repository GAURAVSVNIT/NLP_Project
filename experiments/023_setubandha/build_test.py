"""
Experiment 023: a second Maharashtri test set from the Setubandha.

Source: prakrit_translations.json in github.com/samarth-gandhii/Prakrit-English-Dataset (commit
0bb8a9f), scraped from the prakrit.info reader. 135 of its rows are Setubandha verses with
K. K. Handique's English translation (Handique 2014).

The set is meant for testing only: a model tuned on the Sattasai is scored on a different
Maharashtri text. Spelling is brought in line with the Sattasai data, which the models were tuned
on: compound hyphens are removed, the half-verse danda becomes a comma, the final danda is dropped.

Output: data/cv_setu/verses.tsv     id, prakrit, english, source, fold   (5 folds, seed 123)
        data/cv_setu/aux_train.tsv  header only

Usage (from project root):
  python experiments/023_setubandha/build_test.py <path to prakrit_translations.json>
"""
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

OUT = Path("data/cv_setu")
SEED, FOLDS = 123, 5


def clean_prakrit(s):
    s = s.replace("-", "")
    s = re.sub(r"\s*॥.*$", "", s.strip())          # final double danda (and any verse number after it)
    s = re.sub(r"\s*।\s*", ",", s)                 # half-verse boundary, as in the Sattasai data
    return re.sub(r"\s+", " ", s).strip(" ,")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = json.load(open(sys.argv[1], encoding="utf-8"))
    kept, seen = [], set()
    for r in rows:
        if "Handique" not in str(r.get("Bibliography", "")) + str(r.get("BibliographyLink", "")):
            continue
        p, e = clean_prakrit(r.get("Prakrit", "")), re.sub(r"\s+", " ", r.get("English", "")).strip()
        key = re.sub(r"[^\w]", "", p)
        if not p or len(e.split()) < 4 or key in seen:
            continue
        seen.add(key)
        kept.append((p, e))
    order = list(range(len(kept)))
    random.Random(SEED).shuffle(order)
    fold_of = {idx: pos % FOLDS for pos, idx in enumerate(order)}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "verses.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "prakrit", "english", "source", "fold"])
        for i, (p, e) in enumerate(kept):
            w.writerow([f"setu_{i:03d}", p, e, "setubandha_handique", fold_of[i]])
    with open(OUT / "aux_train.tsv", "w", encoding="utf-8", newline="\n") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerow(["id", "prakrit", "english", "source", "subset"])
    print(f"verses={len(kept)} folds={dict(sorted(Counter(fold_of.values()).items()))}")
    for p, e in kept[:3]:
        print("  ", p[:110], "->", e[:110])


if __name__ == "__main__":
    main()
