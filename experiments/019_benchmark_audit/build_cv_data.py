"""
Experiment 019: build the clean, verse-only cross-validation data for Prakrit -> English.

Why: the audit (audit_rescore.py, report.md) showed that earlier test sets mixed three kinds of rows:
  - genuine Gaha Sattasai verses (two half-verses joined by a comma, no final danda),
  - short templated modern-style sentences (Prakrit side ends with a danda),
  - Saman Suttam rows whose "English" side is romanised Prakrit or belongs to a different verse.
Scores were carried by the templated rows. This script separates the three.

Pool (same sources as experiments/015_full_split/build_split.py):
  data/prakrit_english_combined.tsv + data/100_test_{pra,eng}.txt + data/deshika_prakrit_translation.csv

Output (data/cv019/):
  verses.tsv     id, prakrit, english, source, fold      scored set, 5 folds (seed 123)
  aux_train.tsv  id, prakrit, english, source, subset    training-only rows (templated, agama)
  excluded.tsv   prakrit, english, source, reason        dropped rows, kept for transparency

Usage (from project root): python experiments/019_benchmark_audit/build_cv_data.py
"""
import csv
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

DATA = Path("data")
OUT = DATA / "cv019"
SEED = 123
FOLDS = 5
NEAR_DUP = 0.8  # normalised-Prakrit similarity at or above this counts as the same verse


def norm(s):
    return re.sub(r"[^\w]", "", s, flags=re.U).lower()


def clean(s):
    return re.sub(r"\s+", " ", s.replace("\r", " ").strip().strip('"').strip())


def clean_english(s):
    # Many rows carry a trailing comma left over from the source CSV ("... principle.,").
    return re.sub(r"[,\s]+$", "", clean(s))


def is_templated(prakrit):
    """Templated rows end with a danda; Sattasai rows are 'half-verse,half-verse' with no danda.
    The fallback catches a danda-less one-clause sentence (no comma and at most 7 tokens)."""
    p = prakrit.rstrip()
    if p.endswith("।") or p.endswith("॥"):
        return True
    return "," not in p and len(p.split()) <= 7


def load_pool():
    pool = []
    with open(DATA / "prakrit_english_combined.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pool.append((clean(r["prakrit"]), clean_english(r["english"]), r["source"].strip()))
    pra = [l.strip() for l in open(DATA / "100_test_pra.txt", encoding="utf-8") if l.strip()]
    eng = [l.strip() for l in open(DATA / "100_test_eng.txt", encoding="utf-8") if l.strip()]
    assert len(pra) == len(eng), (len(pra), len(eng))
    pool += [(clean(p), clean_english(e), "sattasai_old_test") for p, e in zip(pra, eng)]
    with open(DATA / "deshika_prakrit_translation.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pool.append((clean(r["prakrit"]), clean_english(r["english"]), "deshika"))
    return pool


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pool = load_pool()
    verses, aux, excluded = [], [], []
    seen = set()
    for p, e, s in pool:
        k = norm(p)
        if not p or not e or not k:
            excluded.append((p, e, s, "empty"))
            continue
        if s.startswith("kaggle_saman"):
            excluded.append((p, e, s, "saman_suttam_reference_unusable"))
            continue
        if k in seen:
            excluded.append((p, e, s, "exact_duplicate"))
            continue
        seen.add(k)
        if s.startswith("kaggle_parallel"):
            aux.append((p, e, s, "agama"))
        elif is_templated(p):
            aux.append((p, e, s, "templated"))
        else:
            verses.append((p, e, s))

    # Near-duplicate verses (same gatha in another spelling) and repeated English: keep the first.
    kept, keys, eng_seen = [], [], set()
    for p, e, s in verses:
        k, ek = norm(p), norm(e)
        if ek in eng_seen:
            excluded.append((p, e, s, "same_english_as_kept_verse"))
            continue
        dup = False
        for k2 in keys:
            sm = SequenceMatcher(None, k, k2, autojunk=False)
            if sm.real_quick_ratio() >= NEAR_DUP and sm.quick_ratio() >= NEAR_DUP and sm.ratio() >= NEAR_DUP:
                dup = True
                break
        if dup:
            excluded.append((p, e, s, "near_duplicate_verse"))
            continue
        kept.append((p, e, s))
        keys.append(k)
        eng_seen.add(ek)

    # A templated or agama row must not repeat a verse's English either.
    aux = [a for a in aux if norm(a[1]) not in eng_seen or excluded.append((*a[:3], "same_english_as_verse"))]

    order = list(range(len(kept)))
    random.Random(SEED).shuffle(order)
    fold_of = {idx: pos % FOLDS for pos, idx in enumerate(order)}

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "verses.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "prakrit", "english", "source", "fold"])
        for i, (p, e, s) in enumerate(kept):
            w.writerow([f"v{i:04d}", p, e, s, fold_of[i]])
    with open(OUT / "aux_train.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "prakrit", "english", "source", "subset"])
        for i, (p, e, s, sub) in enumerate(aux):
            w.writerow([f"a{i:04d}", p, e, s, sub])
    with open(OUT / "excluded.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["prakrit", "english", "source", "reason"])
        w.writerows(excluded)

    print(f"pool={len(pool)}")
    print(f"verses={len(kept)} folds={dict(sorted(Counter(fold_of.values()).items()))}")
    print(f"verse sources={dict(Counter(s for _, _, s in kept))}")
    print(f"aux_train={len(aux)} subsets={dict(Counter(a[3] for a in aux))}")
    print(f"excluded={len(excluded)} reasons={dict(Counter(x[3] for x in excluded))}")
    borderline = [(p, e) for p, e, _ in kept if len(e.split()) <= 12]
    print(f"verses with a short translation (<=12 words), listed for manual review: {len(borderline)}")
    for p, e in borderline:
        print(f"  {p[:90]} -> {e[:90]}")


if __name__ == "__main__":
    main()
