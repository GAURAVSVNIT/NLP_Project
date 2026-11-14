"""
Experiment 015: rebuild the Prakrit->English dataset as ONE pool and hold out a random 10% as the test set.

Per Pruthwik Sir (2026-11-06): "for now keep 10% of the full dataset as the test set; you can try
different dialect datasets as well".

Pool = our combined TSV (Sattasai + Saman Suttam + Agama) + our old 100-line test + the Deshika
(VIITPune) corpus. Rows are deduplicated on the normalized Prakrit text, so no identical verse can
land in both train and test. Training rows whose English side equals a test row's English are
also dropped (same verse, different Prakrit spelling).

Dialect label (coarse, from source):
  maharashtri  : Sattasai (existing + old test) and Deshika
  saman_suttam : Saman Suttam verses (Jain)
  agama        : Kaggle Agama parallel corpus (Ardhamagadhi)

Usage (from project root): python experiments/015_full_split/build_split.py
Writes data/split015/{train,val,test}.tsv and prints counts.
"""
import csv
import random
import re
from collections import Counter
from pathlib import Path

DATA = Path("data")
OUT = DATA / "split015"
SEED = 123
TEST_FRAC = 0.10
VAL_FRAC = 0.10  # of what remains after the test split


def norm(s):
    return re.sub(r"[^\w]", "", s, flags=re.U).lower()


def clean(s):
    return re.sub(r"\s+", " ", s.strip().strip('"').strip())


def dialect_of(source):
    if source.startswith("kaggle_saman"):
        return "saman_suttam"
    if source.startswith("kaggle_parallel"):
        return "agama"
    return "maharashtri"


def main():
    pool = []  # (prakrit, english, source), in priority order
    with open(DATA / "prakrit_english_combined.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pool.append((clean(r["prakrit"]), clean(r["english"]), r["source"]))
    pra = [l.strip() for l in open(DATA / "100_test_pra.txt", encoding="utf-8") if l.strip()]
    eng = [l.strip() for l in open(DATA / "100_test_eng.txt", encoding="utf-8") if l.strip()]
    pool += [(clean(p), clean(e), "sattasai_old_test") for p, e in zip(pra, eng)]
    with open(DATA / "deshika_prakrit_translation.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pool.append((clean(r["prakrit"]), clean(r["english"]), "deshika"))

    seen, rows = set(), []
    for p, e, s in pool:
        k = norm(p)
        if not p or not e or not k or k in seen:
            continue
        seen.add(k)
        rows.append((p, e, s, dialect_of(s)))
    print(f"pool={len(pool)} after dedup={len(rows)}")

    rng = random.Random(SEED)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_test = round(TEST_FRAC * len(rows))
    test = [rows[i] for i in idx[:n_test]]
    rest = [rows[i] for i in idx[n_test:]]
    n_val = round(VAL_FRAC * len(rest))
    val, train = rest[:n_val], rest[n_val:]

    test_eng = {norm(e) for _, e, _, _ in test}
    before = len(train)
    train = [r for r in train if norm(r[1]) not in test_eng]
    val = [r for r in val if norm(r[1]) not in test_eng]
    print(f"dropped {before - len(train)} train rows sharing English with a test row")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rs in [("train", train), ("val", val), ("test", test)]:
        with open(OUT / f"{name}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["prakrit", "english", "source", "dialect"])
            w.writerows(rs)
        print(name, len(rs), dict(Counter(r[3] for r in rs)))


if __name__ == "__main__":
    main()
