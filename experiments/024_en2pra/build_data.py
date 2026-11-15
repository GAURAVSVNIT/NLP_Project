"""
Experiment 024: English -> Prakrit data in the setup of Choksi et al. (2026).

The paper trains on the Deshika (VIITPune) corpus (90:10 random split into train and validation)
and tests on "20 sentence pairs obtained from the PrakritNLP dataset (Jain, 2022)". The PrakritNLP
Kaggle dataset has 26 Agama passages, of which exactly 20 have an English translation; these are
taken as the test set. Scoring the paper's released model on them checks that assumption.

Output (data/en2pra/): train.tsv, val.tsv, test.tsv with columns english, prakrit.

Usage (from project root): python experiments/024_en2pra/build_data.py
"""
import csv
import json
import random
import re
from pathlib import Path

OUT = Path("data/en2pra")
SEED = 42


def clean(s):
    return re.sub(r"\s+", " ", s.replace("\r", " ").strip().strip('"').strip())


def norm(s):
    return re.sub(r"[^\w]", "", s)


def write(name, pairs):
    with open(OUT / f"{name}.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["english", "prakrit"])
        w.writerows(pairs)


def main():
    comp = json.load(open("data/archive/prakritnlp_dataset.json", encoding="utf-8"))["components"]
    test = [(clean(r["english"]), clean(r["prakrit"])) for r in comp["parallel_corpus"] if r.get("english", "").strip()]
    test_keys = {norm(p) for _, p in test} | {norm(e) for e, _ in test}

    pool = []
    with open("data/deshika_prakrit_translation.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            e, p = clean(r["english"]), clean(r["prakrit"])
            if e and p and norm(p) not in test_keys and norm(e) not in test_keys:
                pool.append((e, p))
    random.Random(SEED).shuffle(pool)
    n_train = int(len(pool) * 0.9)
    OUT.mkdir(parents=True, exist_ok=True)
    write("train", pool[:n_train])
    write("val", pool[n_train:])
    write("test", test)
    print(f"train={n_train} val={len(pool) - n_train} test={len(test)}")


if __name__ == "__main__":
    main()
