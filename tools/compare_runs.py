"""
Compare two finished runs on the same verses: pooled scores and a paired bootstrap of the difference.

Each run log ends with a block "=== HYPS BEGIN ... === / id<TAB>fold<TAB>hypothesis / === HYPS END ===".
References come from the cross-validation file, so both runs are scored against the same text.

Usage (needs sacrebleu):
  python tools/compare_runs.py <log A> <log B> [--verses data/cv019/verses.tsv] [--samples 1000]
Prints BLEU and chrF++ for A and B, the difference B - A, and its 95% bootstrap interval.
"""
import argparse
import csv
import random
import sys

import sacrebleu


def hyps(path):
    out, on = {}, False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("=== HYPS BEGIN"):
                on = True
            elif line.startswith("=== HYPS END"):
                on = False
            elif on:
                parts = line.split("\t", 2)
                if len(parts) == 3:
                    out[parts[0]] = parts[2]
    return out


def scores(h, r):
    return (sacrebleu.corpus_bleu(h, [r]).score, sacrebleu.corpus_chrf(h, [r], word_order=2).score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_a")
    ap.add_argument("log_b")
    ap.add_argument("--verses", default="data/cv019/verses.tsv")
    ap.add_argument("--samples", type=int, default=1000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with open(a.verses, encoding="utf-8", newline="") as f:
        ref = {r["id"]: r["english"] for r in csv.DictReader(f, delimiter="\t")}
    ha, hb = hyps(a.log_a), hyps(a.log_b)
    ids = sorted(set(ha) & set(hb) & set(ref))
    A, B, R = [ha[i] for i in ids], [hb[i] for i in ids], [ref[i] for i in ids]
    (ba, ca), (bb, cb) = scores(A, R), scores(B, R)
    print(f"verses compared: {len(ids)}")
    print(f"A: BLEU={ba:.2f} chrF++={ca:.2f}")
    print(f"B: BLEU={bb:.2f} chrF++={cb:.2f}")
    rng = random.Random(0)
    db, dc = [], []
    n = len(ids)
    for _ in range(a.samples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = scores([A[i] for i in idx], [R[i] for i in idx])
        sb = scores([B[i] for i in idx], [R[i] for i in idx])
        db.append(sb[0] - sa[0])
        dc.append(sb[1] - sa[1])
    db.sort()
    dc.sort()
    lo, hi = int(0.025 * a.samples), int(0.975 * a.samples) - 1
    print(f"B - A  BLEU  : {bb - ba:+.2f}  95% interval [{db[lo]:+.2f}, {db[hi]:+.2f}]  "
          f"share of resamples with B > A: {sum(x > 0 for x in db) / a.samples:.3f}")
    print(f"B - A  chrF++: {cb - ca:+.2f}  95% interval [{dc[lo]:+.2f}, {dc[hi]:+.2f}]  "
          f"share of resamples with B > A: {sum(x > 0 for x in dc) / a.samples:.3f}")


if __name__ == "__main__":
    main()
