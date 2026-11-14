"""
Experiment 019: re-score the saved outputs of Exp 014-018 by subset.

No model is run. The hypotheses come from the results files those experiments saved.
Subsets:
  verse      Gaha Sattasai verse (Prakrit side has no final danda)
  templated  short modern-style sentence (Prakrit side ends with a danda)
  saman_*    Saman Suttam rows, split by whether the reference is English at all

Usage (from project root; needs sacrebleu):
  python experiments/019_benchmark_audit/audit_rescore.py
"""
import csv
import glob
import re
import statistics
import sys
from collections import defaultdict

import sacrebleu

STOP = set("the a an of to and in is are was were he she it they you i not that this with for on his her "
           "their my your be as by but who which what when from at one all".split())


def engness(s):
    """Share of tokens that are common English function words; near 0 for romanised Prakrit."""
    w = re.findall(r"[a-z']+", s.lower())
    return (sum(1 for x in w if x in STOP) / len(w)) if w else 0.0


def templated(prakrit):
    return prakrit.rstrip().endswith("।")


def score(hyps, refs):
    return (sacrebleu.corpus_bleu(hyps, [refs]).score,
            sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)


def show(title, res):
    print(f"\n== {title} (runs: {len(next(iter(res.values())))})")
    for s, v in res.items():
        b, c = [x[0] for x in v], [x[1] for x in v]
        print(f"  {s:15s} n={v[0][2]:3d}  BLEU mean={statistics.mean(b):5.2f} (min {min(b):5.2f}, max {max(b):5.2f})"
              f"  chrF++ mean={statistics.mean(c):5.2f}")


def old_test():
    pra = [l.strip() for l in open("data/100_test_pra.txt", encoding="utf-8") if l.strip()]
    eng = [l.strip() for l in open("data/100_test_eng.txt", encoding="utf-8") if l.strip()]
    sub = ["templated" if templated(p) else "verse" for p in pra]
    print("old 100-line test:", {s: sub.count(s) for s in sorted(set(sub))})
    for pat in ["014_full_ft/results_paper_seed*.txt", "018_bigpool/results_paper_seed*.txt",
                "016_nllb_paper/results_lora_seed*.txt", "017_nllb_full/results_full_seed*.txt"]:
        res = defaultdict(list)
        for path in sorted(glob.glob(f"experiments/{pat}")):
            hyps = open(path, encoding="utf-8").read().rstrip("\n").split("\n")[1:]
            if len(hyps) != len(pra):
                print("  skipped (row count differs):", path)
                continue
            for s in ["ALL", "verse", "templated"]:
                ids = [i for i in range(len(pra)) if s == "ALL" or sub[i] == s]
                res[s].append((*score([hyps[i] for i in ids], [eng[i] for i in ids]), len(ids)))
        if res:
            show(f"old test, {pat}", res)


def split015():
    with open("data/split015/test.tsv", encoding="utf-8") as f:
        test = list(csv.DictReader(f, delimiter="\t"))

    def subset(r):
        if r["dialect"] == "maharashtri":
            return "templated" if templated(r["prakrit"]) else "verse"
        if r["dialect"] == "saman_suttam":
            return "saman_english" if engness(r["english"]) >= 0.08 else "saman_romanised"
        return r["dialect"]

    subs = [subset(r) for r in test]
    print("\nsplit015 test:", {s: subs.count(s) for s in sorted(set(subs))})
    by_variant = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob("experiments/015_full_split/results_*_seed*.txt")):
        variant = re.search(r"results_(.+)_seed\d+\.txt", path).group(1)
        body = open(path, encoding="utf-8").read().split("\n\n", 1)[1].strip().split("\n")
        rows = [l.split("\t") for l in body]
        if len(rows) != len(test):
            print("  skipped (row count differs):", path)
            continue
        hyps = [r[2] if len(r) > 2 else "" for r in rows]
        for s in ["ALL"] + sorted(set(subs)):
            ids = [i for i in range(len(test)) if s == "ALL" or subs[i] == s]
            by_variant[variant][s].append(
                (*score([hyps[i] for i in ids], [test[i]["english"] for i in ids]), len(ids)))
    for variant, res in by_variant.items():
        show(f"split015, training variant '{variant}'", res)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    old_test()
    split015()
