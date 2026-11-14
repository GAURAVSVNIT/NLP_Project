"""Exp 018: training pool = split015 train+val (and optionally test), minus anything overlapping the OLD 100-line test.
Overlap check on normalized Prakrit AND normalized English, plus near-duplicate check (token-set Jaccard >= 0.8 on Prakrit)."""
import csv, re
from pathlib import Path
norm = lambda s: re.sub(r"[^\w]", "", s, flags=re.U).lower()
toks = lambda s: set(re.findall(r"\w+", s.lower()))
S = Path("data/split015")
rd = lambda n: list(csv.DictReader(open(S / f"{n}.tsv", encoding="utf-8"), delimiter="\t"))
tp = [l.strip() for l in open("data/100_test_pra.txt", encoding="utf-8") if l.strip()]
te = [l.strip() for l in open("data/100_test_eng.txt", encoding="utf-8") if l.strip()]
np_, ne_ = {norm(x) for x in tp}, {norm(x) for x in te}
tt = [toks(x) for x in tp]
def clash(r):
    if norm(r["prakrit"]) in np_ or norm(r["english"]) in ne_: return "exact"
    t = toks(r["prakrit"])
    if t and any(len(t & u) / len(t | u) >= 0.8 for u in tt): return "near"
    return None
out = {}
for name in ["train", "val", "test"]:
    keep, drop = [], {}
    for r in rd(name):
        c = clash(r)
        if c: drop[c] = drop.get(c, 0) + 1
        else: keep.append(r)
    out[name] = keep
    print(name, "kept", len(keep), "dropped", drop)
tr, va = out["train"] + out["test"], out["val"]   # 145-line 015 test folded into training (old test is the eval now)
for n, rs in [("train", tr), ("val", va)]:
    with open(S.parent / f"split018_{n}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["prakrit", "english", "source", "dialect"])
        w.writerows([[r["prakrit"], r["english"], r["source"], r["dialect"]] for r in rs])
print("final train", len(tr), "val", len(va))
