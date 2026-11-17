"""
Experiment 029: phrase-based SMT from Prakrit to English with different translation units, on the
verse benchmarks and their 5 folds (the neural models' protocol).

    python experiments/029_smt_units/run.py --data data/cv019 --src word|syllable|char --tgt word|char

Units: word (whitespace tokens), syllable (orthographic syllables: consonants up to and including
a vowel, Kunchukuttan and Bhattacharyya 2016), char (Devanagari characters). The first unit of each
word carries a word-start mark. A char target spells English letter by letter ("char to char").

Pipeline (experiment 009's components): IBM Model 1 both ways, grow-style symmetrisation, consistent
phrase extraction, p(e|f) p(f|e) and lexical weights; a Witten-Bell n-gram LM on the training
targets; monotone beam search; unseen source units are dropped (no copying into English). Feature
weights are tuned once, by coordinate search on chrF++ over a dev slice of fold 0's training
verses, and used for every fold. Training rows per fold: the other folds' verses plus the aux rows
the neural Sattasai runs use (templated and Agama rows); Uttarajjhaya has none.
"""
import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/009_phrase_smt_baseline"))
from phrase_smt import NULL, ibm1, lex_weight, symmetrize  # noqa: E402

VIRAMA, MARK = "्", "▁"
VOWEL_SIGNS = set("ािीुूृॄॅॆेैॉॊोौॢॣ")
INDEP_VOWELS = set("अआइईउऊऋॠऌएऐओऔऍऑ")
TRAILING = set("ंःँ")
CONSONANT = re.compile("[क-हक़-य़]")
EN_TOKEN = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+|[^\sA-Za-z\d]")
LIMITS = {("word", "word"): (3, 3), ("syllable", "word"): (5, 3), ("char", "word"): (8, 3), ("char", "char"): (6, 10),
          ("syllable", "char"): (4, 10), ("word", "char"): (2, 12)}
GRID = {"tm": [0.5, 1.0, 2.0], "lex": [0.0, 0.5, 1.0], "lm": [0.25, 0.5, 1.0], "word": [-0.5, 0.0, 0.5, 1.0],
        "phrase": [-1.0, -0.3, 0.0]}


def syllables(word):
    out, cur, i = [], "", 0
    while i < len(word):
        ch = word[i]
        cur += ch
        nxt = word[i + 1] if i + 1 < len(word) else ""
        if CONSONANT.match(ch) and nxt in ("़",):
            cur += nxt
            i += 1
            nxt = word[i + 1] if i + 1 < len(word) else ""
        ends = (ch in VOWEL_SIGNS or ch in INDEP_VOWELS or
                (CONSONANT.match(ch) and nxt != VIRAMA and nxt not in VOWEL_SIGNS))
        if ends:
            while i + 1 < len(word) and word[i + 1] in TRAILING:
                cur += word[i + 1]
                i += 1
            out.append(cur)
            cur = ""
        i += 1
    if cur:
        out.append(cur)
    return out


def src_units(text, unit):
    words = re.findall(r"[ऀ-ॿ]+|[^\sऀ-ॿ]", text.replace(",", " , "))
    out = []
    for w in words:
        parts = [w] if unit == "word" else (syllables(w) if unit == "syllable" else list(w))
        out += [MARK + parts[0]] + parts[1:]
    return out


def tgt_units(text, unit):
    toks = EN_TOKEN.findall(text)
    if unit == "word":
        return toks
    return [c if c != " " else MARK for c in " ".join(toks)]


def tgt_text(units, unit):
    if unit == "word":
        return re.sub(r" ([,.;:!?'])", r"\1", " ".join(units))
    return "".join(units).replace(MARK, " ").strip()


class NgramLM:
    """Interpolated Witten-Bell n-gram over tokens, with <s> and </s>."""

    def __init__(self, sents, order):
        self.n, self.c, self.memo = order, defaultdict(Counter), {}
        for toks in sents:
            seq = ["<s>"] + list(toks) + ["</s>"]
            for i in range(1, len(seq)):
                for k in range(0, order):
                    if i - k < 0:
                        break
                    self.c[tuple(seq[i - k:i])][seq[i]] += 1
        self.tot = {h: sum(c.values()) for h, c in self.c.items()}
        self.V = len(self.c[()]) + 1

    def p(self, h, w):
        key = (h, w)
        if key not in self.memo:
            if not h:
                v = (self.c[()].get(w, 0) + 1) / (self.tot[()] + self.V)
            else:
                low, tot = self.p(h[1:], w), self.tot.get(h, 0)
                v = low if not tot else (self.c[h].get(w, 0) + len(self.c[h]) * low) / (tot + len(self.c[h]))
            self.memo[key] = v
        return self.memo[key]

    def ext(self, hist, toks):
        lp, hist = 0.0, list(hist)
        for t in toks:
            lp += math.log(self.p(tuple(hist[-(self.n - 1):]), t))
            hist.append(t)
        return lp, tuple(hist[-(self.n - 1):])


class Model:
    def __init__(self, pairs, maxf, maxe, lm_order, nbest=8):
        t_fe = ibm1(pairs, iters=5)
        t_ef = ibm1([(e, f) for f, e in pairs], iters=5)
        pair_c, src_c, tgt_c, lex_sum = Counter(), Counter(), Counter(), defaultdict(float)
        for (fs, es), links in zip(pairs, symmetrize(pairs, t_fe, t_ef)):
            by_src = defaultdict(list)
            for i, j in links:
                by_src[i].append(j)
            n = len(fs)
            for i1 in range(n):
                for i2 in range(i1, min(n, i1 + maxf)):
                    tgt = [j for i in range(i1, i2 + 1) for j in by_src.get(i, ())]
                    if not tgt:
                        continue
                    j1, j2 = min(tgt), max(tgt)
                    if j2 - j1 + 1 > maxe or any(j1 <= j <= j2 and not i1 <= i <= i2 for i, j in links):
                        continue
                    f, e = tuple(fs[i1:i2 + 1]), tuple(es[j1:j2 + 1])
                    pair_c[(f, e)] += 1
                    src_c[f] += 1
                    tgt_c[e] += 1
                    lex_sum[(f, e)] += lex_weight(fs, es, links, (i1, i2), (j1, j2), t_fe)
        self.table = defaultdict(list)
        for (f, e), c in pair_c.items():
            self.table[f].append((e, math.log(c / src_c[f]) + math.log(c / tgt_c[e]),
                                  math.log(max(lex_sum[(f, e)] / c, 1e-12))))
        for f in self.table:
            self.table[f] = sorted(self.table[f], key=lambda x: -x[1])[:nbest]
        self.maxf = maxf
        self.lm = NgramLM([e for _, e in pairs], lm_order)

    def translate(self, src, w, beam=24):
        n = len(src)
        stacks = [dict() for _ in range(n + 1)]
        stacks[0][("<s>",)] = (0.0, ())
        for i in range(n):
            hyps = sorted(stacks[i].items(), key=lambda kv: -kv[1][0])[:beam]
            for hist, (sc, out) in hyps:
                moved = False
                for L in range(1, min(self.maxf, n - i) + 1):
                    for e, tm, lex in self.table.get(tuple(src[i:i + L]), ()):
                        lm, h2 = self.lm.ext(hist, e)
                        s = sc + w["tm"] * tm + w["lex"] * lex + w["lm"] * lm + w["word"] * len(e) + w["phrase"]
                        if h2 not in stacks[i + L] or s > stacks[i + L][h2][0]:
                            stacks[i + L][h2] = (s, out + e)
                        moved = True
                if not moved or (src[i],) not in self.table:      # unseen unit: drop it
                    s = sc - 3.0
                    if hist not in stacks[i + 1] or s > stacks[i + 1][hist][0]:
                        stacks[i + 1][hist] = (s, out)
        if not stacks[n]:
            return ()
        return max(stacks[n].items(), key=lambda kv: kv[1][0] + w["lm"] * self.lm.ext(kv[0], ["</s>"])[0])[1][1]


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cv019")
    ap.add_argument("--src", default="word", choices=["word", "syllable", "char"])
    ap.add_argument("--tgt", default="word", choices=["word", "char"])
    ap.add_argument("--aux", default="templated,agama")
    a = ap.parse_args()
    t0 = time.time()
    maxf, maxe = LIMITS[(a.src, a.tgt)]
    lm_order = 3 if a.tgt == "word" else 7
    verses = read(ROOT / a.data / "verses.tsv")
    aux_path = ROOT / a.data / "aux_train.tsv"
    aux = [r for r in read(aux_path) if r["subset"] in a.aux.split(",")] if aux_path.exists() else []
    prep = lambda r: (src_units(r["prakrit"], a.src), tgt_units(r["english"], a.tgt))  # noqa: E731
    name = f"{Path(a.data).name}_{a.src}2{a.tgt}"
    print(f"{name}: verses={len(verses)} aux={len(aux)} max_phrase={maxf}/{maxe} lm_order={lm_order}")

    # tune once on fold 0's training verses
    rest = [v for v in verses if v["fold"] != "0"]
    random.Random(0).shuffle(rest)
    dev, fit = rest[:60], rest[60:]
    m = Model([prep(r) for r in fit + aux], maxf, maxe, lm_order)
    dev_src, dev_ref = [prep(r)[0] for r in dev], [r["english"] for r in dev]

    def chrf(w):
        hyp = [tgt_text(m.translate(s, w), a.tgt) for s in dev_src]
        return sacrebleu.corpus_chrf(hyp, [dev_ref], word_order=2).score

    w = {"tm": 1.0, "lex": 0.5, "lm": 0.5, "word": 0.0, "phrase": -0.3}
    best = chrf(w)
    for _ in range(2):
        for k, vals in GRID.items():
            for v in vals:
                if v != w[k]:
                    s = chrf(dict(w, **{k: v}))
                    if s > best:
                        best, w = s, dict(w, **{k: v})
    print(f"tuned on {len(dev)} dev verses: chrF++={best:.2f} weights={json.dumps(w)} ({time.time() - t0:.0f}s)")

    hyps, refs, rows = [], [], []
    for k in sorted({v["fold"] for v in verses}):
        train = [v for v in verses if v["fold"] != k] + aux
        test = [v for v in verses if v["fold"] == k]
        m = Model([prep(r) for r in train], maxf, maxe, lm_order)
        hs = [tgt_text(m.translate(prep(r)[0], w), a.tgt) for r in test]
        b = sacrebleu.corpus_bleu(hs, [[r["english"] for r in test]]).score
        c = sacrebleu.corpus_chrf(hs, [[r["english"] for r in test]], word_order=2).score
        print(f"RESULT fold={k} n={len(test)} BLEU={b:.2f} chrF++={c:.2f} phrases={len(m.table)} ({time.time() - t0:.0f}s)")
        hyps += hs
        refs += [r["english"] for r in test]
        rows += [(r["id"], k, r["english"], h) for r, h in zip(test, hs)]
    b = sacrebleu.corpus_bleu(hyps, [refs]).score
    c = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    print(f"RESULT pooled {name} n={len(hyps)} BLEU={b:.2f} chrF++={c:.2f} minutes={(time.time() - t0) / 60:.1f}")
    out = ROOT / "experiments/029_smt_units/out"
    out.mkdir(exist_ok=True)
    with open(out / f"{name}.tsv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n")
        wr.writerow(["id", "fold", "reference", "hypothesis"])
        wr.writerows(rows)
    (out / f"{name}.json").write_text(json.dumps({"bleu": b, "chrfpp": c, "n": len(hyps), "weights": w,
                                                  "max_phrase": [maxf, maxe], "lm_order": lm_order}, indent=1),
                                      encoding="utf-8")
    for r, h in list(zip(refs, hyps))[:3]:
        print(f"  ref: {r[:100]}\n  hyp: {h[:100]}")


if __name__ == "__main__":
    main()
