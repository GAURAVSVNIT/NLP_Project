"""
Prakrit -> Sanskrit at the character (phoneme) level: a small monotone phrase-based SMT system.

The sound-change converter (soundchange.py) maps Sanskrit to Prakrit with deterministic rules.
The reverse direction is ambiguous, because Prakrit merged many Sanskrit sounds (medial t, k, y
and g are all lost; n, s, z and S fall together), so it is treated as translation:

  1. the dictionary pairs are aligned phoneme by phoneme (the converter's hard-EM alignment);
  2. every span of 1-4 aligned units gives a phrase pair (Prakrit phonemes -> Sanskrit phonemes);
  3. a monotone beam search combines phrase scores with Sanskrit phoneme language models;
  4. the n-best list is reranked with weights tuned on held-out pairs, using also whether the
     candidate is an attested Sanskrit word.

This is the "SMT char to char" model: it gives each Prakrit word a likely Sanskrit source, for
(a) rewriting Prakrit input into Sanskrit spelling and (b) initialising embeddings of new
Prakrit subwords from Sanskrit ones.
"""
import math
import re
from collections import Counter, defaultdict

from soundchange import Converter, align, devanagari, normalise_prakrit, phonemes

WORD = re.compile(r"[ऀ-ॣॱ-ॿ]+")
MAX_UNITS = 4
FEATS = ["fwd", "bwd", "lm_dict", "lm_corpus", "length", "phrases", "in_vocab", "log_freq"]


class PhonemeLM:
    """Interpolated Witten-Bell n-gram model over phonemes, with word start '^' and end '$'."""

    def __init__(self, order=6):
        self.n = order
        self.c = defaultdict(Counter)
        self.memo = {}

    def train(self, words):
        """words: iterable of (phoneme list, weight)."""
        for ph, w in words:
            seq = ["^"] + list(ph) + ["$"]
            for i in range(1, len(seq)):
                for k in range(0, self.n):
                    if i - k < 0:
                        break
                    self.c[tuple(seq[i - k:i])][seq[i]] += w
        self.tot = {h: sum(c.values()) for h, c in self.c.items()}
        self.types = {h: len(c) for h, c in self.c.items()}
        self.vocab = len(self.c[()]) + 1
        return self

    def prob(self, h, w):
        key = (h, w)
        if key in self.memo:
            return self.memo[key]
        if not h:
            p = (self.c[()].get(w, 0) + 1) / (self.tot.get((), 0) + self.vocab)
        else:
            lower = self.prob(h[1:], w)
            tot = self.tot.get(h, 0)
            if tot == 0:
                p = lower
            else:
                t = self.types[h]
                p = (self.c[h].get(w, 0) + t * lower) / (tot + t)
        self.memo[key] = p
        return p

    def logp_seq(self, ph):
        seq = ["^"] + list(ph) + ["$"]
        return sum(math.log(self.prob(tuple(seq[max(0, i - self.n + 1):i]), seq[i])) for i in range(1, len(seq)))

    def logp_ext(self, hist, new):
        """log probability of the phonemes `new` after history `hist` (which starts with '^')."""
        seq, lp = list(hist), 0.0
        for p in new:
            lp += math.log(self.prob(tuple(seq[max(0, len(seq) - self.n + 1):]), p))
            seq.append(p)
        return lp


class Sanskritizer:
    def __init__(self, phrases, lm_dict, lm_corpus, vocab, weights=None):
        self.phrases = phrases            # Prakrit key (tuple, may start with '^' / end with '$') -> [(sa, fwd, bwd)]
        self.max_key = max(len(k) for k in phrases)
        self.lm_dict, self.lm_corpus = lm_dict, lm_corpus
        self.vocab = vocab                # Sanskrit phoneme tuple -> corpus frequency
        self.w = weights or {"fwd": 1.0, "bwd": 0.5, "lm_dict": 0.5, "lm_corpus": 0.5, "length": 0.0,
                             "phrases": 0.0, "in_vocab": 2.0, "log_freq": 0.0}

    # -- training ----------------------------------------------------------------------------------
    @classmethod
    def train(cls, pairs, corpus_words, top=12, inflected=0, inflected_weight=0.3):
        """pairs: (Sanskrit phonemes, normalised Prakrit phonemes); corpus_words: Counter of Sanskrit words.
        inflected: number of frequent corpus words whose converted (inflected) forms are added as
        extra phrase-extraction pairs, so that word endings such as -anam / -anaM are covered;
        they count `inflected_weight` each, the dictionary pairs 1."""
        conv = Converter.train(pairs)
        table, totals = conv.table, Counter()
        for (a, _), n in table.items():
            totals[a] += n

        def logp(a, chunk):
            return math.log((table.get((a, chunk), 0) + 0.05) / (totals.get(a, 0) + 0.05 * 60))

        extra = []
        if inflected:
            for w, _ in corpus_words.most_common(inflected):
                s = phonemes(w)
                t = normalise_prakrit(phonemes(conv.convert_word(w)))
                if len(s) >= 2 and t:
                    extra.append((s, t, inflected_weight))
        counts = Counter()
        for s, t, wt in [(s, t, 1.0) for s, t in pairs] + extra:
            ch, _ = align(s, t, logp)
            if ch is None:
                continue
            units = list(zip(["^"] + list(s), ch))
            for i in range(len(units)):
                for j in range(i + 1, min(len(units), i + MAX_UNITS) + 1):
                    sa = tuple(u[0] for u in units[i:j] if u[0] != "^")
                    pr = tuple(x for u in units[i:j] for x in u[1])
                    if not pr:
                        continue
                    counts[(pr, sa)] += wt                                 # anywhere in a word
                    start, end = i == 0 or (i == 1 and not units[0][1]), j == len(units)
                    if start:
                        counts[(("^",) + pr, sa)] += wt
                    if end:
                        counts[(pr + ("$",), sa)] += wt
        # Every phoneme may stay as it is (or undo a spelling merger), so no input is undecodable.
        for p in {x for (pr, _) in counts for x in pr if x not in ("^", "$")}:
            counts[((p,), (p,))] += 0.5
        for pr, sa in [(("N",), ("n",)), (("s",), ("z",)), (("s",), ("S",))]:
            counts[(pr, sa)] += 0.5
        # Word endings of inflected forms, which dictionary stems never show (the converter's
        # terminal rules, reversed): -o < -aH, -M < -m, a final long vowel < vowel + visarga.
        for pr, sa in [(("o", "$"), ("a", "H")), (("M", "$"), ("m",)), (("M", "$"), ("M",)),
                       (("I", "$"), ("i", "H")), (("U", "$"), ("u", "H")), (("A", "$"), ("A", "H"))]:
            counts[(pr, sa)] += 2
        counts[(("^",), ())] += 1
        counts[(("$",), ())] += 1
        by_pr, by_sa = Counter(), Counter()
        for (pr, sa), n in counts.items():
            by_pr[pr] += n
            by_sa[sa] += n
        phrases = defaultdict(list)
        for (pr, sa), n in counts.items():
            phrases[pr].append((sa, math.log(n / by_pr[pr]), math.log(n / by_sa[sa]) if sa else 0.0))
        for pr in phrases:
            phrases[pr] = sorted(phrases[pr], key=lambda x: -x[1])[:top]
        lm_dict = PhonemeLM().train((s, 1.0) for s, _ in pairs)
        vocab = {}
        for w, n in corpus_words.items():
            vocab[tuple(phonemes(w))] = vocab.get(tuple(phonemes(w)), 0) + n
        lm_corpus = PhonemeLM().train((ph, 1.0 + math.log(n)) for ph, n in vocab.items())
        for s, _ in pairs:
            vocab.setdefault(tuple(s), 1)
        model = cls(dict(phrases), lm_dict, lm_corpus, vocab)
        model.conv = conv
        return model

    # -- decoding ----------------------------------------------------------------------------------
    def features(self, sa, fwd, bwd, nphr):
        freq = self.vocab.get(tuple(sa), 0)
        return {"fwd": fwd, "bwd": bwd, "lm_dict": self.lm_dict.logp_seq(sa), "lm_corpus": self.lm_corpus.logp_seq(sa),
                "length": len(sa), "phrases": nphr, "in_vocab": float(freq > 0), "log_freq": math.log(1 + freq)}

    def nbest(self, t, n=30, beam=24):
        """Candidate Sanskrit phoneme sequences for normalised Prakrit phonemes t, with features."""
        u = ["^"] + list(t) + ["$"]
        stacks = [[] for _ in range(len(u) + 1)]
        stacks[0] = [(0.0, (), 0.0, 0.0, 0)]
        for pos in range(len(u)):
            stack = {}
            for h in sorted(stacks[pos], key=lambda x: -x[0])[:beam]:
                stack.setdefault(h[1], h)
            for sc, out, fwd, bwd, k in stack.values():
                hist = ("^",) + out
                for L in range(1, min(self.max_key, len(u) - pos) + 1):
                    for sa, f, b in self.phrases.get(tuple(u[pos:pos + L]), ()):
                        lm = 0.5 * (self.lm_dict.logp_ext(hist, sa) + self.lm_corpus.logp_ext(hist, sa))
                        stacks[pos + L].append((sc + f + 0.5 * b + lm, out + sa, fwd + f, bwd + b, k + 1))
        best = {}
        for sc, out, fwd, bwd, k in stacks[len(u)]:
            if out not in best or sc > best[out][0]:
                best[out] = (sc, fwd, bwd, k)
        ranked = sorted(best.items(), key=lambda x: -x[1][0])[:n]
        return [(list(out), self.features(out, fwd, bwd, k)) for out, (_, fwd, bwd, k) in ranked]

    def score(self, feats):
        return sum(self.w[k] * feats[k] for k in FEATS)

    def best(self, t, n=30):
        cands = self.nbest(t, n)
        return max(cands, key=lambda c: self.score(c[1]))[0] if cands else list(t)

    # -- text ----------------------------------------------------------------------------------------
    def word(self, w):
        ph = normalise_prakrit(phonemes(w))
        return devanagari(self.best(ph)) if ph else w

    def text(self, s):
        cache = {}
        return WORD.sub(lambda m: cache.setdefault(m.group(0), self.word(m.group(0))), s)


def tune(model, dev, grid):
    """Coordinate search of reranking weights on dev pairs; dev: list of (Prakrit phonemes, gold Sanskrit)."""
    lists = [(model.nbest(t), list(s)) for t, s in dev]

    def acc(w):
        hit = 0
        for cands, gold in lists:
            if cands and max(cands, key=lambda c: sum(w[k] * c[1][k] for k in FEATS))[0] == gold:
                hit += 1
        return hit / len(lists)

    w = dict(model.w)
    cur = acc(w)
    for _ in range(3):
        for k in FEATS:
            for v in grid:
                trial = dict(w, **{k: v})
                a = acc(trial)
                if a > cur:
                    w, cur = trial, a
    model.w = w
    oracle = sum(1 for cands, gold in lists if any(c[0] == gold for c in cands)) / len(lists)
    return w, cur, oracle

