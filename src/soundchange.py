"""
Sanskrit -> Prakrit sound-change converter learned from dictionary cognate pairs.

The Paia-Sadda-Mahannavo gives, for most headwords, the Sanskrit word the Prakrit word descends
from (अभिषेक -> अभिसेअ). From these pairs the module learns context-dependent rewrite rules:

  1. each word becomes a list of phonemes;
  2. pairs are aligned so that every Sanskrit phoneme emits 0-3 Prakrit phonemes (hard EM);
  3. for every Sanskrit phoneme in its context the most frequent emission is stored, with
     back-off from wide contexts to narrow ones and from phonemes to phoneme classes.

Conversion applies the most specific matching rule to each phoneme, left to right. A few
terminal rules handle Sanskrit inflected words, which the dictionary (stem forms) does not show.
"""
import json
import math
import random
import re
import zlib
from collections import Counter, defaultdict

VIRAMA = "्"
CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "G", "च": "c", "छ": "ch", "ज": "j", "झ": "jh",
        "ञ": "J", "ट": "T", "ठ": "Th", "ड": "D", "ढ": "Dh", "ण": "N", "त": "t", "थ": "th", "द": "d",
        "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
        "ल": "l", "व": "v", "श": "z", "ष": "S", "स": "s", "ह": "h", "ळ": "l"}
VOWELS = {"अ": "a", "आ": "A", "इ": "i", "ई": "I", "उ": "u", "ऊ": "U", "ऋ": "R", "ॠ": "R", "ऌ": "R",
          "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au"}
MATRAS = {"ा": "A", "ि": "i", "ी": "I", "ु": "u", "ू": "U", "ृ": "R", "ॄ": "R", "े": "e", "ै": "ai",
          "ो": "o", "ौ": "au"}
SIGNS = {"ं": "M", "ँ": "M", "ः": "H"}
VOW = {"a", "A", "i", "I", "u", "U", "R", "e", "ai", "o", "au"}
NASAL = {"G", "J", "N", "n", "m", "M"}
STOP = {"k", "kh", "g", "gh", "c", "ch", "j", "jh", "T", "Th", "D", "Dh", "t", "th", "d", "dh", "p", "ph", "b", "bh"}

INV_CONS = {v: k for k, v in CONS.items() if k != "ळ"}
INV_VOW = {"a": "अ", "A": "आ", "i": "इ", "I": "ई", "u": "उ", "U": "ऊ", "R": "ऋ", "e": "ए", "ai": "ऐ",
           "o": "ओ", "au": "औ"}
INV_MATRA = {"A": "ा", "i": "ि", "I": "ी", "u": "ु", "U": "ू", "R": "ृ", "e": "े", "ai": "ै", "o": "ो",
             "au": "ौ"}


def phonemes(word):
    """Devanagari word -> list of phonemes."""
    out, i, n = [], 0, len(word)
    while i < n:
        ch = word[i]
        if ch in CONS:
            out.append(CONS[ch])
            nxt = word[i + 1] if i + 1 < n else ""
            if nxt in MATRAS:
                out.append(MATRAS[nxt])
                i += 1
            elif nxt == VIRAMA:
                i += 1
            else:
                out.append("a")
        elif ch in VOWELS:
            out.append(VOWELS[ch])
        elif ch in SIGNS:
            out.append(SIGNS[ch])
        i += 1
    return out


def devanagari(ph):
    """List of phonemes -> Devanagari word."""
    out, i, n = [], 0, len(ph)
    while i < n:
        p = ph[i]
        if p in INV_CONS:
            out.append(INV_CONS[p])
            nxt = ph[i + 1] if i + 1 < n else None
            if nxt in VOW:
                if nxt != "a":
                    out.append(INV_MATRA[nxt])
                i += 1
            else:
                out.append(VIRAMA)
        elif p in VOW:
            out.append(INV_VOW[p])
        elif p == "M":
            out.append("ं")
        elif p == "H":
            out.append("ः")
        i += 1
    return "".join(out)


def normalise_prakrit(ph):
    """Sattasai spelling: no ya-shruti between vowels, every n written as N."""
    out = []
    for i, p in enumerate(ph):
        if p == "y" and 0 < i < len(ph) - 1 and ph[i - 1] in VOW and ph[i + 1] in VOW:
            continue
        out.append("N" if p == "n" else p)
    return out


def cls(p):
    if p in ("^", "$"):
        return p
    if p in VOW:
        return "V"
    if p in NASAL:
        return "N"
    if p in STOP:
        return "T"
    return "C"   # semivowels, sibilants, h, visarga


DEASP = {"kh": "k", "gh": "g", "ch": "c", "jh": "j", "Th": "T", "Dh": "D", "th": "t", "dh": "d",
         "ph": "p", "bh": "b"}
SAME = {"n": "N", "z": "s", "S": "s"}    # spelling-level identities: not sound changes


def fcls(p):
    """Finer class of the phoneme being rewritten, for rules that generalise across phonemes."""
    if p in VOW:
        return "V"
    if p in ("k", "c", "T", "t", "p"):
        return "P"
    if p in ("g", "j", "D", "d", "b"):
        return "B"
    if p in ("kh", "ch", "Th", "th", "ph"):
        return "Ph"
    if p in ("gh", "jh", "Dh", "dh", "bh"):
        return "Bh"
    if p in NASAL:
        return "N"
    if p in ("y", "r", "l", "v"):
        return "Y"
    if p in ("z", "S", "s"):
        return "S"
    return p


def encode_op(c, chunk):
    """Emission described relative to its source phoneme, or None when it is phoneme-specific."""
    keep = SAME.get(c, c)
    if len(chunk) == 0:
        return "DEL"
    if tuple(chunk) == (keep,):
        return "KEEP"
    if tuple(chunk) in ((keep, keep), (DEASP.get(c, "?"), c)):
        return "GEM"
    if tuple(chunk) == ("h",) and c in DEASP:
        return "H"
    return None


def apply_op(c, op):
    keep = SAME.get(c, c)
    if op == "DEL":
        return []
    if op == "GEM":
        return [DEASP.get(c, keep), keep]
    if op == "H":
        return ["h"]
    return [keep]


# ---------------------------------------------------------------------------------------------
# Alignment: every source phoneme (and the word start "^") emits a chunk of 0-3 target phonemes.
MAX_CHUNK = 3


def _init_logp(src, chunk):
    if len(chunk) == 1 and chunk[0] == src:
        return -0.2
    if len(chunk) == 0:
        return -3.0
    if len(chunk) == 1:
        same = (src in VOW) == (chunk[0] in VOW)
        return -2.5 if same else -5.0
    return -4.0 - len(chunk)


def align(s, t, logp):
    """Best chunking of target t over ['^'] + s. Returns list of chunks (tuples) or None."""
    src = ["^"] + s
    n, m = len(src), len(t)
    best = [[-math.inf] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for i in range(1, n + 1):
        lim = 2 if i == 1 else MAX_CHUNK
        for j in range(m + 1):
            for k in range(0, min(lim, j) + 1):
                prev = best[i - 1][j - k]
                if prev == -math.inf:
                    continue
                sc = prev + logp(src[i - 1], tuple(t[j - k:j]))
                if sc > best[i][j]:
                    best[i][j], back[i][j] = sc, k
    if best[n][m] == -math.inf:
        return None, -math.inf
    chunks, j = [], m
    for i in range(n, 0, -1):
        k = back[i][j]
        chunks.append(tuple(t[j - k:j]))
        j -= k
    return chunks[::-1], best[n][m]


def contexts(src, i):
    """Back-off keys for position i of src (which starts with '^'), most specific first."""
    c = src[i]
    p1 = src[i - 1] if i >= 1 else "^"
    p2 = src[i - 2] if i >= 2 else "^"
    n1 = src[i + 1] if i + 1 < len(src) else "$"
    n2 = src[i + 2] if i + 2 < len(src) else "$"
    return [
        ("5", p2, p1, c, n1, n2),
        ("4", p1, c, n1, n2),
        ("3", p1, c, n1),
        ("3c", cls(p1), c, n1, cls(n2)),
        ("2c", cls(p1), c, cls(n1), cls(n2)),
        ("1c", cls(p1), c, cls(n1)),
        ("op", cls(p1), fcls(c), cls(n1)),      # class-level rule: fires for phonemes unseen in this position
        ("2n", c, n1),
        ("0", c),
    ]


# Consonants whose regular word-initial outcome begins with a letter the dictionary dump lacks.
UNCOVERED_INITIALS = {"th", "d", "dh", "p", "ph", "b", "bh", "m", "r", "l", "v", "z", "S", "s", "h"}
MIN_COUNT = {"5": 2, "4": 2, "3": 2, "3c": 2, "2c": 2, "1c": 2, "op": 5, "2n": 2, "0": 1}


class Converter:
    def __init__(self, rules=None):
        self.rules = rules or {}   # key string -> emitted chunk (list of phonemes)

    # -- training ------------------------------------------------------------------------------
    @classmethod
    def train(cls_, pairs, iterations=5, drop_worst=0.1):
        """pairs: list of (sanskrit phonemes, prakrit phonemes)."""
        table = None

        def logp(a, chunk):
            if table is None:
                return _init_logp(a, chunk)
            tot = totals.get(a, 0)
            return math.log((table.get((a, chunk), 0) + 0.05) / (tot + 0.05 * 60))

        aligned = []
        for _ in range(iterations):
            aligned = []
            for s, t in pairs:
                ch, sc = align(s, t, logp)
                if ch is not None:
                    aligned.append((s, t, ch, sc / (len(s) + 1)))
            table, totals = Counter(), Counter()
            for s, t, ch, _ in aligned:
                for a, c in zip(["^"] + s, ch):
                    table[(a, c)] += 1
                    totals[a] += 1
        # Pairs that align badly are suppletive or mis-entered, not sound change: leave them out.
        aligned.sort(key=lambda x: -x[3])
        aligned = aligned[:int(len(aligned) * (1 - drop_worst))]
        counts = defaultdict(Counter)
        for s, t, ch, _ in aligned:
            src = ["^"] + s
            for i in range(len(src)):
                for k in contexts(src, i):
                    if k[0] == "op":
                        if i > 0:
                            counts[k][encode_op(src[i], ch[i])] += 1
                    else:
                        counts[k][ch[i]] += 1
        rules = {}
        for k, c in counts.items():
            out, n = c.most_common(1)[0]
            if sum(c.values()) < MIN_COUNT[k[0]]:
                continue
            if k[0] == "op":
                if out is not None and n / sum(c.values()) >= 0.5:
                    rules["|".join(k)] = out
            else:
                rules["|".join(k)] = list(out)
        conv = cls_(rules)
        conv.stats = {"pairs": len(pairs), "aligned_used": len(aligned), "rules": len(rules)}
        conv.table = table
        return conv

    # -- conversion ----------------------------------------------------------------------------
    def _chunks(self, src):
        """Emission for every position of src (src[0] is the word start '^')."""
        out = []
        for i in range(len(src)):
            for k in contexts(src, i):
                r = self.rules.get("|".join(k))
                if r is not None:
                    out.append(apply_op(src[i], r) if k[0] == "op" else list(r))
                    break
            else:
                out.append([] if src[i] == "^" else [SAME.get(src[i], src[i])])
        return out

    def convert_phonemes(self, s):
        s = list(s)
        if not s:
            return []
        if s[0] in UNCOVERED_INITIALS:
            # The dictionary dump stops at the letter ta, so it shows no regular word-initial
            # outcome for these consonants. Two standard laws fill the gap:
            if len(s) > 1 and s[1] in VOW:
                # a single initial consonant is kept;
                ch = self._chunks(["^"] + s)
                ch[1] = [SAME.get(s[0], s[0])]
            else:
                # an initial cluster develops like a medial one and loses its gemination.
                ch = self._chunks(["^", "a"] + s)[2:]
                flat = [x for c in ch for x in c]
                if len(flat) > 1 and (flat[0] == flat[1] or DEASP.get(flat[1]) == flat[0]):
                    flat = flat[1:]
                return flat
            return [x for c in ch for x in c]
        return [x for c in self._chunks(["^"] + s) for x in c]

    def convert_word(self, word):
        """One Sanskrit word in Devanagari -> Prakrit-like word in Devanagari."""
        s = phonemes(word)
        if not s:
            return word
        # Sanskrit word-final sounds that stem pairs never show. The stem keeps its final vowel
        # while it is converted, so the rules see the contexts they were learned in.
        final = None
        if len(s) >= 2 and s[-1] == "H" and s[-2] in VOW:
            final, s = "H", s[:-1]
        elif s[-1] in ("m", "n", "M"):
            final, s = "M", s[:-1]
        elif s[-1] not in VOW:
            s = s[:-1]                                  # Prakrit words do not end in a consonant
        out = self.convert_phonemes(s)
        if final == "H" and out and out[-1] in VOW:     # -aH -> -o, -AH -> -A, -iH -> -I, -uH -> -U
            out[-1] = {"a": "o", "i": "I", "u": "U"}.get(out[-1], out[-1])
        elif final == "M":                              # a long vowel shortens before anusvara
            if out and out[-1] in ("A", "I", "U"):
                out[-1] = out[-1].lower()
            out.append("M")
        out = normalise_prakrit(out)
        return devanagari(out)

    def convert_text(self, text):
        return re.sub(r"[ऀ-ॣॱ-ॿ]+", lambda m: self.convert_word(m.group(0)),
                      text.replace("ऽ", ""))

    # -- persistence ---------------------------------------------------------------------------
    def save(self, path):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"rules": self.rules}, f, ensure_ascii=False, sort_keys=True, indent=0)

    @classmethod
    def load(cls_, path):
        with open(path, encoding="utf-8") as f:
            return cls_(json.load(f)["rules"])


class NoiseConverter:
    """Control for the converter: the same amount of change, with none of its content.

    Each phoneme is edited with probability theta: deleted, replaced by another phoneme of its
    class, or doubled. theta is calibrated so that the mean edit distance to the Sanskrit word
    equals the real converter's. A word is always rewritten the same way (the random generator is
    seeded by the word), as it would be in a real language."""

    CLASSES = [sorted(VOW - {"ai", "au", "R"}), sorted(STOP), ["G", "J", "N", "n", "m"],
               ["y", "r", "l", "v"], ["z", "S", "s", "h"]]
    P_DELETE, P_REPLACE = 0.40, 0.55   # the rest doubles the phoneme; shares follow the converter's rules

    def __init__(self, theta, seed=0):
        self.theta, self.seed = theta, seed
        self.target = self.reached = None
        self.same_class = {}
        for c in self.CLASSES:
            for p in c:
                self.same_class[p] = [x for x in c if x != p]

    def convert_phonemes(self, s, rng):
        out = []
        for p in s:
            if p not in self.same_class or rng.random() >= self.theta:
                out.append(p)
                continue
            u = rng.random()
            if u < self.P_DELETE:
                continue
            if u < self.P_DELETE + self.P_REPLACE:
                out.append(rng.choice(self.same_class[p]))
            else:
                out.extend([p, p])
        return out

    def convert_word(self, word):
        s = phonemes(word)
        if not s:
            return word
        rng = random.Random(zlib.crc32(word.encode("utf-8")) ^ self.seed)
        out = self.convert_phonemes(s, rng)
        return devanagari(out) if out else word

    def convert_text(self, text):
        return re.sub(r"[\u0900-\u0963\u0971-\u097f]+", lambda m: self.convert_word(m.group(0)),
                      text.replace("ऽ", ""))

    @staticmethod
    def _distance(conv, words):
        d = [edit_distance(phonemes(w), phonemes(conv.convert_word(w))) / max(len(phonemes(w)), 1) for w in words]
        return sum(d) / max(len(d), 1)

    @classmethod
    def calibrated(cls, real, words, seed=0):
        """Noise converter whose mean edit distance on `words` matches the real converter's."""
        target = cls._distance(real, words)
        lo, hi = 0.0, 0.95
        for _ in range(18):
            mid = (lo + hi) / 2
            if cls._distance(cls(mid, seed), words) < target:
                lo = mid
            else:
                hi = mid
        out = cls((lo + hi) / 2, seed)
        out.target, out.reached = target, cls._distance(out, words)
        return out


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)]
