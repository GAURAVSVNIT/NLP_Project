"""
Dictionary lookup for Prakrit text: a small rule-based analyser over data/lexicon/psm_lexicon.tsv.

A token is matched to a dictionary headword in three steps, most reliable first:
  1. exact match, after spelling normalisation (nasal clusters, n/N, ya-shruti);
  2. inflection stripping: remove a known Maharashtri ending and restore the stem vowel;
  3. compound splitting: cut the token into dictionary words (the last part may be inflected).

The matcher works on a plain romanised key, not on Devanagari, because the spelling variants
are phonological and are simpler to state over phonemes.
"""
import csv
import re
from functools import lru_cache
from pathlib import Path

CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "G", "च": "c", "छ": "ch", "ज": "j", "झ": "jh",
        "ञ": "J", "ट": "T", "ठ": "Th", "ड": "D", "ढ": "Dh", "ण": "N", "त": "t", "थ": "th", "द": "d",
        "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
        "ल": "l", "व": "v", "श": "s", "ष": "s", "स": "s", "ह": "h", "ळ": "l"}
VOWELS = {"अ": "a", "आ": "A", "इ": "i", "ई": "I", "उ": "u", "ऊ": "U", "ऋ": "ri", "ए": "e", "ऐ": "ai",
          "ओ": "o", "औ": "au", "ऍ": "e", "ऑ": "o", "ऎ": "e", "ऒ": "o"}
MATRAS = {"ा": "A", "ि": "i", "ी": "I", "ु": "u", "ू": "U", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o",
          "ौ": "au", "ॅ": "e", "ॉ": "o", "ॆ": "e", "ॊ": "o"}
VIRAMA, ANUSVARA, CANDRA, VISARGA = "्", "ं", "ँ", "ः"
V = "aAiIuUeo"


def romanise(word):
    """Devanagari -> ASCII phoneme string (capital = long vowel or retroflex, M = anusvara)."""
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
        elif ch in (ANUSVARA, CANDRA):
            out.append("M")
        elif ch == VISARGA:
            out.append("H")
        i += 1
    return "".join(out)


def key(word):
    """Spelling-normalised lookup key for a Devanagari word."""
    r = romanise(word)
    r = re.sub(r"[GJNnm](?=(?:k|g|c|j|T|D|t|d|p|b))", "M", r)   # class nasal + stop -> anusvara + stop
    r = r.replace("n", "N")                                      # dental and retroflex n are not kept apart
    r = re.sub(rf"(?<=[{V}])y(?=[{V}])", "", r)                   # ya-shruti between vowels
    return r


# Endings, longest first. Each is removed and the stem vowel restored from STEM_FINALS.
ENDINGS = sorted({
    # a-stems (masculine, neuter)
    "o", "aM", "eNa", "eNaM", "assa", "ammi", "aMsi", "Ao", "Au", "Ahi", "AhiMto", "A", "e", "ehi",
    "ehiM", "ANa", "ANaM", "esu", "esuM", "AiM", "Ai", "ANi",
    # feminine A-, I-, U-stems
    "Ae", "Aa", "Ie", "Ia", "Ii", "Io", "Iu", "Ihi", "IhiM", "INa", "INaM", "Isu", "IsuM",
    "Ue", "Uo", "Uhi", "UhiM", "UNaM", "Usu",
    # i- and u-stems
    "iNo", "iNA", "issa", "immi", "uNo", "uNA", "ussa", "ummi", "M",
    # finite verbs
    "i", "ai", "ei", "aMti", "eMti", "Mti", "si", "asi", "esi", "mi", "Ami", "emi", "mo", "Amo", "emo",
    "ha", "aha", "eha", "u", "au", "eu", "su", "asu", "hi", "ijjai", "ijjaMti", "ihii", "ihisi", "issaM",
    # non-finite verb forms
    "iUNa", "UNa", "eUNa", "iuM", "euM", "uM", "aMta", "aMto", "aMtI", "aMtaM", "eMto", "mANa", "mANo",
    "mANI", "ia", "io", "iaM", "iA", "ie", "iavva", "eavva", "avva",
}, key=lambda s: -len(s))
STEM_FINALS = ["", "a", "A", "i", "I", "u", "U", "e"]
MIN_STEM = 2      # phoneme characters left after stripping
MIN_PART = 4      # phoneme characters per compound member


class Lexicon:
    def __init__(self, path="data/lexicon/psm_lexicon.tsv"):
        self.entries = {}
        with open(Path(path), encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                hw = r["headword"].replace("\r", "")
                if hw.startswith("°") or not (r["english"] or r["hindi"]):
                    continue
                k = key(hw)
                if len(k) >= 2 and k not in self.entries:
                    self.entries[k] = r
        self.keys = self.entries

    # -- single word ---------------------------------------------------------------------
    def _inflected(self, k):
        """Entry reached by stripping one ending, or None. Longest stem wins."""
        for end in ENDINGS:
            if len(k) - len(end) >= MIN_STEM and k.endswith(end):
                stem = k[:-len(end)]
                for fin in STEM_FINALS:
                    e = self.keys.get(stem + fin)
                    if e is not None:
                        return e
        return None

    def _word(self, k):
        e = self.keys.get(k)
        if e is not None:
            return e, "exact"
        e = self._inflected(k)
        return (e, "inflected") if e is not None else (None, None)

    # -- compounds -----------------------------------------------------------------------
    @lru_cache(maxsize=200000)
    def _split(self, k, depth=0):
        """Best cut of k into dictionary words: list of entries, or None. At most 3 members."""
        e, _ = self._word(k)
        if e is not None:
            return (e,)
        if depth >= 2 or len(k) < 2 * MIN_PART:
            return None
        best = None
        for cut in range(len(k) - MIN_PART, MIN_PART - 1, -1):     # prefer a long first member
            heads = [k[:cut]]
            if k[cut - 1] == "A":                                   # a + a -> A across the boundary
                heads.append(k[:cut - 1] + "a")
            for h in heads:
                first = self.keys.get(h)
                if first is None:
                    continue
                tails = [k[cut:]] + (["a" + k[cut:]] if h is not heads[0] else [])
                for t in tails:
                    rest = self._split(t, depth + 1)
                    if rest is not None:
                        cand = (first,) + rest
                        if best is None or len(cand) < len(best):
                            best = cand
            if best is not None and len(best) == 2:
                break
        return best

    def analyse(self, token):
        """-> (entries, how) for one Devanagari token; entries is () when nothing matches."""
        k = key(token)
        if len(k) < 2:
            return (), None
        e, how = self._word(k)
        if e is not None:
            return (e,), how
        parts = self._split(k)
        return (parts, "compound") if parts else ((), None)


def tokens(text):
    """Devanagari word tokens of a verse (half-verses are often joined by a bare comma)."""
    return re.findall(r"[ऀ-ॿ]+", text.replace("।", " ").replace("॥", " "))
