"""
ISO-15919 romanised Prakrit -> Devanagari.

The digital editions of the Prakrit texts (GRETIL, prakrit_texts) are romanised; the models and
the parallel data use Devanagari. This converts a romanised line into the spelling the parallel
data uses: anusvara before a stop, independent vowel letters in hiatus.
"""
import re
import unicodedata

from soundchange import STOP, devanagari

ROMAN = {
    "kh": "kh", "gh": "gh", "ch": "ch", "jh": "jh", "ṭh": "Th", "ḍh": "Dh", "th": "th", "dh": "dh",
    "ph": "ph", "bh": "bh", "ai": "ai", "au": "au",
    "k": "k", "g": "g", "ṅ": "G", "c": "c", "j": "j", "ñ": "J", "ṭ": "T", "ḍ": "D", "ṇ": "N", "t": "t",
    "d": "d", "n": "n", "p": "p", "b": "b", "m": "m", "y": "y", "r": "r", "l": "l", "ḷ": "l", "v": "v",
    "ś": "z", "ṣ": "S", "s": "s", "h": "h",
    "a": "a", "ā": "A", "i": "i", "ī": "I", "u": "u", "ū": "U", "e": "e", "ē": "e", "o": "o", "ō": "o",
    "ï": "i", "ü": "u", "ṁ": "M", "ṃ": "M", "ḥ": "H", "r̥": "R",
}
KEYS = sorted(ROMAN, key=lambda k: -len(k))
WORD = re.compile(r"[a-zāīūēōïüṁṃḥṅñṭḍṇśṣḷ̥']+")


def word_to_phonemes(w):
    out, i = [], 0
    w = w.replace("'", "")           # elision marks carry no sound
    while i < len(w):
        for k in KEYS:
            if w.startswith(k, i):
                out.append(ROMAN[k])
                i += len(k)
                break
        else:
            i += 1
    # a class nasal before a stop is written as anusvara in the parallel data
    return ["M" if p in ("G", "J", "N", "n", "m") and i + 1 < len(out) and out[i + 1] in STOP else p
            for i, p in enumerate(out)]


def to_devanagari(text, retroflex_n=False):
    """Romanised line -> Devanagari. retroflex_n writes every n as N (Maharashtri spelling)."""
    text = unicodedata.normalize("NFC", text.lower())

    def conv(m):
        ph = word_to_phonemes(m.group(0))
        if retroflex_n:
            ph = ["N" if p == "n" else p for p in ph]
        return devanagari(ph)

    return WORD.sub(conv, text)
