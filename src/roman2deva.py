"""Romanised Prakrit (GRETIL and Ollett's prakrit_texts conventions) to Devanagari.

Extends the heuristic converter of Exp 011 (experiments/011_back_translation_pilot/build_mono_pool.py):
  - a nasal before a stop of its own class is written as anusvara (sañjōgā -> संजोगा, muṇḍiṇaṁ -> मुंडिणं),
    the spelling of our benchmark editions;
  - short ĕ/ŏ (Apabhramsha), ẏ, r̥ and vowel elision marked by an apostrophe (c'eva -> चेव) are handled;
  - ï/ü (vowel in hiatus) are written as independent vowels after a vowel (vaïṇō -> वइणो).
A consonant with no following vowel takes a virama.
"""
import re
import unicodedata

VOWELS = {  # independent vowel, vowel sign
    "a": ("अ", ""), "ā": ("आ", "ा"), "i": ("इ", "ि"), "ī": ("ई", "ी"), "ï": ("इ", "ि"),
    "u": ("उ", "ु"), "ū": ("ऊ", "ू"), "ü": ("उ", "ु"), "ṛ": ("ऋ", "ृ"), "r̥": ("ऋ", "ृ"),
    "e": ("ए", "े"), "ē": ("ए", "े"), "ĕ": ("ए", "े"),
    "o": ("ओ", "ो"), "ō": ("ओ", "ो"), "ŏ": ("ओ", "ो"),
}   # no ai/au: Prakrit has no such diphthongs, so "ai" is two vowels in hiatus (jayai -> जयइ)
CONS = {
    "kh": "ख", "gh": "घ", "ch": "छ", "jh": "झ", "ṭh": "ठ", "ḍh": "ढ", "th": "थ",
    "dh": "ध", "ph": "फ", "bh": "भ",
    "k": "क", "g": "ग", "ṅ": "ङ", "c": "च", "j": "ज", "ñ": "ञ", "ṭ": "ट", "ḍ": "ड",
    "ṇ": "ण", "t": "त", "d": "द", "n": "न", "p": "प", "b": "ब", "m": "म", "y": "य", "ẏ": "य",
    "r": "र", "l": "ल", "v": "व", "ś": "श", "ṣ": "ष", "s": "स", "h": "ह", "ḷ": "ळ",
}
MARKS = {"ṁ": "ं", "ṃ": "ं", "ḥ": "ः", "m̐": "ँ"}
NASAL_CLASS = {"ṅ": "kg", "ñ": "cj", "ṇ": "ṭḍ", "n": "td", "m": "pb"}
VIRAMA = "्"
VOWEL_KEYS = sorted(VOWELS, key=len, reverse=True)
CONS_KEYS = sorted(CONS, key=len, reverse=True)
MARK_KEYS = sorted(MARKS, key=len, reverse=True)
PUNCT = " \t।॥.,;:!?\"-()"


def _match(s, i, keys):
    for k in keys:
        if s.startswith(k, i):
            return k
    return None


def translit(text):
    s = unicodedata.normalize("NFC", text.lower())
    s = re.sub(r"[’'‘]\s*", "", s)          # elision mark: join the two words (c' eva -> ceva)
    out, i, n = [], 0, len(s)
    pending = False                          # last unit is a consonant still waiting for its vowel
    while i < n:
        ch = s[i]
        if ch in PUNCT or ch.isspace():
            if pending:
                out.append(VIRAMA)
                pending = False
            out.append(" " if ch.isspace() else ch)
            i += 1
            continue
        c = _match(s, i, CONS_KEYS)
        if c:
            nxt = s[i + len(c)] if i + len(c) < n else ""
            if c in NASAL_CLASS and nxt and nxt in NASAL_CLASS[c]:
                if pending:                  # consonant + nasal + stop: the nasal still closes a syllable
                    out.append(VIRAMA)
                    pending = False
                out.append("ं")
                i += len(c)
                continue
            if pending:
                out.append(VIRAMA)
            out.append(CONS[c])
            pending = True
            i += len(c)
            continue
        mk = _match(s, i, MARK_KEYS)
        if mk:
            if pending:
                out.append(VIRAMA)
                pending = False
            out.append(MARKS[mk])
            i += len(mk)
            continue
        v = _match(s, i, VOWEL_KEYS)
        if v:
            indep, sign = VOWELS[v]
            out.append(sign if pending else indep)
            pending = False
            i += len(v)
            continue
        i += 1                               # anything else (digits, stray marks): dropped
    if pending:
        out.append(VIRAMA)
    return re.sub(r" +", " ", "".join(out)).strip()
