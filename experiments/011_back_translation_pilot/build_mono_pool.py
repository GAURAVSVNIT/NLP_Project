"""
Build a Devanagari monolingual Prakrit pool for the back-translation pilot (Exp 011).

Source: GRETIL "Vajjalagga" (VajLag), the only Prakrit text in the PrakritNLP archive
that is cleanly separable into verse lines. It is stored in romanized form
(IAST-like diacritics, e.g. "savvannuvayaṇapaṅkayaṇivāsiṇiṁ paṇamiūṇa suyadēviṁ ।"),
while our parallel data is Devanagari. This script transliterates it to Devanagari.

Conventions follow GRETIL's romanization, which our drill data also follows:
  ē -> ए, ō -> ओ (Prakrit e/o), ṁ/ṃ -> ं, ṇ -> ण, ḷ -> ळ, ï/ü -> i/u.
A consonant with no following vowel letter takes a virama.

This is a heuristic converter. It has no reference Devanagari for this text, so its
errors are not measured. Spot-check the output before trusting the pilot.

Usage (from project root):
    python experiments/011_back_translation_pilot/build_mono_pool.py
Writes data/prakrit_mono_vajlag_dev.txt (one verse line per row, no tags).
"""
import json
import re
import sys
from pathlib import Path

ARCHIVE = Path("data/archive/prakritnlp_text_corpus.json")
OUT = Path("data/prakrit_mono_vajlag_dev.txt")

VOWELS = {  # independent vowel, vowel sign
    "a": ("अ", ""), "ā": ("आ", "ा"), "i": ("इ", "ि"), "ī": ("ई", "ी"), "ï": ("इ", "ि"),
    "u": ("उ", "ु"), "ū": ("ऊ", "ू"), "ü": ("उ", "ु"), "ṛ": ("ऋ", "ृ"),
    "e": ("ए", "े"), "ē": ("ए", "े"), "ai": ("ऐ", "ै"),
    "o": ("ओ", "ो"), "ō": ("ओ", "ो"), "au": ("औ", "ौ"),
}
CONS = {
    "kh": "ख", "gh": "घ", "ch": "छ", "jh": "झ", "ṭh": "ठ", "ḍh": "ढ", "th": "थ",
    "dh": "ध", "ph": "फ", "bh": "भ", "śh": "ष", "ṣh": "ष",
    "k": "क", "g": "ग", "ṅ": "ङ", "c": "च", "j": "ज", "ñ": "ञ", "ṭ": "ट", "ḍ": "ड",
    "ṇ": "ण", "t": "त", "d": "द", "n": "न", "p": "प", "b": "ब", "m": "म", "y": "य",
    "r": "र", "l": "ल", "v": "व", "ś": "श", "ṣ": "ष", "s": "स", "h": "ह", "ḷ": "ळ",
}
MARKS = {"ṁ": "ं", "ṃ": "ं", "ḥ": "ः"}  # anusvara, visarga: not consonants
MARK_KEYS = sorted(MARKS, key=len, reverse=True)
SIGNS = {"ā", "ī", "ï", "ū", "ü", "ṛ", "ē", "ō", "ai", "au"}
VOWEL_KEYS = sorted(VOWELS, key=len, reverse=True)
CONS_KEYS = sorted(CONS, key=len, reverse=True)
VIRAMA = "्"
TAG_RE = re.compile(r"//.*$|\[[^\]]*\]|॥\s*\d+\s*॥|\|\|")


def _match(s, i, keys):
    for k in keys:
        if s.startswith(k, i):
            return k
    return None


def translit(text):
    s = text.lower()
    out, i, n = [], 0, len(s)
    pending = False  # last emitted unit was a consonant with no vowel sign yet
    while i < n:
        ch = s[i]
        if ch.isspace() or ch in "।.,;:!?'\"-()":
            if pending:
                out.append(VIRAMA)
                pending = False
            out.append(ch)
            i += 1
            continue
        c = _match(s, i, CONS_KEYS)
        if c:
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
            if pending:
                out.append(sign)  # "a" is the inherent vowel: empty sign
                pending = False
            else:
                out.append(indep)
            i += len(v)
            continue
        if ch.isdigit():
            if pending:
                out.append(VIRAMA)
                pending = False
            out.append(ch)
            i += 1
            continue
        # Unknown symbol (e.g. stray diacritics): drop it.
        i += 1
    if pending:
        out.append(VIRAMA)
    return "".join(out)


def clean_line(line):
    line = TAG_RE.sub(" ", line)
    line = re.sub(r"\s+", " ", line).strip()
    return line


def main():
    text = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    vajlag = [t for t in text["texts"] if t["text_name"] == "VajLag"][0]
    rows = []
    for raw in vajlag["content"].split("\n"):
        if not raw.strip() or "VajLag." not in raw and "।" not in raw:
            continue
        line = clean_line(raw)
        if not line:
            continue
        dev = translit(line)
        words = dev.split()
        if not (4 <= len(words) <= 30):
            continue
        rows.append(dev)

    # Drop exact duplicates while keeping order.
    seen, uniq = set(), []
    for r in rows:
        if r not in seen:
            seen.add(r)
            uniq.append(r)

    OUT.write_text("\n".join(uniq) + "\n", encoding="utf-8")
    print(f"wrote {len(uniq)} lines -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
