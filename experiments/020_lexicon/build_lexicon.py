"""
Experiment 020: turn the Paia-Sadda-Mahannavo dictionary dump into a machine-readable lexicon.

Input : data/archive/prakritnlp_dataset.json  (components.dictionary, 20,476 entries)
Output: data/lexicon/psm_lexicon.tsv
        headword, gram, sanskrit, desi, hindi, english, see

Entry format in the dump (one string per entry):
    <gram> [<Sanskrit source | दे>] <Hindi senses> (refs)। <eng gram> [<iast>] <English senses> (refs).
    देखो <headword> (refs)। see <iast> (refs).             (cross-reference)
`sanskrit` is the bracketed source form; `desi` is 1 when the dictionary marks the word as
desi (no Sanskrit source). `hindi` and `english` hold up to three short senses joined by " ; ".

Usage (from project root): python experiments/020_lexicon/build_lexicon.py
"""
import csv
import json
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

SRC = Path("data/archive/prakritnlp_dataset.json")
OUT = Path("data/lexicon/psm_lexicon.tsv")
DEVA = r"ऀ-ॿ"
MAX_SENSES = 3


def strip_refs(s):
    s = re.sub(r"[‘'][^’']*[’']", " ", s)          # quoted citations from the texts
    s = re.sub(r"\([^()]*\)", " ", s)               # (source references)
    s = re.sub(r"\([^()]*\)", " ", s)               # nested once
    return re.sub(r"\s+", " ", s).strip(" ;,।.-")


def senses(text, numbered):
    """Split a gloss block into senses and keep the first few, each trimmed to its leading synonyms."""
    parts = [p for p in re.split(numbered, text) if p and p.strip()]
    out = []
    for p in parts:
        p = strip_refs(p)
        p = re.split(r"[।]", p)[0]
        p = re.sub(r"^(?:पुं|स्त्री|न|वि|अ|m|f|n|adj|adv|ind)\.\s+", "", p).strip(" ;,.-")
        syn = [x.strip() for x in re.split(r"[,;]", p) if x.strip()]
        short = ", ".join(syn[:2])
        if short and short not in out:
            out.append(short)
        if len(out) == MAX_SENSES:
            break
    return out


def parse(meaning):
    m = meaning.replace("‍", "").replace("‌", "").strip()
    see = re.match(rf"देखो\s+([{DEVA}]+)", m)
    if see:
        return {"gram": "", "sanskrit": "", "desi": 0, "hindi": "", "english": "", "see": see.group(1)}
    first = re.search(r"\[([^\]]*)\]", m)
    if not first or not re.search(rf"[{DEVA}]", first.group(1)):
        return None
    gram = m[:first.start()].strip()
    src = first.group(1).strip()
    desi = 1 if src in ("दे", "दे.") else 0
    rest = m[first.end():]
    # The English half starts at the first bracket without Devanagari ("[abhiṣeka]" or "[indi.]").
    eng_br = None
    for b in re.finditer(r"\[([^\]]*)\]", rest):
        if not re.search(rf"[{DEVA}]", b.group(1)):
            eng_br = b
            break
    if eng_br:
        hindi_block = rest[:eng_br.start()]
        hindi_block = hindi_block[:hindi_block.rfind("।") + 1] if "।" in hindi_block else hindi_block
        english_block = rest[eng_br.end():]
    else:
        hindi_block, english_block = rest, ""
    # Sub-entries ("°वाइ वि [°वादिन्] ..." / "-vāi adj. [...]") belong to compounds, not to this headword.
    hindi_block = re.split(r"\s°", hindi_block)[0]
    english_block = re.split(r"\s-[a-zāīūṛṝḷṅñṭḍṇśṣḥṁṃ]", english_block)[0]
    hi = senses(hindi_block, r"(?:^|\s)[०-९]+\.\s*")
    en = senses(english_block, r"(?:^|\s)\d+\.\s*")
    return {"gram": gram, "sanskrit": "" if desi else src, "desi": desi,
            "hindi": " ; ".join(hi), "english": " ; ".join(en), "see": ""}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    entries = json.load(open(SRC, encoding="utf-8"))["components"]["dictionary"]
    lex = OrderedDict()
    skipped = Counter()
    for e in entries:
        w = e["word"].replace("‍", "").replace("‌", "").strip()
        p = parse(e["meaning"])
        if not w or p is None:
            skipped["unparsed"] += 1
            continue
        if w not in lex:
            lex[w] = p
            continue
        old = lex[w]  # homograph: merge senses, keep the first source form
        if old["see"] and not p["see"]:
            lex[w] = p
            continue
        for f in ("hindi", "english"):
            merged = [x for x in old[f].split(" ; ") if x]
            for x in p[f].split(" ; "):
                if x and x not in merged and len(merged) < MAX_SENSES + 1:
                    merged.append(x)
            old[f] = " ; ".join(merged)
        if not old["sanskrit"] and p["sanskrit"]:
            old["sanskrit"] = p["sanskrit"]

    # Resolve cross-references one step: a "see X" entry inherits X's glosses.
    for w, p in lex.items():
        if p["see"] and p["see"] in lex and not lex[p["see"]]["see"]:
            t = lex[p["see"]]
            p.update({k: t[k] for k in ("gram", "sanskrit", "desi", "hindi", "english")})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["headword", "gram", "sanskrit", "desi", "hindi", "english", "see"])
        for hw, p in lex.items():
            w.writerow([hw, p["gram"], p["sanskrit"], p["desi"], p["hindi"], p["english"], p["see"]])

    n = len(lex)
    print(f"entries={len(entries)} headwords={n} skipped={dict(skipped)}")
    print(f"with sanskrit source={sum(1 for p in lex.values() if p['sanskrit'])} "
          f"desi={sum(1 for p in lex.values() if p['desi'])} "
          f"with hindi gloss={sum(1 for p in lex.values() if p['hindi'])} "
          f"with english gloss={sum(1 for p in lex.values() if p['english'])} "
          f"cross-references={sum(1 for p in lex.values() if p['see'])}")
    for hw in list(lex)[3000:3006] + list(lex)[9000:9004]:
        p = lex[hw]
        print(f"  {hw}\t{p['gram']}\t[{p['sanskrit'] or ('दे' if p['desi'] else '')}]\t{p['hindi'][:60]}\t{p['english'][:70]}")


if __name__ == "__main__":
    main()
