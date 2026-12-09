"""Orthographic profile: how each benchmark text and the converter's output spell the same features.

Counts, per text: share of n-letters that are dental (न) vs retroflex (ण), word-initial and medial;
share of words ending in -o (ो) vs -e (े); vowel hiatus (an independent vowel letter after a vowel)
vs ya-sruti (य between vowels). Run from the repo root:
  python ortho_profile.py <repo root> <itihasa train.sn.csv>
"""
import csv
import random
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from soundchange import Converter  # noqa: E402

IND_VOW = "अआइईउऊएऐओऔ"
MATRA = "ािीुूेैोौ"
WORD = re.compile(r"[ऀ-ॣॱ-ॿ]+")


def words_of(lines):
    for line in lines:
        for w in WORD.findall(line):
            yield w


def profile(name, lines):
    ws = list(words_of(lines))
    n_init = sum(w.startswith("न") for w in ws)
    N_init = sum(w.startswith("ण") for w in ws)
    n_med = sum(w[1:].count("न") for w in ws)
    N_med = sum(w[1:].count("ण") for w in ws)
    end_o = sum(w.endswith("ो") for w in ws)
    end_e = sum(w.endswith("े") for w in ws)
    # hiatus: independent vowel letter right after a consonant+inherent vowel or a matra
    hiatus = sum(len(re.findall(r"[क-हािीुूेैोौ][अआइईउऊएओ]", w)) for w in ws)
    # ya-sruti: य followed by a vowel sign or inherent a, preceded by a vowel (consonant without virama, or matra)
    yasruti = sum(len(re.findall(r"(?<=[क-हािीुूेैोौ])य(?!्)", w)) for w in ws)
    k = len(ws) / 1000
    print(f"{name:28s} words={len(ws):6d} | initial न:ण = {n_init/k:5.1f}:{N_init/k:5.1f} | medial न:ण = {n_med/k:5.1f}:{N_med/k:5.1f}"
          f" | final -o:-e = {end_o/k:5.1f}:{end_e/k:5.1f} | hiatus {hiatus/k:5.1f} | ya {yasruti/k:5.1f}  (per 1000 words)")


def tsv(path):
    with open(path, encoding="utf-8") as f:
        return [r["prakrit"] for r in csv.DictReader(f, delimiter="\t")]


profile("Sattasai (Maharashtri)", tsv(root / "data/cv019/verses.tsv"))
profile("Setubandha (Maharashtri)", tsv(root / "data/cv_setu/verses.tsv"))
profile("Uttarajjhaya (Ardhamagadhi)", tsv(root / "data/cv_utt/verses.tsv"))

with open(sys.argv[2], encoding="utf-8") as f:
    san = [line.strip() for line in f if line.strip()]
random.Random(0).shuffle(san)
san = san[:3000]
conv = Converter.load(str(root / "data/lexicon/sa2pra_rules.json"))
profile("Itihasa, Sanskrit", san)
profile("Itihasa, converter output", [conv.convert_text(s) for s in san])
