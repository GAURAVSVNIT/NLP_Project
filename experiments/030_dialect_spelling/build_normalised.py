"""Spell benchmark verses the way the pretraining corpus is spelled.

The sound-change converter writes its output in Sattasai (Maharashtri) spelling: every n as N and no
ya-glide between vowels (normalise_prakrit in src/soundchange.py). The Uttarajjhaya edition keeps the
Ardhamagadhi spelling: dental n (always word-initially) and the ya-glide (loya, not loa). This script
applies the converter's own normalisation to every verse word, so the fine-tuning and test inputs use
the spelling the stage-1 corpus taught. Only the two spelling features change; a word the
normalisation leaves alone is copied byte for byte. English references are untouched.

Usage (from the repo root):
  python experiments/030_dialect_spelling/build_normalised.py data/cv_utt data/cv_utt_mah
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from soundchange import devanagari, normalise_prakrit, phonemes  # noqa: E402

WORD = re.compile(r"[ऀ-ॣॱ-ॿ]+")   # the converter's own word pattern (convert_text)


def normalise_word(w, stats):
    ph = phonemes(w)
    nph = normalise_prakrit(ph)
    stats["words"] += 1
    if nph == ph:
        return w
    if devanagari(ph) != w:          # the word holds a sign the phoneme map does not cover: leave it
        stats["skipped_lossy"] += 1
        return w
    kinds = []
    if any(p == "n" for p in ph):
        kinds.append("n->N")
    if len(nph) < len(ph):
        kinds.append("y-glide dropped")
    stats["changed"] += 1
    stats[" + ".join(kinds)] += 1
    out = devanagari(nph)
    if len(stats["examples"]) < 15 and out not in stats["examples"]:
        stats["examples"][w] = out
    return out


def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("verses.tsv", "aux_train.tsv"):
        if not (src / name).exists():
            continue
        stats = Counter()
        stats["examples"] = {}
        with open(src / name, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields, rows = reader.fieldnames, list(reader)
        for r in rows:
            r["prakrit"] = WORD.sub(lambda m: normalise_word(m.group(0), stats), r["prakrit"])
        with open(dst / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        ex = stats.pop("examples")
        print(f"{src / name} -> {dst / name}: rows={len(rows)} " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))
        for a, b in ex.items():
            print(f"  {a} -> {b}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
