"""Exp 031: a clean Devanagari monolingual Prakrit corpus from data/archive/prakritnlp_text_corpus.json.

Steps
  1. Sort the 36 texts: benchmark texts (Sattasai, Uttarajjhaya, Setubandha; never trained on), Sanskrit
     grammars and lexicons (excluded), Apabhramsha (kept in a separate file), Prakrit (the corpus).
  2. Clean lines: drop references (// GāSa.1), bracketed editorial notes, verse numbers and markers,
     GRETIL header text, and lines with Sanskrit-only sounds (ś ṣ ḥ ṛ); keep lines of 3+ words.
  3. Deduplicate across the two sources (GRETIL and Ollett hold several texts twice) on a normalised key
     per half-line, Ollett first.
  4. Transliterate to Devanagari (src/roman2deva.py).
  5. Remove every line that shares half or more of its character 5-grams with one benchmark verse
     (Sattasai, Uttarajjhaya, Setubandha), e.g. Sattasai verses quoted in the Vajjalagga.
  6. Check the transliteration on the benchmark texts' own romanised copies against our Devanagari editions.

Usage (project root): python -X utf8 experiments/031_mono_corpus/build_mono.py
Writes data/mono/{prakrit_mono.tsv, apabhramsha_mono.tsv, overlap_removed.tsv}; prints the statistics.
"""
import csv
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from roman2deva import translit  # noqa: E402

ARCHIVE = Path("data/archive/prakritnlp_text_corpus.json")
OUT = Path("data/mono")
BENCH_FILES = {"sattasai": "data/cv019/verses.tsv", "uttarajjhaya": "data/cv_utt/verses.tsv",
               "setubandha": "data/cv_setu/verses.tsv"}

BENCHMARK = {"Gathasaptashati (Hala)": "sattasai", "GāSa": "sattasai",
             "Uttaradhyayana Sutra (Uttarajjhayana)": "uttarajjhaya",
             "Agam_43_Mulsuttam_04_Moolam_Uttarjjhayan": "uttarajjhaya", "Sētu": "setubandha"}
EXCLUDED = {"VaraBhā": "Vararuci's grammar: Sanskrit sutras", "prakrtaprakasa": "Sanskrit grammar",
            "DēNāMā": "Hemacandra's lexicon with Sanskrit commentary"}
APABHRAMSHA = {"Pauma Chariya (Vimala Suri)": "GRETIL file is Svayambhu's Apabhramsha Paumacariu (ghattā, ĕ, ẏ)",
               "prakrtapaingalam": "metrical treatise, mostly Apabhramsha examples"}
ARDHAMAGADHI = ("Agam_", "Acharanga", "Dashavaikalika", "Isibhasiyaim", "Sutrakritanga")

HEADER = re.compile(r"http|gretil|utf|@|©|\bfile\b|\bfont\b|\binput\b|\bencod|\bedition\b|\btext\b|\bthe\b|"
                    r"\bfor\b|\bwith\b|\bfrom\b|\bplease\b|\bversion\b", re.I)
SANSKRIT_ONLY = re.compile(r"[śṣḥṛ]|r̥")
NOISE = re.compile(r"//.*$|\[[^\]]*\]?|\([^)]*\)|[0-9]+|[|/$*=_#<>{}]|॥|।|\.\.+|-{2,}")


def text_key(name):
    return name[:40]


def clean(raw):
    line = NOISE.sub(" ", raw)
    line = re.sub(r"(?<=\w)-(?=\w)", "", line)      # compound hyphens: our editions write compounds as one word
    line = re.sub(r"\s+", " ", line).strip(" ,;:.-")
    return line


def norm_roman(seg):
    s = unicodedata.normalize("NFC", seg.lower())
    for a, b in (("ṃ", "ṁ"), ("ē", "e"), ("ō", "o"), ("ĕ", "e"), ("ŏ", "o"), ("ï", "i"), ("ü", "u"), ("ẏ", "y")):
        s = s.replace(a, b)
    return re.sub(r"[^a-zāīūṅñṭḍṇḷṁ]", "", s)


def norm_deva(s):
    s = re.sub(r"[^ऀ-ॣ०-ॿ]", "", s)   # letters and signs only, no dandas or spaces
    return s.replace("ँ", "ं")


def grams(s, k=5):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_bench():
    verses = {}
    for name, path in BENCH_FILES.items():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                verses[f"{name}:{r['id']}"] = r["prakrit"]
    return verses


def main():
    texts = json.loads(ARCHIVE.read_text(encoding="utf-8"))["texts"]
    # Ollett's files first: cleaner and consistently marked, so duplicates keep that copy.
    texts = sorted(texts, key=lambda t: not t["source"].startswith("prakrit_texts"))
    bench = load_bench()
    bench_norm = {k: norm_deva(v) for k, v in bench.items()}
    index = defaultdict(set)
    for k, v in bench_norm.items():
        for g in grams(v):
            index[g].add(k)

    seen, stats = set(), []
    rows = {"prakrit": [], "apabhramsha": []}
    bench_lines = defaultdict(list)          # benchmark texts, transliterated, for the check in step 6
    removed = []
    for t in texts:
        name = text_key(t["text_name"])
        st = Counter(raw=0)
        role = ("benchmark" if name in BENCHMARK else "excluded" if name in EXCLUDED
                else "apabhramsha" if name in APABHRAMSHA else "prakrit")
        for raw in t["content"].split("\n"):
            if not raw.strip():
                continue
            st["raw"] += 1
            if HEADER.search(raw):
                st["header"] += 1
                continue
            line = clean(raw)
            if len(line.split()) < 3:
                st["short"] += 1
                continue
            if role == "benchmark":
                bench_lines[BENCHMARK[name]].append(translit(line))
                continue
            if role == "excluded":
                continue
            if SANSKRIT_ONLY.search(line):
                st["sanskrit"] += 1
                continue
            segs = [norm_roman(s) for s in re.split(r"[,;]", line)]
            segs = [s for s in segs if len(s) >= 8] or [norm_roman(line)]
            if all(s in seen for s in segs):
                st["duplicate"] += 1
                continue
            seen.update(segs)
            deva = translit(line)
            g = grams(norm_deva(deva))
            hits = Counter(v for x in g for v in index.get(x, ()))
            if g and hits and hits.most_common(1)[0][1] >= 0.5 * len(g):
                vid, n = hits.most_common(1)[0]
                removed.append((name, deva, vid, f"{n / len(g):.2f}", bench[vid]))
                st["test_overlap"] += 1
                continue
            variety = ("apabhramsha" if role == "apabhramsha"
                       else "ardhamagadhi" if name.startswith(ARDHAMAGADHI) else "maharashtri")
            rows["prakrit" if role == "prakrit" else "apabhramsha"].append((name, variety, deva, line))
            st["kept"] += 1
        stats.append((name, role, st))

    OUT.mkdir(parents=True, exist_ok=True)
    for kind, rs in rows.items():
        with open(OUT / f"{kind}_mono.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["id", "text", "variety", "devanagari", "roman"])
            for i, r in enumerate(rs):
                w.writerow([f"{kind[:3]}{i:06d}", *r])
    with open(OUT / "overlap_removed.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["text", "line", "benchmark_verse", "share_of_5grams", "benchmark_text"])
        w.writerows(removed)

    print("== per text: role, raw lines, header, short, sanskrit-only, duplicate, test overlap, kept")
    for name, role, st in stats:
        print(f"{name:42} {role:11} raw={st['raw']:6} hdr={st['header']:4} short={st['short']:5} "
              f"skt={st['sanskrit']:5} dup={st['duplicate']:6} overlap={st['test_overlap']:4} kept={st['kept']:6}")
    for kind, rs in rows.items():
        words = sum(len(r[2].split()) for r in rs)
        by_var = Counter(r[1] for r in rs)
        print(f"== {kind}: {len(rs)} lines, {words} words, by variety {dict(by_var)}")
    print(f"== removed for benchmark overlap: {len(removed)} lines; by benchmark "
          f"{dict(Counter(r[2].split(':')[0] for r in removed))}")

    # Step 6: transliteration check against our Devanagari editions of the same texts.
    print("== transliteration check: romanised benchmark text, transliterated, vs our Devanagari verse")
    for bname, lines in bench_lines.items():
        cands = [lines[i] + " " + lines[i + 1] for i in range(len(lines) - 1)] + lines
        cidx = defaultdict(set)
        cnorm = [norm_deva(c) for c in cands]
        for i, c in enumerate(cnorm):
            for g in grams(c):
                cidx[g].add(i)
        cers, exact, examples = [], 0, []
        for vid, v in bench_norm.items():
            if not vid.startswith(bname + ":") or len(v) < 10:
                continue
            hits = Counter(i for g in grams(v) for i in cidx.get(g, ()))
            if not hits or hits.most_common(1)[0][1] < 0.3 * len(grams(v)):
                continue                          # verse not in the romanised copy (different recension)
            best = min((lev(cnorm[i], v) / len(v), i) for i, _ in hits.most_common(5))
            cers.append(best[0])
            exact += best[0] == 0
            if len(examples) < 4 and 0 < best[0] < 0.2:
                examples.append((bench[vid], cands[best[1]]))
        if cers:
            print(f"{bname}: {len(cers)} verses matched; character error rate median {statistics.median(cers):.3f}, "
                  f"mean {statistics.mean(cers):.3f}; exact {exact} ({exact / len(cers):.0%}); "
                  f"under 5% {sum(c < 0.05 for c in cers) / len(cers):.0%}")
            for ref, hyp in examples:
                print(f"   edition: {ref}\n   ours:    {hyp}")


if __name__ == "__main__":
    main()
