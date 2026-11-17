"""How IndicTrans2's source tokenizer splits Prakrit, compared with Sanskrit and Hindi.

Answers "how did you extend the vocabulary?": we did not. Prakrit is cut into pieces of the
existing source SentencePiece model (model.SRC). This script measures what that costs.

    python experiments/026_tokenizer_fertility/fertility.py --model <indictrans2-indic-en-1B folder>
        [--itihasa <folder with train.sn.csv>] [--n 3000]

Per corpus: pieces per word (fertility), share of words cut into 3+ pieces, share of pieces that
are a single character, verses longer than the harness's 128-token limit, and unknown pieces.
"""
import argparse
import csv
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import sentencepiece as spm
from IndicTransToolkit.processor import IndicProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
WORD = re.compile(r"[ऀ-ॣॱ-ॿ]+")


def verses(d):
    with open(ROOT / d / "verses.tsv", encoding="utf-8", newline="") as f:
        return [r["prakrit"] for r in csv.DictReader(f, delimiter="\t")]


def measure(name, texts, tag, sp, ip, limit=128):
    pre = ip.preprocess_batch(texts, src_lang=tag, tgt_lang="eng_Latn")
    # preprocess_batch prefixes the two language tags; the source model never sees them as text
    bodies = [p.split(" ", 2)[2] if p.count(" ") >= 2 else p for p in pre]
    words, pieces, long_words, single, unk, too_long, lens = 0, 0, 0, 0, 0, 0, []
    vocab = Counter()
    for b in bodies:
        ids = sp.encode(b, out_type=str)
        lens.append(len(ids) + 3)              # + 2 tags + end of sentence, as the model sees it
        too_long += len(ids) + 3 > limit
        unk += sum(1 for p in ids if p == "<unk>")
        for w in WORD.findall(b):
            ps = [p for p in sp.encode(w, out_type=str) if p != "▁"]
            words += 1
            pieces += len(ps)
            long_words += len(ps) >= 3
            single += sum(1 for p in ps if len(p.replace("▁", "")) == 1)
            vocab[w] += 1
    return {"corpus": name, "texts": len(texts), "words": words, "types": len(vocab),
            "fertility": pieces / words, "words_3plus": long_words / words, "single_char_pieces": single / pieces,
            "mean_tokens": statistics.mean(lens), "over_limit": too_long, "unk": unk}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--itihasa", default=None)
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    sp = spm.SentencePieceProcessor(model_file=str(Path(a.model) / "model.SRC"))
    ip = IndicProcessor(inference=True)
    rows = [measure("Sattasai (Maharashtri)", verses("data/cv019"), "san_Deva", sp, ip),
            measure("Uttarajjhaya (Ardhamagadhi)", verses("data/cv_utt"), "san_Deva", sp, ip),
            measure("Setubandha (Maharashtri)", verses("data/cv_setu"), "san_Deva", sp, ip)]
    if a.itihasa:
        with open(Path(a.itihasa) / "train.sn.csv", encoding="utf-8") as f:
            sa = [l.strip() for l in f if l.strip()]
        sa = random.Random(0).sample(sa, min(a.n, len(sa)))
        from soundchange import Converter
        conv = Converter.load(str(ROOT / "data/lexicon/sa2pra_rules.json"))
        rows.append(measure("Itihasa Sanskrit", sa, "san_Deva", sp, ip))
        rows.append(measure("Itihasa rewritten by sound laws", [conv.convert_text(s) for s in sa], "san_Deva", sp, ip))
    with open(ROOT / "data/prakrit_hindi_train.tsv", encoding="utf-8", newline="") as f:
        hi = [r["hindi"] for r in csv.DictReader(f, delimiter="\t") if r.get("hindi")]
    if hi:
        rows.append(measure("Hindi (Prakrit-Hindi drills, Hindi side)", hi[:a.n], "hin_Deva", sp, ip))
    print(f"source vocabulary: {sp.get_piece_size()} pieces")
    head = ["corpus", "texts", "words", "types", "fertility", "words_3plus", "single_char_pieces", "mean_tokens",
            "over_limit", "unk"]
    print("\t".join(head))
    for r in rows:
        print("\t".join(f"{r[h]:.3f}" if isinstance(r[h], float) else str(r[h]) for h in head))


if __name__ == "__main__":
    main()
