"""
Experiment 028: extend IndicTrans2's source vocabulary with Prakrit pieces, and record for each
new piece the Sanskrit it comes from (for Sanskrit-grounded embedding initialisation).

    python experiments/028_vocab_ext/build_vocab.py --model <indictrans2-indic-en-1B folder>
        --itihasa <folder with train.sn.csv> --merges 8000 --out data/vocab_ext/k8000

1. Every Sanskrit word of Itihasa is rewritten by the sound-change converter; each Prakrit-spelled
   word keeps its Sanskrit source. No verse of any benchmark is used.
2. The old source tokenizer (a SentencePiece BPE model) segments the Prakrit words; K further BPE
   merges are learned on top of that segmentation. They are appended to model.SRC with scores
   below every old merge, so the old merges always apply first: Sanskrit and Hindi text keeps its
   segmentation and Prakrit words get the new merges on top. New ids follow the old dict.SRC.json.
3. For each new piece, the Sanskrit substrings it was produced from are found by aligning every
   Prakrit word with its Sanskrit source (the converter's phoneme alignment) and mapping the piece's
   characters through it. pieces.tsv lists, per piece: id, corpus frequency, its old pieces (for the
   "mean of old pieces" initialisation), and its Sanskrit sources with weights.
"""
import argparse
import csv
import heapq
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from soundchange import CONS, MATRAS, SIGNS, VIRAMA, VOWELS, Converter, align, phonemes  # noqa: E402

WORD = re.compile(r"[ऀ-ॣॱ-ॿ]+")
SP = "▁"


def phoneme_spans(word):
    """phonemes(word) with the character span of each phoneme (an inherent a shares its consonant's)."""
    out, i, n = [], 0, len(word)
    while i < n:
        ch = word[i]
        if ch in CONS:
            nxt = word[i + 1] if i + 1 < n else ""
            if nxt in MATRAS:
                out += [(CONS[ch], i, i + 1), (MATRAS[nxt], i + 1, i + 2)]
                i += 1
            elif nxt == VIRAMA:
                out.append((CONS[ch], i, i + 2))
                i += 1
            else:
                out += [(CONS[ch], i, i + 1), ("a", i, i + 1)]
        elif ch in VOWELS:
            out.append((VOWELS[ch], i, i + 1))
        elif ch in SIGNS:
            out.append((SIGNS[ch], i, i + 1))
        i += 1
    return out


def learn_merges(words, k, old_vocab, min_count=5):
    """BPE merges on top of an existing segmentation. words: {tuple of pieces: count}."""
    seqs = [list(w) for w in words]
    freq = list(words.values())
    pairs, where = Counter(), defaultdict(set)
    for idx, s in enumerate(seqs):
        for a, b in zip(s, s[1:]):
            pairs[(a, b)] += freq[idx]
            where[(a, b)].add(idx)
    heap = [(-c, p) for p, c in pairs.items()]
    heapq.heapify(heap)
    merges = []
    while len(merges) < k and heap:
        c, (a, b) = heapq.heappop(heap)
        c = -c
        if pairs.get((a, b), 0) != c:          # stale entry: the count changed since it was pushed
            continue
        if c < min_count:
            break
        del pairs[(a, b)]
        new = a + b
        if new in old_vocab:          # the old model reaches this string another way: leave it alone
            continue
        merges.append((a, b, new, c))
        for idx in list(where.pop((a, b), ())):
            s, f = seqs[idx], freq[idx]
            for x, y in zip(s, s[1:]):
                pairs[(x, y)] -= f
                if pairs[(x, y)] <= 0:
                    pairs.pop((x, y), None)
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            seqs[idx] = out
            touched = set()
            for x, y in zip(out, out[1:]):
                pairs[(x, y)] += f
                where[(x, y)].add(idx)
                touched.add((x, y))
            for p in touched:
                heapq.heappush(heap, (-pairs[p], p))
    return merges, {tuple(w): s for w, s in zip(words, seqs)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--itihasa", required=True)
    ap.add_argument("--merges", type=int, default=8000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or ROOT / f"data/vocab_ext/k{a.merges}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Prakrit-spelled words with their Sanskrit sources
    conv = Converter.load(str(ROOT / "data/lexicon/sa2pra_rules.json"))
    sa_words = Counter()
    with open(Path(a.itihasa) / "train.sn.csv", encoding="utf-8") as f:
        for line in f:
            sa_words.update(WORD.findall(line.replace("ऽ", "")))
    src_of = defaultdict(Counter)            # Prakrit word -> Sanskrit sources
    for w, n in sa_words.items():
        src_of[conv.convert_word(w)][w] += n
    pr_words = Counter({p: sum(c.values()) for p, c in src_of.items()})
    print(f"Sanskrit types={len(sa_words)} Prakrit-spelled types={len(pr_words)} ({time.time() - t0:.0f}s)")

    # 2. merges on top of the old segmentation
    old = pb.ModelProto()
    old.ParseFromString((Path(a.model) / "model.SRC").read_bytes())
    assert old.trainer_spec.model_type == pb.TrainerSpec.BPE
    old_vocab = {p.piece for p in old.pieces}
    sp_old = spm.SentencePieceProcessor(model_proto=old.SerializeToString())
    segmented = Counter()
    for p, n in pr_words.items():
        segmented[tuple(sp_old.encode(p, out_type=str))] += n
    merges, final = learn_merges(segmented, a.merges, old_vocab)
    print(f"learned {len(merges)} merges ({time.time() - t0:.0f}s); last: {merges[-1][2]} x{merges[-1][3]}")

    new = pb.ModelProto()
    new.CopyFrom(old)
    low = min(p.score for p in old.pieces if p.type == pb.ModelProto.SentencePiece.NORMAL)
    for r, (_, _, piece, _) in enumerate(merges):
        e = new.pieces.add()
        e.piece, e.score, e.type = piece, low - 1 - r, pb.ModelProto.SentencePiece.NORMAL
    (out / "model.SRC").write_bytes(new.SerializeToString())
    d = json.loads((Path(a.model) / "dict.SRC.json").read_text(encoding="utf-8"))
    n_old = len(d)
    assert max(d.values()) == n_old - 1
    for r, (_, _, piece, _) in enumerate(merges):
        d[piece] = n_old + r
    (out / "dict.SRC.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    sp_new = spm.SentencePieceProcessor(model_file=str(out / "model.SRC"))

    # checks: the extended model reproduces the learned segmentation; Sanskrit is untouched
    agree = sum(n for w, n in segmented.items() if tuple(sp_new.encode("".join(w).replace(SP, " ").strip(), out_type=str)) == tuple(final[w]))
    print(f"extended tokenizer reproduces the learned segmentation for {agree / sum(segmented.values()):.3f} of Prakrit word tokens")
    same = sum(n for w, n in list(sa_words.most_common(20000))
               if sp_new.encode(w, out_type=str) == sp_old.encode(w, out_type=str)) / sum(n for _, n in sa_words.most_common(20000))
    print(f"Sanskrit segmentation unchanged for {same:.3f} of the 20k most frequent Sanskrit word tokens")

    # 3. parents (old pieces) and Sanskrit sources of every new piece
    parents = {}
    for x, y, piece, _ in merges:
        parents[piece] = parents.get(x, [x]) + parents.get(y, [y])
    train_pairs = [(s, t) for s, t, _, _ in load_pairs()]
    table = Converter.train(train_pairs).table
    totals = Counter()
    for (ph, _), n in table.items():
        totals[ph] += n

    def logp(ph, chunk):
        return math.log((table.get((ph, chunk), 0) + 0.05) / (totals.get(ph, 0) + 0.05 * 60))

    new_set = set(parents)
    sources = defaultdict(Counter)
    aligned_ok = 0
    for p, srcs in src_of.items():
        pieces = sp_new.encode(p, out_type=str)
        if not any(x in new_set for x in pieces):
            continue
        tp = phoneme_spans(p)
        for w, n in srcs.most_common(3):
            ts = phoneme_spans(w)
            ch, _ = align([x[0] for x in ts], [x[0] for x in tp], logp)
            if ch is None:
                continue
            aligned_ok += 1
            # Prakrit phoneme index range emitted by each Sanskrit phoneme (ch[0] is the word start)
            emit, j = [], len(ch[0])
            for c in ch[1:]:
                emit.append((j, j + len(c)))
                j += len(c)
            pos = 0
            for piece in pieces:
                text = piece.replace(SP, "")
                a0, b0 = pos, pos + len(text)
                pos = b0
                if piece not in new_set:
                    continue
                J = {k for k, (_, s0, e0) in enumerate(tp) if s0 < b0 and e0 > a0}
                hit = [i for i, (s0, e0) in enumerate(emit) if any(s0 <= k < e0 for k in J)]
                if not hit:
                    continue
                lo, hi = min(hit), max(hit)
                sa_text = w[ts[lo][1]:ts[hi][2]]
                sources[piece][(sa_text, a0 == 0)] += n
    print(f"aligned {aligned_ok} Prakrit-Sanskrit word pairs; Sanskrit sources found for "
          f"{sum(1 for x in parents if sources[x])}/{len(parents)} new pieces ({time.time() - t0:.0f}s)")

    # Old-vocabulary ids are stored here, so training needs neither protobuf nor the old tokenizer.
    d_old = json.loads((Path(a.model) / "dict.SRC.json").read_text(encoding="utf-8"))
    inner = pb.ModelProto()
    inner.CopyFrom(old)
    inner.normalizer_spec.add_dummy_prefix = False      # a substring from inside a word has no word-start mark
    sp_inner = spm.SentencePieceProcessor(model_proto=inner.SerializeToString())

    def old_ids(text, start):
        return [d_old[t] for t in (sp_old if start else sp_inner).encode(text, out_type=str) if t in d_old]

    with open(out / "pieces.tsv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n")
        wr.writerow(["id", "piece", "count", "old_pieces", "old_ids", "sanskrit_sources"])
        for x, y, piece, c in merges:
            top = [[s, int(start), n, old_ids(s, start)] for (s, start), n in sources[piece].most_common(20)]
            wr.writerow([d[piece], piece, c, json.dumps(parents[piece], ensure_ascii=False),
                         json.dumps([d_old[t] for t in parents[piece] if t in d_old]), json.dumps(top, ensure_ascii=False)])
    print("examples (new piece: old pieces | top Sanskrit sources):")
    for x, y, piece, c in merges[:12] + merges[len(merges) // 2:len(merges) // 2 + 6]:
        print(f"  {piece} x{c}: {' + '.join(parents[piece])} | "
              f"{', '.join(f'{s}{chr(0x2026) if not st else ''}({n})' for (s, st), n in sources[piece].most_common(3))}")
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


def load_pairs():
    spec = importlib.util.spec_from_file_location("tc", ROOT / "experiments/021_sound_change/train_converter.py")
    tc = importlib.util.module_from_spec(spec)
    import os
    here = os.getcwd()
    os.chdir(ROOT)
    spec.loader.exec_module(tc)
    pairs = tc.load_pairs()
    os.chdir(here)
    return pairs


if __name__ == "__main__":
    main()
