"""
Experiment 027: character-level Prakrit -> Sanskrit SMT (src/sanskritize.py), measured on the
same held-out 10% of dictionary pairs as the Sanskrit -> Prakrit converter (experiment 021).

    python experiments/027_char_smt/run.py --itihasa <folder with train.sn.csv>

Systems:
  identity        the Prakrit word left as it is
  reverse lookup  attested Sanskrit words whose converted form equals the Prakrit word (most frequent)
  char SMT        phrase table + Sanskrit phoneme LMs, default weights
  char SMT tuned  n-best reranked with weights tuned on a dev split of the training pairs
Reported: exact match, n-best oracle, mean normalised phoneme edit distance.
"""
import argparse
import importlib.util
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sanskritize import FEATS, Sanskritizer, tune  # noqa: E402
from soundchange import devanagari, edit_distance, normalise_prakrit  # noqa: E402

spec = importlib.util.spec_from_file_location("tc", ROOT / "experiments/021_sound_change/train_converter.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)
WORD = re.compile(r"[ऀ-ॣॱ-ॿ]+")


def corpus_counts(path):
    c = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            c.update(w for w in WORD.findall(line.replace("ऽ", "")) if len(w) > 1)
    return c


def report(name, preds, test):
    exact = sum(p == list(s) for p, (s, _, _, _) in zip(preds, test)) / len(test)
    dist = sum(edit_distance(p, list(s)) / max(len(s), 1) for p, (s, _, _, _) in zip(preds, test)) / len(test)
    print(f"RESULT {name:<16} exact={exact:.3f} edit_distance={dist:.3f}")
    return {"exact": exact, "edit_distance": dist}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--itihasa", required=True)
    ap.add_argument("--inflected", type=int, default=0, help="frequent Itihasa words added as converted (inflected) pairs")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    t0 = time.time()
    import os
    os.chdir(ROOT)
    pairs = tc.load_pairs()
    random.Random(0).shuffle(pairs)                  # the converter's split: first 10% is the test set
    n_test = len(pairs) // 10
    test, train = pairs[:n_test], pairs[n_test:]
    random.Random(1).shuffle(train)
    dev, fit = train[:n_test], train[n_test:]
    corpus = corpus_counts(Path(a.itihasa) / "train.sn.csv")
    print(f"pairs={len(pairs)} fit={len(fit)} dev={len(dev)} test={len(test)} corpus_types={len(corpus)}")

    model = Sanskritizer.train([(s, t) for s, t, _, _ in fit], corpus, inflected=a.inflected)
    print(f"trained in {time.time() - t0:.0f}s: phrase keys={len(model.phrases)} vocab={len(model.vocab)}")

    # reverse lookup: attested Sanskrit words, converted with the converter trained on the same pairs
    index = {}
    for v, n in model.vocab.items():
        key = tuple(normalise_prakrit(model.conv.convert_phonemes(list(v))))
        if key not in index or n > index[key][1]:
            index[key] = (list(v), n)
    print(f"reverse-lookup index: {len(index)} Prakrit forms ({time.time() - t0:.0f}s)")

    res = {"n_test": len(test)}
    res["identity"] = report("identity", [list(t) for _, t, _, _ in test], test)
    look = [index.get(tuple(t), (None,))[0] for _, t, _, _ in test]
    cover = sum(x is not None for x in look) / len(test)
    res["reverse_lookup"] = report("reverse lookup", [x if x is not None else list(t)
                                                     for x, (_, t, _, _) in zip(look, test)], test)
    res["reverse_lookup"]["coverage"] = cover
    print(f"         reverse lookup finds a candidate for {cover:.3f} of test words")

    nb = [model.nbest(t) for _, t, _, _ in test]
    print(f"decoded test n-best in {time.time() - t0:.0f}s")
    pick = (lambda cands, w: max(cands, key=lambda c: sum(w[k] * c[1][k] for k in FEATS))[0])
    res["char_smt"] = report("char SMT", [pick(c, model.w) if c else list(t) for c, (_, t, _, _) in zip(nb, test)], test)
    w, dev_acc, dev_oracle = tune(model, [(t, s) for s, t, _, _ in dev], [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
    print(f"tuned weights on dev: {json.dumps(w)} dev_exact={dev_acc:.3f} dev_oracle={dev_oracle:.3f}")
    res["char_smt_tuned"] = report("char SMT tuned", [pick(c, w) if c else list(t) for c, (_, t, _, _) in zip(nb, test)], test)
    oracle = sum(any(x[0] == list(s) for x in c) for c, (s, _, _, _) in zip(nb, test)) / len(test)
    res["char_smt_tuned"]["oracle_nbest30"] = oracle
    print(f"         gold Sanskrit is in the 30-best list for {oracle:.3f} of test words")
    res["weights"] = w

    print("held-out examples (Prakrit -> predicted Sanskrit | dictionary Sanskrit):")
    for (s, t, sa, pr), c in list(zip(test, nb))[:16]:
        p = pick(c, w) if c else list(t)
        print(f"  {pr} -> {devanagari(p)} | {sa}{'  ✓' if p == list(s) else ''}")
    verse = "जो सहस्सं सहस्साणं संगामे दुज्जए जिए एगं जिणेज्ज अप्पाणं एस से परमो जओ"
    print("verse   :", verse)
    print("sanskrit:", model.text(verse))
    res["minutes"] = (time.time() - t0) / 60
    save = a.save or str(ROOT / f"experiments/027_char_smt/results_inflected{a.inflected}.json")
    Path(save).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"TOTAL minutes={res['minutes']:.1f}")


if __name__ == "__main__":
    main()
