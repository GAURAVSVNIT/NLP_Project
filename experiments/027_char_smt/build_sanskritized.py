"""
Builds Sanskritised copies of the verse benchmarks: every Prakrit word is replaced by the char-SMT
model's best Sanskrit source. Folds, ids and English references stay as they are, and the raw
Prakrit is kept in a `prakrit_raw` column.

    python experiments/027_char_smt/build_sanskritized.py --itihasa <folder with train.sn.csv>

The model is trained on all dictionary pairs (no verse is involved) with 20,000 inflected corpus
pairs and the reranking weights tuned on the dev split (results_inflected20000.json).
"""
import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sanskritize import Sanskritizer  # noqa: E402

spec = importlib.util.spec_from_file_location("run027", ROOT / "experiments/027_char_smt/run.py")
run027 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run027)

SETS = {"data/cv019": "data/cv019_sa", "data/cv_utt": "data/cv_utt_sa", "data/cv_setu": "data/cv_setu_sa"}


def convert_file(model, src, dst):
    with open(src, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
    fields = list(reader.fieldnames) + ["prakrit_raw"]
    for r in rows:
        r["prakrit_raw"] = r["prakrit"]
        r["prakrit"] = model.text(r["prakrit"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--itihasa", required=True)
    a = ap.parse_args()
    import os
    os.chdir(ROOT)
    t0 = time.time()
    pairs = run027.tc.load_pairs()
    corpus = run027.corpus_counts(Path(a.itihasa) / "train.sn.csv")
    model = Sanskritizer.train([(s, t) for s, t, _, _ in pairs], corpus, inflected=20000)
    model.w = json.loads((ROOT / "experiments/027_char_smt/results_inflected20000.json").read_text(encoding="utf-8"))["weights"]
    print(f"model: {len(pairs)} dictionary pairs + 20000 inflected pairs, weights {model.w} ({time.time() - t0:.0f}s)")
    for src, dst in SETS.items():
        for name in ("verses.tsv", "aux_train.tsv"):
            if (ROOT / src / name).exists():
                rows = convert_file(model, ROOT / src / name, ROOT / dst / name)
                print(f"{dst}/{name}: {len(rows)} rows ({time.time() - t0:.0f}s)")
                for r in rows[:2]:
                    print(f"   {r['prakrit_raw'][:70]}\n=> {r['prakrit'][:70]}")


if __name__ == "__main__":
    main()
