"""Writes demo/examples.json: verses from the demo model's held-out slice (same shuffle as
release() in src/train_eval_cv.py), so the demo never shows a verse the model trained on."""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def held_out(d, frac=0.1):
    with open(ROOT / d / "verses.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    idx = list(range(len(rows)))
    random.Random(2000).shuffle(idx)
    return [rows[i] for i in idx[:round(frac * len(idx))]]


picked = []
for d in ("data/cv019", "data/cv_utt"):
    rows = sorted(held_out(d), key=lambda r: len(r["english"]))
    picked += [{"id": r["id"], "prakrit": r["prakrit"], "english": r["english"].strip("'\" ")}
               for r in rows[len(rows) // 3:][:3]]   # skip the very shortest, keep three mid-length ones
examples = {"translate": picked,
            "sanskrit": ["तस्य पुत्रः प्रियं वचनं वदति", "धर्मः सत्यं च", "आत्मानं जयेत् संग्रामे"]}
(Path(__file__).with_name("examples.json")).write_text(json.dumps(examples, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
for e in picked:
    print(e["id"], e["prakrit"][:60], "|", e["english"][:80])
