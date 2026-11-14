"""
Experiment 012: decode-only sweep on the best Prakrit->English model (Exp 004 v4 LoRA).

No training. Each row changes only generation settings. The baseline row should reproduce
Exp 004 (9.81 BLEU / 25.30 chrF++).

Caveat: the 100-line test set is the only Prakrit->English test set in the repo, so
choosing settings on it is selection on the test. Treat the best row as a hypothesis to
confirm on other data, not as a clean result.

Usage (from project root): .venv/Scripts/python.exe -X utf8 experiments/012_decode_sweep/run_decode_sweep.py
Writes experiments/012_decode_sweep/sweep_results.txt
"""
import sys
from pathlib import Path

import evaluate
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

MODEL_PATH = "models/indictrans2-indic-en-1B"
LORA_PATH = "models/checkpoints/v4_prakrit_english_real_data"
SRC_TAG, TGT_TAG = "hin_Deva", "eng_Latn"
MAX_LEN = 128
BATCH = 8
OUT = Path("experiments/012_decode_sweep/sweep_results.txt")

# name -> generate kwargs (beams fixed per row; repetition/ngram/length vary)
CONFIGS = [
    ("baseline b5 rep1.3 ng3",        dict(num_beams=5,  repetition_penalty=1.3, no_repeat_ngram_size=3)),
    ("beam10 rep1.3 ng3",             dict(num_beams=10, repetition_penalty=1.3, no_repeat_ngram_size=3)),
    ("b5 rep1.0 ng3",                 dict(num_beams=5,  repetition_penalty=1.0, no_repeat_ngram_size=3)),
    ("b5 rep1.15 ng3",                dict(num_beams=5,  repetition_penalty=1.15, no_repeat_ngram_size=3)),
    ("b5 rep1.3 ng4",                 dict(num_beams=5,  repetition_penalty=1.3, no_repeat_ngram_size=4)),
    ("b5 rep1.3 ng3 lenpen1.5",       dict(num_beams=5,  repetition_penalty=1.3, no_repeat_ngram_size=3, length_penalty=1.5)),
    ("b5 rep1.3 ng3 lenpen0.7",       dict(num_beams=5,  repetition_penalty=1.3, no_repeat_ngram_size=3, length_penalty=0.7)),
    ("beam10 rep1.15 ng4 lenpen1.2",  dict(num_beams=10, repetition_penalty=1.15, no_repeat_ngram_size=4, length_penalty=1.2)),
]


def load_test():
    prakrit = [l.strip() for l in open("data/100_test_pra.txt", encoding="utf-8") if l.strip()]
    english = [l.strip() for l in open("data/100_test_eng.txt", encoding="utf-8") if l.strip()]
    assert len(prakrit) == len(english) == 100
    return prakrit, english


def generate_all(model, tok, ip, sources, kwargs):
    raw = []
    pre = ip.preprocess_batch(sources, src_lang=SRC_TAG, tgt_lang=TGT_TAG)
    for i in range(0, len(pre), BATCH):
        enc = tok(pre[i:i + BATCH], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_length=MAX_LEN, **kwargs)
        raw += tok.batch_decode(gen, skip_special_tokens=True)
    # One postprocess call for the whole list (repeated per-batch calls hung in this environment).
    return ip.postprocess_batch(raw, lang=TGT_TAG)


def main():
    prakrit, english = load_test()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    ip = IndicProcessor(inference=True)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.float16).to("cuda")
    model = PeftModel.from_pretrained(base, LORA_PATH).to("cuda")
    model.eval()

    sacre = evaluate.load("sacrebleu")
    chrf = evaluate.load("chrf")
    lines = []
    for name, kwargs in CONFIGS:
        hyps = generate_all(model, tok, ip, prakrit, kwargs)
        b = sacre.compute(predictions=hyps, references=[[r] for r in english])["score"]
        c = chrf.compute(predictions=hyps, references=[[r] for r in english], word_order=2)["score"]
        line = f"{name:32s} BLEU={b:.2f} chrF++={c:.2f}"
        print(line, file=sys.stderr, flush=True)
        lines.append(line)
        OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
