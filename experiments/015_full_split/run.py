"""
Experiment 015: full fine-tune of IndicTrans2 indic-en-1B on the 10%-test split (build_split.py).

Scores the untuned model first (zero-shot), then trains and scores the best-eval-loss checkpoint,
overall and per dialect. Env: SEED, EPOCHS, LS (label smoothing), LR, TAG.
Default recipe is the one from "English-to-Prakrit MT via Multilingual Transfer Learning"
(20 epochs, lr 1e-5, label smoothing 0.1, weight decay 0.01).
"""
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import evaluate
import torch
from datasets import Dataset
from IndicTransToolkit.processor import IndicProcessor
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

MODEL = "models/indictrans2-indic-en-1B"
SPLIT = Path("data/split015")
SRC, TGT = "hin_Deva", "eng_Latn"
MAX_LEN, BATCH = 128, 8
SEED = int(os.environ.get("SEED", "42"))
EPOCHS = int(os.environ.get("EPOCHS", "20"))
LS = float(os.environ.get("LS", "0.1"))
LR = float(os.environ.get("LR", "1e-5"))
TAG = os.environ.get("TAG", "paper")
TRAIN_DIALECTS = [d for d in os.environ.get("TRAIN_DIALECTS", "").split(",") if d]  # empty = all
SKIP_ZS = os.environ.get("SKIP_ZS") == "1"
WORK = Path(f"models/015_{TAG}_seed{SEED}")
OUT = Path(f"experiments/015_full_split/results_{TAG}_seed{SEED}.txt")


class LSTrainer(Seq2SeqTrainer):
    """Label-smoothed CE computed here; the Trainer's built-in smoothing strips labels, which
    breaks IndicTrans2's custom model (it builds decoder inputs from labels)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**inputs)
        logits = outputs.logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, label_smoothing=LS)
        return (loss, outputs) if return_outputs else loss


def load(name):
    with open(SPLIT / f"{name}.tsv", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def translate(model, tok, ip_inf, sources):
    raw = []
    for i in range(0, len(sources), BATCH):
        pre = ip_inf.preprocess_batch(sources[i:i + BATCH], src_lang=SRC, tgt_lang=TGT)
        enc = tok(pre, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, num_beams=5, max_length=MAX_LEN,
                                 repetition_penalty=1.3, no_repeat_ngram_size=3)
        raw += tok.batch_decode(gen, skip_special_tokens=True)
    return ip_inf.postprocess_batch(raw, lang=TGT)  # single call (repeated calls hung before)


def score(label, test, hyps):
    bleu, chrf = evaluate.load("sacrebleu"), evaluate.load("chrf")
    groups = defaultdict(list)
    for i, r in enumerate(test):
        groups["ALL"].append(i)
        groups[r["dialect"]].append(i)
    lines = []
    for g, ids in groups.items():
        h = [hyps[i] for i in ids]
        refs = [[test[i]["english"]] for i in ids]
        b = bleu.compute(predictions=h, references=refs)["score"]
        c = chrf.compute(predictions=h, references=refs, word_order=2)["score"]
        lines.append(f"{label} [{g} n={len(ids)}] BLEU={b:.2f} chrF++={c:.2f}")
    return lines


def main():
    train, val, test = load("train"), load("val"), load("test")
    if TRAIN_DIALECTS:  # cross-dialect: train/val restricted, test stays the full 10% split
        train = [r for r in train if r["dialect"] in TRAIN_DIALECTS]
        val = [r for r in val if r["dialect"] in TRAIN_DIALECTS]
    print(f"train={len(train)} val={len(val)} test={len(test)} tag={TAG} seed={SEED} "
          f"epochs={EPOCHS} ls={LS} lr={LR}", file=sys.stderr, flush=True)
    ip, ip_inf = IndicProcessor(inference=False), IndicProcessor(inference=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float32).to("cuda")
    test_src = [r["prakrit"] for r in test]
    report = []

    if not SKIP_ZS:
        model.eval()
        zs = score("zero-shot", test, translate(model, tok, ip_inf, test_src))
        report += zs
        print("\n".join(zs), flush=True)

    model.gradient_checkpointing_enable()
    model.train()

    def ds(rs):
        src = ip.preprocess_batch([r["prakrit"] for r in rs], src_lang=SRC, tgt_lang=TGT)
        tgt = ip.preprocess_batch([r["english"] for r in rs], src_lang=TGT, is_target=True)
        return Dataset.from_dict({"src": src, "tgt": tgt})

    def pre(b):
        enc = tok(b["src"], truncation=True, max_length=MAX_LEN)
        enc["labels"] = tok(text_target=b["tgt"], truncation=True, max_length=MAX_LEN)["input_ids"]
        return enc

    tr = ds(train).map(pre, batched=True, remove_columns=["src", "tgt"])
    va = ds(val).map(pre, batched=True, remove_columns=["src", "tgt"])
    args = Seq2SeqTrainingArguments(
        output_dir=str(WORK), per_device_train_batch_size=4, per_device_eval_batch_size=4,
        gradient_accumulation_steps=4, learning_rate=LR, num_train_epochs=EPOCHS, weight_decay=0.01,
        seed=SEED, warmup_ratio=0.05, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, save_only_model=True, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", logging_steps=20, bf16=True, report_to=[])
    trainer = LSTrainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
                        processing_class=tok)
    trainer.train()
    model.eval()

    hyps = translate(model, tok, ip_inf, test_src)
    ft = score(f"full-FT {TAG} (train={TRAIN_DIALECTS or 'all'})", test, hyps)
    report += ft
    print("\n".join(ft), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(report) + "\n\n" + "\n".join(
        f"{r['dialect']}\t{r['english']}\t{h}" for r, h in zip(test, hyps)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
