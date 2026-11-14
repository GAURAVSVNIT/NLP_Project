"""Exp 018: full fine-tune of IndicTrans2 indic-en-1B (all weights), Prakrit->English."""
import csv
import sys
from pathlib import Path

import sacrebleu
import torch
from datasets import Dataset
from IndicTransToolkit.processor import IndicProcessor
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

MODEL = "models/indictrans2-indic-en-1B"
SRC, TGT = "hin_Deva", "eng_Latn"
MAX_LEN, VAL, BATCH = 128, 100, 8
import os
SEED = int(os.environ.get("SEED", "42"))
EPOCHS = int(os.environ.get("EPOCHS", "6"))
LS = float(os.environ.get("LS", "0.0"))
TAG = os.environ.get("TAG", "paper")
WORK = Path(f"models/018_bigpool_{TAG}_seed{SEED}")
OUT = Path(f"experiments/018_bigpool/results_{TAG}_seed{SEED}.txt")


class LSTrainer(Seq2SeqTrainer):
    """Label-smoothed CE computed here; Trainer's built-in smoothing strips labels, which
    breaks IndicTrans2's custom model (it builds decoder inputs from labels)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**inputs)
        logits = outputs.logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, label_smoothing=LS)
        return (loss, outputs) if return_outputs else loss


def load_tsv(path):
    with open(path, encoding="utf-8") as f:
        return [(r["prakrit"], r["english"]) for r in csv.DictReader(f, delimiter="\t")]


def main():
    train_rows, val_rows = load_tsv("data/split018_train.tsv"), load_tsv("data/split018_val.tsv")
    print(f"train={len(train_rows)} val={len(val_rows)}", file=sys.stderr, flush=True)

    ip = IndicProcessor(inference=False)
    ip_inf = IndicProcessor(inference=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float32).to("cuda")
    model.gradient_checkpointing_enable()

    def ds(rs):
        src = ip.preprocess_batch([a for a, _ in rs], src_lang=SRC, tgt_lang=TGT)
        tgt = ip.preprocess_batch([b for _, b in rs], src_lang=TGT, is_target=True)
        return Dataset.from_dict({"src": src, "tgt": tgt})

    def pre(b):
        enc = tok(b["src"], truncation=True, max_length=MAX_LEN)
        enc["labels"] = tok(text_target=b["tgt"], truncation=True, max_length=MAX_LEN)["input_ids"]
        return enc

    tr = ds(train_rows).map(pre, batched=True, remove_columns=["src", "tgt"])
    va = ds(val_rows).map(pre, batched=True, remove_columns=["src", "tgt"])
    args = Seq2SeqTrainingArguments(
        output_dir=str(WORK), per_device_train_batch_size=4, per_device_eval_batch_size=4,
        gradient_accumulation_steps=4, learning_rate=1e-5, num_train_epochs=EPOCHS, weight_decay=0.01, seed=SEED,
        warmup_ratio=0.05, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, save_only_model=True,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        logging_steps=20, bf16=True, report_to=[])
    trainer = LSTrainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
                             processing_class=tok)
    trainer.train()
    model.eval()

    test_src = [l.strip() for l in open("data/100_test_pra.txt", encoding="utf-8") if l.strip()]
    test_ref = [l.strip() for l in open("data/100_test_eng.txt", encoding="utf-8") if l.strip()]
    raw = []
    for i in range(0, len(test_src), BATCH):
        pre_b = ip_inf.preprocess_batch(test_src[i:i + BATCH], src_lang=SRC, tgt_lang=TGT)
        enc = tok(pre_b, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, num_beams=5, max_length=MAX_LEN,
                                 repetition_penalty=1.3, no_repeat_ngram_size=3)
        raw += tok.batch_decode(gen, skip_special_tokens=True)
    hyps = ip_inf.postprocess_batch(raw, lang=TGT)  # single call, as in Exp 012
    b = sacrebleu.corpus_bleu(hyps, [test_ref]).score
    c = sacrebleu.corpus_chrf(hyps, [test_ref], word_order=2).score
    line = f"IndicTrans2-1B full FT b5 rep1.3 ng3: BLEU={b:.2f} chrF++={c:.2f}"
    print(line, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(line + "\n" + "\n".join(hyps) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
