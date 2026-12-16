"""
Fixed training and evaluation entry point for every experiment node (called by scripts/run.sh).

Protocol: 5-fold cross-validation on the Gaha Sattasai verses in <data_dir>/verses.tsv.
For each fold a fresh copy of the base model is fine-tuned on the other folds' verses plus the
auxiliary rows the config names, the epoch with the lowest validation loss is kept, and the
held-out fold is translated and scored. Scores are pooled over all verses, so every verse is
tested exactly once by a model that never saw it.

What a node changes lives in configs/experiment.json (and in this code, when the idea needs it).
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import sacrebleu
import torch
import transformers
from datasets import Dataset
from IndicTransToolkit.processor import IndicProcessor
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback)

try:   # advisory run signals for the dashboard; a missing or broken helper never stops a run
    import orx_run as orx
except Exception:
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

DEFAULTS = {
    "name": "unnamed",
    "model": "indictrans2-indic-en-1B",
    "data_dir": "data/cv019",
    "src_tag": "hin_Deva",          # a tag, or {"verse": tag, "templated": tag, "agama": tag, "default": tag}
    "tgt_tag": "eng_Latn",
    "aux_subsets": ["templated", "agama"],
    "folds": [0, 1, 2, 3, 4],
    "seed": 42,
    "val_frac": 0.1,
    "epochs": 20,
    "lr": 1e-5,
    "label_smoothing": 0.1,
    "weight_decay": 0.01,
    "warmup_ratio": 0.05,
    "train_batch": 4,
    "grad_accum": 4,
    "max_len": 128,
    "decode": {"num_beams": 5, "repetition_penalty": 1.3, "no_repeat_ngram_size": 3, "batch": 16},
    "zero_shot": True,
    "preflight": True,
    "early_stop_patience": 0,   # epochs without a better validation loss before a fold stops; 0 = run all epochs
    "pretrain": None,           # stage 1 before the folds, see pretrain()
    "lexicon_pairs": None,      # {"max_words": 6}: dictionary entries matched in the verses become training rows
    "train_sets": None,         # data dirs whose other-fold verses are trained on; default [data_dir]
    "test_sets": None,          # data dirs whose held-out fold is scored; default [data_dir]
    "vocab_ext": None,          # {"dir": "data/vocab_ext/k8000", "init": "sanskrit"}: see src/vocab_ext.py
    "mono": None,               # stage 1b after stage 1: {"mask_prob": 0.15, "mix": 1, ...}, see mono_stage()
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB = {}                      # set by main() when the config extends the source vocabulary
RUN = None                      # the run reporter, set by main() once the stage plan is declared


def log(msg):
    print(msg, flush=True)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [{k: (v or "").replace("\r", "") for k, v in r.items()} for r in csv.DictReader(f, delimiter="\t")]


def score(hyps, refs):
    return (sacrebleu.corpus_bleu(hyps, [refs]).score,
            sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)


def tag_of(cfg, subset):
    t = cfg["src_tag"]
    return t if isinstance(t, str) else t.get(subset, t["default"])


def by_tag(cfg, rows):
    """Row indices grouped by source tag, in first-seen order."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(tag_of(cfg, r["subset"]), []).append(i)
    return groups


def prep_sources(ip, cfg, rows):
    out = [None] * len(rows)
    for tag, ids in by_tag(cfg, rows).items():
        pre = ip.preprocess_batch([rows[i]["prakrit"] for i in ids], src_lang=tag, tgt_lang=cfg["tgt_tag"])
        for i, p in zip(ids, pre):
            out[i] = p
    return out


@torch.no_grad()
def translate(model, tok, ip_inf, cfg, rows):
    """Beam-search translation. Each tag group is preprocessed and postprocessed as one unit,
    because the inference processor pairs the two calls through an internal queue."""
    d = cfg["decode"]
    model.eval()
    hyps = [None] * len(rows)
    for tag, ids in by_tag(cfg, rows).items():
        pre = ip_inf.preprocess_batch([rows[i]["prakrit"] for i in ids], src_lang=tag, tgt_lang=cfg["tgt_tag"])
        raw = []
        for j in range(0, len(pre), d["batch"]):
            enc = tok(pre[j:j + d["batch"]], return_tensors="pt", padding=True, truncation=True,
                      max_length=cfg["max_len"]).to(model.device)
            gen = model.generate(**enc, num_beams=d["num_beams"], max_length=cfg["max_len"],
                                 repetition_penalty=d["repetition_penalty"],
                                 no_repeat_ngram_size=d["no_repeat_ngram_size"])
            raw += tok.batch_decode(gen, skip_special_tokens=True)
            del enc, gen
            if DEVICE == "cuda":   # beam search leaves many cached blocks of different sizes behind
                torch.cuda.empty_cache()
        post = ip_inf.postprocess_batch(raw, lang=cfg["tgt_tag"])
        for i, h in zip(ids, post):
            hyps[i] = h
    return hyps


class LSTrainer(Seq2SeqTrainer):
    """Label-smoothed cross-entropy computed here: the Trainer's built-in smoothing strips the
    labels, and IndicTrans2's model builds its decoder inputs from them."""
    label_smoothing = 0.0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**inputs)
        logits = outputs.logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100,
            label_smoothing=self.label_smoothing)
        return (loss, outputs) if return_outputs else loss


class KeepBest(TrainerCallback):
    """Keeps the weights of the epoch with the lowest validation loss in host memory.
    Same selection rule as load_best_model_at_end, without writing 4 GB checkpoints to disk."""

    def __init__(self, patience=0):
        self.best, self.epoch, self.state, self.history = float("inf"), None, None, []
        self.patience, self.best_at = patience, 0

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        loss = (metrics or {}).get("eval_loss")
        if loss is None:
            return
        self.history.append(round(loss, 4))
        if loss < self.best:
            self.best, self.epoch, self.best_at = loss, state.epoch, len(self.history)
            self.state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        elif self.patience and len(self.history) - self.best_at >= self.patience:
            control.should_training_stop = True   # the kept weights are already the best seen


def build_dataset(tok, ip, cfg, rows):
    src = prep_sources(ip, cfg, rows)
    tgt = ip.preprocess_batch([r["english"] for r in rows], src_lang=cfg["tgt_tag"], is_target=True)
    enc = tok(src, truncation=True, max_length=cfg["max_len"])
    labels = tok(text_target=tgt, truncation=True, max_length=cfg["max_len"])["input_ids"]
    return Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                              "labels": labels})


def load_model(model_path, init_state=None):
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, trust_remote_code=True,
                                                  torch_dtype=torch.float32)
    if VOCAB:   # extended source vocabulary: new embedding rows, computed once from the base model
        import vocab_ext
        if "rows" not in VOCAB:
            VOCAB["rows"] = vocab_ext.new_rows(model.model.encoder.embed_tokens.weight.detach().cpu(),
                                               VOCAB["dir"], VOCAB["init"], VOCAB["seed"], VOCAB["rescale"])
            log(f"VOCAB extended source vocabulary: +{VOCAB['rows'].shape[0]} pieces from {VOCAB['dir']}, "
                f"init={VOCAB['init']} (fell back to old pieces for {getattr(VOCAB['rows'], 'fallback', 0)}), "
                f"new-row norm={VOCAB['rows'].norm(dim=1).mean():.3f} old-row norm="
                f"{model.model.encoder.embed_tokens.weight.norm(dim=1).mean():.3f}")
        vocab_ext.extend(model, VOCAB["rows"])
    if init_state is not None:
        model.load_state_dict(init_state)
    return model.to(DEVICE)


def pretrain_rows(cfg, n=None):
    """Stage-1 training pairs: Sanskrit-English verses, optionally rewritten into Prakrit-like
    spelling by the sound-change converter (cfg["pretrain"]["convert"] == "sa2pra")."""
    pc = cfg["pretrain"]
    root = Path(os.environ.get("PRAKRIT_DATA_EXT",
                               Path(os.environ.get("PRAKRIT_MODELS", "models")).parent / "data_ext")) / pc["corpus"]
    with open(root / "train.sn", encoding="utf-8") as f:
        src = [line.rstrip("\n").replace("\r", "") for line in f]
    with open(root / "train.en", encoding="utf-8") as f:
        tgt = [line.rstrip("\n").replace("\r", "") for line in f]
    assert len(src) == len(tgt), (len(src), len(tgt))
    pairs = [(a, b) for a, b in zip(src, tgt) if a.strip() and b.strip()]
    random.Random(pc.get("seed", 42)).shuffle(pairs)
    pairs = pairs[:n or pc.get("n") or len(pairs)]
    if pc.get("convert") in ("sa2pra", "noise"):
        from soundchange import Converter, NoiseConverter
        conv = Converter.load("data/lexicon/sa2pra_rules.json")
        if pc["convert"] == "noise":   # control: as much change as the converter makes, placed at random
            words = sorted({w for a, _ in pairs[:3000] for w in a.split()})[:6000]
            conv = NoiseConverter.calibrated(conv, words)
            log(f"PRETRAIN noise control rate={conv.theta:.3f} converter_distance={conv.target:.3f} "
                f"noise_distance={conv.reached:.3f} words={len(words)}")
        srcs = [conv.convert_text(a) for a, _ in pairs]
    else:
        srcs = [a for a, _ in pairs]
    for (a, b), c in list(zip(pairs, srcs))[:3]:
        log(f"PRETRAIN sample source={c!r} (from {a!r}) target={b[:80]!r}")
    return [{"prakrit": c, "english": b, "subset": "pretrain"} for (_, b), c in zip(pairs, srcs)]


def pretrain(cfg, tok, ip, model_path, rows, max_steps=-1):
    """Stage 1: train the base model on the synthetic pairs and return the weights (in host memory)
    that every fold then starts from. No verse is involved, so the folds stay clean."""
    pc = cfg["pretrain"]
    model = load_model(model_path)
    model.gradient_checkpointing_enable()
    model.train()
    if (cfg.get("vocab_ext") or {}).get("warmup"):
        embed_warmup(cfg, tok, ip, model, rows, cfg["vocab_ext"]["warmup"], max_steps)
    args = Seq2SeqTrainingArguments(
        output_dir="work/trainer_pretrain", per_device_train_batch_size=pc.get("batch", 16),
        gradient_accumulation_steps=pc.get("grad_accum", 2), learning_rate=pc.get("lr", 3e-5),
        num_train_epochs=pc.get("epochs", 1), max_steps=max_steps, weight_decay=cfg["weight_decay"],
        seed=cfg["seed"], warmup_ratio=cfg["warmup_ratio"], eval_strategy="no", save_strategy="no",
        logging_steps=100, bf16=(DEVICE == "cuda"), report_to=[], disable_tqdm=True)
    trainer = LSTrainer(model=model, args=args, train_dataset=build_dataset(tok, ip, cfg, rows),
                        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
                        processing_class=tok)
    trainer.label_smoothing = cfg["label_smoothing"]
    trainer.train()
    del trainer
    model.eval()
    state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    return model, state


def mono_rows(cfg, n=None):
    """Monolingual Prakrit lines (Exp 031; benchmark verses already removed) for the masked stage."""
    mc = cfg["mono"]
    with open(mc.get("file", "data/mono/prakrit_mono.tsv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if not mc.get("varieties") or r["variety"] in mc["varieties"]]
    random.Random(cfg["seed"]).shuffle(rows)
    return [{"prakrit": r["devanagari"], "subset": "pretrain"} for r in rows[:n or len(rows)]]


def mask_tokens(ids, tok, prob, gen):
    """BERT-style masking of one tokenised line: of the chosen pieces 80% become <unk> (the source
    vocabulary has no mask piece), 10% a random piece, 10% stay. The two language tags and </s> are
    never chosen. Returns masked ids and labels (-100 where nothing is predicted)."""
    ids = torch.tensor(ids)
    labels = torch.full_like(ids, -100)
    cand = torch.arange(2, len(ids) - 1)
    if len(cand) == 0:
        return ids, labels
    pick = cand[torch.rand(len(cand), generator=gen) < prob]
    if len(pick) == 0:
        pick = cand[torch.randint(len(cand), (1,), generator=gen)]
    labels[pick] = ids[pick]
    r = torch.rand(len(pick), generator=gen)
    ids[pick[r < 0.8]] = tok.unk_token_id
    rnd = pick[(r >= 0.8) & (r < 0.9)]
    ids[rnd] = torch.randint(4, tok.src_vocab_size, (len(rnd),), generator=gen)
    return ids, labels


def mono_stage(cfg, tok, ip, model, mono, trans, max_steps=-1, run=None):
    """Stage 1b: masked-piece prediction on real Prakrit with the encoder alone. The decoder's
    vocabulary is English only, so Prakrit cannot be generated; the encoder's output at a masked
    position is scored against the (tied) source embedding matrix instead. After every `mix`
    masked batches one translation batch from the stage-1 corpus keeps encoder and decoder aligned."""
    mc = cfg["mono"]
    gen = torch.Generator().manual_seed(cfg["seed"])
    src = prep_sources(ip, cfg, mono)
    enc_ids = tok(src, truncation=True, max_length=cfg["max_len"])["input_ids"]
    tds = build_dataset(tok, ip, cfg, trans) if trans else None
    coll = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)
    bs, accum, mix = mc.get("batch", 16), mc.get("grad_accum", 2), mc.get("mix", 1)
    n_mlm = (len(enc_ids) // bs) * mc.get("epochs", 1)
    steps = n_mlm // accum if max_steps < 0 else max_steps
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=mc.get("lr", 3e-5),
                            weight_decay=cfg["weight_decay"])
    sched = transformers.get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * steps), steps)
    emb = model.model.encoder.embed_tokens.weight
    model.gradient_checkpointing_enable()
    model.train()
    order = [i for _ in range(mc.get("epochs", 1)) for i in torch.randperm(len(enc_ids), generator=gen).tolist()]
    t_order = torch.randperm(len(tds), generator=gen).tolist() if tds else []
    pos = tpos = 0
    acc = {"mlm": [], "tr": [], "hit": []}
    log(f"MONO lines={len(enc_ids)} optimizer steps={steps} settings={json.dumps(mc, sort_keys=True)}")
    if run is not None:   # the only stage whose length the run itself decides
        run.phase("mono", total=steps, unit="steps")
    for step in range(1, steps + 1):
        for micro in range(accum):
            batch_ix = [order[(pos + j) % len(order)] for j in range(bs)]
            pos += bs
            pairs = [mask_tokens(enc_ids[i], tok, mc.get("mask_prob", 0.15), gen) for i in batch_ix]
            L = max(len(x) for x, _ in pairs)
            ids = torch.full((bs, L), tok.pad_token_id)
            lab = torch.full((bs, L), -100)
            att = torch.zeros((bs, L), dtype=torch.long)
            for j, (x, y) in enumerate(pairs):
                ids[j, :len(x)], lab[j, :len(y)], att[j, :len(x)] = x, y, 1
            ids, lab, att = ids.to(DEVICE), lab.to(DEVICE), att.to(DEVICE)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                h = model.model.encoder(input_ids=ids, attention_mask=att).last_hidden_state
                sel = lab != -100
                logits = torch.nn.functional.linear(h[sel], emb).float()
            loss = torch.nn.functional.cross_entropy(logits, lab[sel])
            (loss / accum).backward()
            acc["mlm"].append(loss.item())
            acc["hit"].append((logits.argmax(-1) == lab[sel]).float().mean().item())
            if tds and (pos // bs) % mix == 0:
                tb = coll([tds[t_order[(tpos + j) % len(t_order)]] for j in range(mc.get("trans_batch", 8))])
                tpos += mc.get("trans_batch", 8)
                tb = {k: v.to(DEVICE) for k, v in tb.items()}
                with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                    out = model(**tb)
                tl = torch.nn.functional.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)),
                                                       tb["labels"].view(-1), ignore_index=-100,
                                                       label_smoothing=cfg["label_smoothing"])
                (tl / accum).backward()
                acc["tr"].append(tl.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0 or step == steps:
            mean = lambda v: sum(v) / len(v) if v else float("nan")
            log(f"MONO step {step}/{steps} masked_loss={mean(acc['mlm']):.4f} masked_acc={mean(acc['hit']):.3f} "
                f"translation_loss={mean(acc['tr']):.4f}")
            if run is not None:
                run.step(step, masked_loss=mean(acc["mlm"]), masked_acc=mean(acc["hit"]))
            acc = {"mlm": [], "tr": [], "hit": []}
    del opt, sched
    model.eval()
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def mono_cache(cfg):
    """Stage-1b weights: keyed by the stage-1 file and everything the masked stage uses."""
    h = hashlib.sha1((stage1_cache(cfg).name + json.dumps(cfg["mono"], sort_keys=True)).encode("utf-8"))
    h.update(Path(cfg["mono"].get("file", "data/mono/prakrit_mono.tsv")).read_bytes())
    return Path(os.environ.get("PRAKRIT_MODELS", "models")) / "stage1_cache" / f"mono_{h.hexdigest()[:16]}.pt"


def embed_warmup(cfg, tok, ip, model, rows, warm, max_steps=-1):
    """Embedding-only warm-up before stage 1 (as in in-place tokenizer expansion, arXiv 2610.15373):
    only the new source-embedding rows train; the backbone and the inherited rows stay fixed.
    Weight decay is off, because decoupled decay would shrink inherited rows whose gradients are
    masked; the inherited rows are also checked and restored bit-exactly afterwards."""
    pc = cfg["pretrain"]
    emb = model.model.encoder.embed_tokens.weight
    old_n = emb.shape[0] - VOCAB["rows"].shape[0]
    trainable = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    emb.requires_grad_(True)
    inherited = emb.detach()[:old_n].clone()

    def mask(g):
        g = g.clone()
        g[:old_n] = 0
        return g
    hook = emb.register_hook(mask)
    args = Seq2SeqTrainingArguments(
        output_dir="work/trainer_warmup", per_device_train_batch_size=pc.get("batch", 16),
        gradient_accumulation_steps=pc.get("grad_accum", 2), learning_rate=warm.get("lr", 1e-4),
        num_train_epochs=warm.get("epochs", 1), max_steps=max_steps, weight_decay=0.0,
        seed=cfg["seed"], warmup_ratio=cfg["warmup_ratio"], eval_strategy="no", save_strategy="no",
        logging_steps=100, bf16=(DEVICE == "cuda"), report_to=[], disable_tqdm=True)
    trainer = LSTrainer(model=model, args=args, train_dataset=build_dataset(tok, ip, cfg, rows),
                        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
                        processing_class=tok)
    trainer.label_smoothing = cfg["label_smoothing"]
    trainer.train()
    del trainer
    hook.remove()
    with torch.no_grad():
        drift = (emb[:old_n] - inherited.to(emb.device)).abs().max().item()
        emb[:old_n] = inherited.to(emb.device)
        new_norm = emb[old_n:].norm(dim=1).mean().item()
    for n, p in model.named_parameters():
        p.requires_grad_(trainable[n])
    log(f"WARMUP new rows only: {emb.shape[0] - old_n} rows, settings={json.dumps(warm, sort_keys=True)}, "
        f"inherited-row max drift before restore {drift:.3g}, new-row norm after {new_norm:.3f}")
    free_gpu()


def stage1_cache(cfg):
    """File that holds the stage-1 weights for this exact stage-1 setup. Stage 1 never sees a
    verse, so every experiment with the same setup can start from the same file."""
    spec = {k: cfg[k] for k in ("pretrain", "model", "src_tag", "tgt_tag", "seed", "label_smoothing",
                                "weight_decay", "warmup_ratio", "max_len")}
    if cfg.get("vocab_ext"):   # only when set, so that existing setups keep their cache files
        spec["vocab_ext"] = cfg["vocab_ext"]
    h = hashlib.sha1(json.dumps(spec, sort_keys=True).encode("utf-8"))
    if cfg.get("vocab_ext"):
        h.update((Path(cfg["vocab_ext"]["dir"]) / "pieces.tsv").read_bytes())
    if cfg["pretrain"].get("convert") in ("sa2pra", "noise"):
        h.update(Path("data/lexicon/sa2pra_rules.json").read_bytes())
        h.update(Path("src/soundchange.py").read_bytes())
    return Path(os.environ.get("PRAKRIT_MODELS", "models")) / "stage1_cache" / f"{h.hexdigest()[:16]}.pt"


def lexicon_rows(cfg, verses):
    """Dictionary entries that match a word of the verses (source side only), as word -> gloss pairs."""
    from lexicon import Lexicon, tokens
    lex, seen, rows = Lexicon(), set(), []
    max_words = (cfg["lexicon_pairs"] or {}).get("max_words", 6)
    for v in verses:
        for t in tokens(v["prakrit"]):
            for e in lex.analyse(t)[0]:
                gloss = e["english"].split(" ; ")[0].split(". ")[0].strip(" .")
                gloss = " ".join(gloss.split()[:max_words])
                if gloss and e["headword"] not in seen:
                    seen.add(e["headword"])
                    rows.append({"prakrit": e["headword"], "english": gloss, "subset": "lexicon"})
    return rows


def fine_tune(cfg, tok, ip, model_path, train_rows, val_rows, tag, max_steps=-1, init_state=None):
    """Fine-tunes a fresh copy of the base model (or of the stage-1 weights) and returns it with
    the best-epoch weights loaded."""
    model = load_model(model_path, init_state)
    model.gradient_checkpointing_enable()
    model.train()
    args = Seq2SeqTrainingArguments(
        output_dir=f"work/trainer_{tag}", per_device_train_batch_size=cfg["train_batch"],
        per_device_eval_batch_size=16, gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"], num_train_epochs=cfg["epochs"], max_steps=max_steps,
        weight_decay=cfg["weight_decay"], seed=cfg["seed"], warmup_ratio=cfg["warmup_ratio"],
        eval_strategy="epoch", save_strategy="no", logging_steps=50,
        bf16=(DEVICE == "cuda"), report_to=[], disable_tqdm=True)
    keep = KeepBest(cfg["early_stop_patience"])
    trainer = LSTrainer(model=model, args=args,
                        train_dataset=build_dataset(tok, ip, cfg, train_rows),
                        eval_dataset=build_dataset(tok, ip, cfg, val_rows),
                        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
                        processing_class=tok, callbacks=[keep])
    trainer.label_smoothing = cfg["label_smoothing"]
    trainer.train()
    if keep.state is None:  # a step-capped run ends before the first epoch boundary
        trainer.evaluate()
    if cfg.get("select", "best") == "best":
        model.load_state_dict(keep.state)
    keep.state = None
    del trainer
    model.eval()
    return model, keep


def release(cfg, tok, ip, ip_inf, model_path, sets, train_dirs, aux, init_state):
    """Demo model: one fine-tune on every verse of the training sets (a tenth held out for early
    stopping) instead of the folds, saved in bf16 with the base model's tokenizer and code files.
    Its validation scores are no benchmark: the folds' pooled scores remain the results."""
    import shutil
    if RUN is not None:
        RUN.phase("release")
    train, val = [], []
    for d in train_dirs:
        idx = list(range(len(sets[d])))
        random.Random(2000).shuffle(idx)
        n_val = round(cfg["val_frac"] * len(idx))
        val += [sets[d][i] for i in idx[:n_val]]
        train += [sets[d][i] for i in idx[n_val:]]
    log(f"RELEASE train={len(train) + len(aux)} (verses={len(train)}, aux={len(aux)}) val={len(val)}")
    model, keep = fine_tune(cfg, tok, ip, model_path, train + aux, val, "release", init_state=init_state)
    log(f"RELEASE best_epoch={keep.epoch:.0f} best_val_loss={keep.best:.4f} val_loss_by_epoch={keep.history}")
    out = Path(os.environ.get("PRAKRIT_MODELS", "models")) / "release" / cfg["name"]
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in Path(VOCAB.get("tok_path", model_path)).iterdir():   # tokenizer, dictionaries, remote code
        if f.is_file() and not f.name.endswith((".bin", ".safetensors", ".pt")) and ".index." not in f.name:
            shutil.copy2(f, tmp / f.name)
    model.to(torch.bfloat16).save_pretrained(tmp, safe_serialization=True)
    (tmp / "prakrit_release.json").write_text(json.dumps(
        {"src_tag": cfg["src_tag"], "tgt_tag": cfg["tgt_tag"], "decode": cfg["decode"], "max_len": cfg["max_len"],
         "commit": os.environ.get("ORX_COMMIT"), "run": os.environ.get("ORX_RUN_ID"),
         "train_sets": [Path(d).name for d in train_dirs], "best_epoch": keep.epoch}, indent=1), encoding="utf-8")
    del model
    free_gpu()
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    log(f"RELEASE saved to {out} files={sorted(p.name for p in out.iterdir())}")

    # Reload exactly what was saved, as the demo will, and translate the held-out verses.
    m = AutoModelForSeq2SeqLM.from_pretrained(out, trust_remote_code=True, torch_dtype=torch.bfloat16).to(DEVICE)
    t2 = AutoTokenizer.from_pretrained(out, trust_remote_code=True)
    hs = translate(m, t2, ip_inf, cfg, val)
    for d in train_dirs:
        ids = [i for i, v in enumerate(val) if v["set"] == Path(d).name]
        b, c = score([hs[i] for i in ids], [val[i]["english"] for i in ids])
        log(f"RELEASE reload check set={Path(d).name} n={len(ids)} BLEU={b:.2f} chrF++={c:.2f} "
            f"(early-stopping slice, not a benchmark)")
    for v, h in list(zip(val, hs))[:3]:
        log(f"RELEASE sample {v['id']}: {v['prakrit']} => {h}")
    gpu_note("release")


def free_gpu():
    """Call after `del model` so the next fold starts with an empty GPU."""
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def gpu_note(phase):
    """Peak GPU memory of the phase that just ended. The cluster cancels a job whose GPU memory
    stays above its shard allowance (about 1019 MiB per shard), so the margin must be visible."""
    if DEVICE != "cuda":
        return
    mib = 2 ** 20
    try:   # not every allocator backend keeps every statistic
        log(f"GPU {phase}: peak allocated {torch.cuda.max_memory_allocated() / mib:.0f} MiB, "
            f"peak reserved {torch.cuda.max_memory_reserved() / mib:.0f} MiB, "
            f"reserved now {torch.cuda.memory_reserved() / mib:.0f} MiB")
        torch.cuda.reset_peak_memory_stats()
    except RuntimeError as e:
        log(f"GPU {phase}: memory statistics unavailable ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.json")
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    with open(a.config, encoding="utf-8") as f:
        user = json.load(f)
    cfg.update({k: v for k, v in user.items() if k != "decode"})
    cfg["decode"] = {**DEFAULTS["decode"], **user.get("decode", {})}

    log("CONFIG " + json.dumps(cfg, sort_keys=True, ensure_ascii=False))
    if cfg.get("task") == "en2pra":   # English -> Prakrit on a fixed split: src/en2pra.py
        import en2pra
        return en2pra.run(cfg)
    log(f"ENV torch={torch.__version__} transformers={transformers.__version__} sacrebleu={sacrebleu.__version__} "
        f"device={DEVICE} gpu={torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'none'} "
        f"commit={os.environ.get('ORX_COMMIT', 'unknown')} run={os.environ.get('ORX_RUN_ID', 'none')} "
        f"slurm_job={os.environ.get('SLURM_JOB_ID', 'none')} slurm_gres={os.environ.get('SLURM_JOB_GRES', 'unset')} "
        f"alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'unset')}")
    if DEVICE != "cuda" and os.environ.get("ALLOW_CPU") != "1":
        sys.exit("No GPU visible. Set ALLOW_CPU=1 only for a functional test.")

    model_path = str(Path(os.environ.get("PRAKRIT_MODELS", "models")) / cfg["model"])
    # Every set is split into the same five folds. Fold k trains on the other folds of the training
    # sets and scores fold k of every test set, so a test verse is never seen in training, and a set
    # that is tested but not trained on measures transfer from the other dialect.
    train_dirs = cfg["train_sets"] or [cfg["data_dir"]]
    test_dirs = cfg["test_sets"] or [cfg["data_dir"]]
    sets = {}
    for d in dict.fromkeys(train_dirs + test_dirs):
        rows = read_tsv(Path(d) / "verses.tsv")
        for v in rows:
            v["subset"], v["fold"], v["set"] = "verse", int(v["fold"]), Path(d).name
        sets[d] = rows
    main_train, main_test = sets[train_dirs[0]], sets[test_dirs[0]]
    aux = [r for r in read_tsv(Path(cfg["data_dir"]) / "aux_train.tsv") if r["subset"] in cfg["aux_subsets"]]
    if cfg["lexicon_pairs"]:
        aux += lexicon_rows(cfg, [v for d in test_dirs for v in sets[d]])
    aux_counts = {x: sum(1 for r in aux if r["subset"] == x) for x in sorted({r["subset"] for r in aux})}
    log(f"DATA train_sets={[(Path(d).name, len(sets[d])) for d in train_dirs]} "
        f"test_sets={[(Path(d).name, len(sets[d])) for d in test_dirs]} aux_train={len(aux)} aux_by_subset={aux_counts}")
    for r in [r for r in aux if r["subset"] == "lexicon"][:5]:
        log(f"LEXICON sample {r['prakrit']} -> {r['english']}")

    tok_path = model_path
    if cfg["vocab_ext"]:
        import vocab_ext
        tok_path = vocab_ext.tokenizer_dir(model_path, cfg["vocab_ext"]["dir"])
        VOCAB.update(dir=cfg["vocab_ext"]["dir"], init=cfg["vocab_ext"]["init"], seed=cfg["seed"], tok_path=tok_path,
                     rescale=cfg["vocab_ext"].get("rescale", False))
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    if cfg["vocab_ext"]:
        sample = next(v["prakrit"] for v in main_test)
        log(f"VOCAB tokenizer from {tok_path}: src vocab {tok.src_vocab_size}; "
            f"sample {tok.convert_ids_to_tokens(tok(IndicProcessor(inference=True).preprocess_batch([sample], src_lang=tag_of(cfg, 'verse'), tgt_lang=cfg['tgt_tag']))['input_ids'][0])}")
    ip, ip_inf = IndicProcessor(inference=False), IndicProcessor(inference=True)
    out_dir = Path(os.environ.get("PRAKRIT_OUT", "outputs")) / cfg["name"] / os.environ.get(
        "ORX_RUN_ID", time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # What the run dashboard draws (see src/orx_run.py): every stage this config goes through, then one
    # `::orx::` line per stage boundary and per measure. A stage whose length only the run knows announces
    # its own total at the stage itself (the masked stage's optimizer steps); the fixed ones get it here.
    # The preflight runs a shortened pass over each stage it exercises: stage 1, stage 1b, a fold, decoding.
    checks = 2 + (2 if cfg["pretrain"] and cfg["mono"] else 1 if cfg["pretrain"] else 0)
    stages = [{"phase": "preflight", "of": checks, "unit": "checks"}] if cfg["preflight"] else []
    if cfg["pretrain"]:
        stages.append({"phase": "stage1", "of": 1, "unit": "pass"})   # three epochs, or one cached load
        if cfg["mono"]:
            stages.append("mono")
    if cfg.get("release"):
        stages.append("release")
    else:
        stages.append({"phase": "folds", "of": len(cfg["folds"]), "unit": "folds"})
    orx.plan(stages)
    global RUN
    RUN = orx.progress(phase=stages[0] if isinstance(stages[0], str) else stages[0]["phase"])

    if cfg["preflight"]:  # exercises every code path on a few rows so a bug fails in the first minute
        checked, st = 0, None
        if cfg["pretrain"]:
            m, st = pretrain(cfg, tok, ip, model_path, pretrain_rows(cfg, n=64), max_steps=2)
            checked += 1
            RUN.step(checked)   # the preflight's four shortened passes, as the plan counts them
            if cfg["mono"]:
                st = mono_stage(cfg, tok, ip, m, mono_rows(cfg, n=64), pretrain_rows(cfg, n=16), max_steps=2)
                checked += 1
                RUN.step(checked)
            del m
            free_gpu()
            if os.environ.get("PREFLIGHT_ONLY") == "1":   # functional test of the weight cache round trip
                tmp = Path("work/preflight_stage1.pt")
                torch.save(st, tmp)
                st = torch.load(tmp, map_location="cpu")
                tmp.unlink()
                log(f"PREFLIGHT cache round trip ok; this setup would use {stage1_cache(cfg)}")
        extra = [v for d in train_dirs[1:] for v in sets[d][:8]]
        m, _ = fine_tune(cfg, tok, ip, model_path, main_train[:16] + extra + aux[:8] + aux[-8:], main_train[16:24],
                         "preflight", max_steps=2, init_state=st)
        checked += 1
        RUN.step(checked)
        del st
        h = translate(m, tok, ip_inf, cfg, main_test[24:28])
        b, c = score(h, [v["english"] for v in main_test[24:28]])
        log(f"PREFLIGHT ok ({time.time() - t0:.0f}s) BLEU={b:.2f} chrF++={c:.2f} sample={h[0]!r}")
        checked += 1
        RUN.step(checked, chrf=c, bleu=b)
        del m
        free_gpu()
        gpu_note("preflight")
        if os.environ.get("PREFLIGHT_ONLY") == "1":  # functional test only
            return

    stage_scores = {}

    def score_all(model, label, store, step=0):
        """Translate every test set with one model (used before any fold is trained)."""
        for d in test_dirs:
            out = translate(model, tok, ip_inf, cfg, sets[d])
            store.update({(v["set"], v["id"]): h for v, h in zip(sets[d], out)})
            b, c = score(out, [v["english"] for v in sets[d]])
            log(f"RESULT {label} pooled set={Path(d).name} n={len(sets[d])} BLEU={b:.2f} chrF++={c:.2f}")
            stage_scores.setdefault(label, {})[Path(d).name] = {"n": len(sets[d]), "bleu": b, "chrfpp": c}
            if RUN is not None and label != "zero-shot" and d == test_dirs[0]:
                RUN.step(step, chrf=c, bleu=b)   # the untrained model is a reference, not a stage of its own

    zero = {}
    if cfg["zero_shot"]:
        base = load_model(model_path)
        score_all(base, "zero-shot", zero)
        del base
        free_gpu()
        gpu_note("zero-shot")

    init_state, stage1, mono = None, {}, {}
    if cfg["pretrain"]:
        if RUN is not None:
            RUN.phase("stage1")
        tp = time.time()
        cache = stage1_cache(cfg)
        if cache.exists():
            init_state = torch.load(cache, map_location="cpu")
            m = load_model(model_path, init_state)
            log(f"PRETRAIN loaded stage-1 weights from {cache} settings={json.dumps(cfg['pretrain'], sort_keys=True)}")
        else:
            rows = pretrain_rows(cfg)
            log(f"PRETRAIN rows={len(rows)} settings={json.dumps(cfg['pretrain'], sort_keys=True)}")
            m, init_state = pretrain(cfg, tok, ip, model_path, rows)
            del rows
            if cfg["pretrain"].get("cache", True):   # 4 GB per setup: seed replicates set "cache": false
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(f".{os.getpid()}.tmp")
                torch.save(init_state, tmp)
                os.replace(tmp, cache)
                log(f"PRETRAIN saved stage-1 weights to {cache}")
        score_all(m, "stage1-only", stage1, step=1)   # stage 1 alone: no verse has been seen yet
        log(f"PRETRAIN minutes={(time.time() - tp) / 60:.1f}")
        if cfg["mono"]:   # stage 1b: masked pieces of real Prakrit, starting from the stage-1 weights
            tp, cache = time.time(), mono_cache(cfg)
            if RUN is not None:   # a cached stage skips training, but its scoring pass is still this stage's work
                RUN.phase("mono")
            if cache.exists():
                init_state = torch.load(cache, map_location="cpu")
                m.load_state_dict(init_state)
                log(f"MONO loaded stage-1b weights from {cache}")
            else:
                n_tr = cfg["mono"].get("trans_rows", 20000)
                init_state = mono_stage(cfg, tok, ip, m, mono_rows(cfg), pretrain_rows(cfg, n=n_tr) if n_tr else [],
                                        run=RUN)
                if cfg["mono"].get("cache", True):
                    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
                    torch.save(init_state, tmp)
                    os.replace(tmp, cache)
                    log(f"MONO saved stage-1b weights to {cache}")
            score_all(m, "stage1b-only", mono)   # kept per verse: the hypotheses file gets its own column
            log(f"MONO minutes={(time.time() - tp) / 60:.1f}")
        del m
        free_gpu()
        gpu_note("stage 1")

    if cfg.get("release"):
        return release(cfg, tok, ip, ip_inf, model_path, sets, train_dirs, aux, init_state)

    hyp, fold_scores = {}, {d: [] for d in test_dirs}
    if RUN is not None:
        RUN.phase("folds", total=len(cfg["folds"]), unit="folds")
    for i, k in enumerate(cfg["folds"], 1):
        tf = time.time()
        train, val = [], []
        for d in train_dirs:   # every training set gives a tenth of its other-fold verses to validation
            rest = [v for v in sets[d] if v["fold"] != k]
            idx = list(range(len(rest)))
            random.Random(1000 + k).shuffle(idx)  # the validation slice depends on the fold only, never on the config
            n_val = round(cfg["val_frac"] * len(rest))
            val += [rest[i] for i in idx[:n_val]]
            train += [rest[i] for i in idx[n_val:]]
        n_verses = len(train)
        train += aux
        log(f"FOLD {k} train={len(train)} (verses={n_verses}, aux={len(aux)}) val={len(val)}")
        model, keep = fine_tune(cfg, tok, ip, model_path, train, val, f"fold{k}", init_state=init_state)
        parts = []
        for d in test_dirs:
            test = [v for v in sets[d] if v["fold"] == k]
            hs = translate(model, tok, ip_inf, cfg, test)
            for v, h in zip(test, hs):
                hyp[(v["set"], v["id"])] = h   # two test sets may share ids (raw and rewritten copies)
            b, c = score(hs, [v["english"] for v in test])
            fold_scores[d].append((b, c))
            parts.append(f"set={Path(d).name} n={len(test)} BLEU={b:.2f} chrF++={c:.2f}")
        if RUN is not None:   # the first test set is this run's headline; other sets become rows below
            RUN.step(i, chrf=fold_scores[test_dirs[0]][-1][1], bleu=fold_scores[test_dirs[0]][-1][0])
        try:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
        except RuntimeError:   # see gpu_note
            mem = float("nan")
        gpu_note(f"fold {k}")
        log(f"RESULT fold={k} " + " ".join(parts) + f" best_epoch={keep.epoch:.0f} "
            f"best_val_loss={keep.best:.4f} val_loss_by_epoch={keep.history} minutes={(time.time() - tf) / 60:.1f} "
            f"peak_gpu_gb={mem:.1f}")
        del model
        free_gpu()

    sd = (lambda x: statistics.stdev(x) if len(x) > 1 else 0.0)
    metrics = {"config": cfg, "commit": os.environ.get("ORX_COMMIT"), "run": os.environ.get("ORX_RUN_ID"),
               "stages": stage_scores, "sets": {}}
    done = []
    for d in test_dirs:
        name = Path(d).name
        rows = [v for v in sets[d] if (v["set"], v["id"]) in hyp]
        done += rows
        b, c = score([hyp[(v["set"], v["id"])] for v in rows], [v["english"] for v in rows])
        bs, cs = [x[0] for x in fold_scores[d]], [x[1] for x in fold_scores[d]]
        trained = "trained on" if d in train_dirs else "not trained on"
        log(f"RESULT fine-tuned pooled set={name} ({trained}) n={len(rows)} BLEU={b:.2f} chrF++={c:.2f}")
        log(f"RESULT fine-tuned fold-mean set={name} BLEU={statistics.mean(bs):.2f} sd={sd(bs):.2f} "
            f"chrF++={statistics.mean(cs):.2f} sd={sd(cs):.2f} folds={len(bs)}")
        metrics["sets"][name] = {"n": len(rows), "pooled_bleu": b, "pooled_chrfpp": c, "fold_bleu": bs,
                                 "fold_chrfpp": cs, "trained_on": d in train_dirs}
        if RUN is not None:   # a table's rows are the same numbers for every test set, not just the first
            RUN.row("results", set=name, chrf=round(c, 2), bleu=round(b, 2))
    log(f"TOTAL minutes={(time.time() - t0) / 60:.1f}")

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "hyps.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "set", "fold", "reference", "zero_shot", "stage1_only", "stage1b_only", "hypothesis"])
        for v in done:
            key = (v["set"], v["id"])
            w.writerow([v["id"], v["set"], v["fold"], v["english"], zero.get(key, ""), stage1.get(key, ""),
                        mono.get(key, ""), hyp[key]])
    log(f"OUTPUT {out_dir}")
    log("=== HYPS BEGIN (id<TAB>fold<TAB>hypothesis) ===")
    printed = set()
    for v in done:   # the first test set keeps plain ids; an id repeated in a later set is printed as set:id
        label = v["id"] if v["id"] not in printed else f"{v['set']}:{v['id']}"
        printed.add(v["id"])
        log(f"{label}\t{v['fold']}\t{hyp[(v['set'], v['id'])]}")
    log("=== HYPS END ===")


if __name__ == "__main__":
    main()
