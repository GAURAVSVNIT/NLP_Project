"""
English -> Prakrit on a fixed split, for a direct comparison with Choksi et al. (2026).

Data (<data_dir>): train.tsv, val.tsv, test.tsv with columns english, prakrit.
The rows are passed to the shared harness with the source text in the "prakrit" field and the
target text in the "english" field, because the harness always translates "prakrit" -> "english";
the language tags in the config (src_tag eng_Latn, tgt_tag hin_Deva or san_Deva) set the direction.

Config keys used here, besides the shared ones:
  task     "en2pra"
  train    false: score the model as it is (e.g. the paper's released model); true: fine-tune
  select   "last" keeps the final epoch, as the paper's script does; "best" keeps the best validation epoch
"""
import csv
import json
import os
import time
from pathlib import Path

import torch
from IndicTransToolkit.processor import IndicProcessor
from transformers import AutoTokenizer

import train_eval_cv as h


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [{"prakrit": r["english"], "english": r["prakrit"], "subset": "en2pra"}
                for r in csv.DictReader(f, delimiter="\t")]


def run(cfg):
    model_path = str(Path(os.environ.get("PRAKRIT_MODELS", "models")) / cfg["model"])
    data = Path(cfg["data_dir"])
    test = rows(data / "test.tsv")
    train = rows(data / "train.tsv") if cfg.get("train") else []
    val = rows(data / "val.tsv") if cfg.get("train") else []
    h.log(f"DATA en2pra train={len(train)} val={len(val)} test={len(test)} model={cfg['model']}")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    ip, ip_inf = IndicProcessor(inference=False), IndicProcessor(inference=True)
    out_dir = Path(os.environ.get("PRAKRIT_OUT", "outputs")) / cfg["name"] / os.environ.get(
        "ORX_RUN_ID", time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = [r["english"] for r in test]
    t0 = time.time()

    if cfg["preflight"] and train:   # every training code path on a few rows, so a bug fails early
        st = None
        if cfg["pretrain"]:
            m, st = h.pretrain(cfg, tok, ip, model_path, swap(h.pretrain_rows(cfg, n=64)), max_steps=2)
            del m
            h.free_gpu()
        m, _ = h.fine_tune(cfg, tok, ip, model_path, train[:16], val[:8], "preflight", max_steps=2, init_state=st)
        del st
        hyp = h.translate(m, tok, ip_inf, cfg, test[:2])
        h.log(f"PREFLIGHT ok ({time.time() - t0:.0f}s) sample={hyp[0]!r}")
        del m
        h.free_gpu()
        if os.environ.get("PREFLIGHT_ONLY") == "1":
            return

    outputs = {}
    base = h.load_model(model_path)
    hyp = h.translate(base, tok, ip_inf, cfg, test)
    outputs["as_loaded"] = hyp
    b, c = h.score(hyp, refs)
    h.log(f"RESULT {'zero-shot' if train else 'model as loaded'} n={len(test)} BLEU={b:.2f} chrF++={c:.2f}")
    del base
    h.free_gpu()
    h.gpu_note("as loaded")

    if train:
        init_state = None
        if cfg["pretrain"]:
            cache = h.stage1_cache(cfg)
            if cache.exists():
                init_state = torch.load(cache, map_location="cpu")
                h.log(f"PRETRAIN loaded stage-1 weights from {cache}")
            else:
                prow = swap(h.pretrain_rows(cfg))
                h.log(f"PRETRAIN rows={len(prow)} settings={json.dumps(cfg['pretrain'], sort_keys=True)}")
                m, init_state = h.pretrain(cfg, tok, ip, model_path, prow)
                del m, prow
                h.free_gpu()
                if cfg["pretrain"].get("cache", True):
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
                    torch.save(init_state, tmp)
                    os.replace(tmp, cache)
                    h.log(f"PRETRAIN saved stage-1 weights to {cache}")
            m = h.load_model(model_path, init_state)
            hyp = h.translate(m, tok, ip_inf, cfg, test)
            outputs["stage1_only"] = hyp
            b, c = h.score(hyp, refs)
            h.log(f"RESULT stage1-only n={len(test)} BLEU={b:.2f} chrF++={c:.2f}")
            del m
            h.free_gpu()
            h.gpu_note("stage 1")
        model, keep = h.fine_tune(cfg, tok, ip, model_path, train, val, "en2pra", init_state=init_state)
        hyp = h.translate(model, tok, ip_inf, cfg, test)
        outputs["fine_tuned"] = hyp
        b, c = h.score(hyp, refs)
        h.log(f"RESULT fine-tuned n={len(test)} BLEU={b:.2f} chrF++={c:.2f} select={cfg.get('select', 'best')} "
              f"best_epoch={keep.epoch} val_loss_by_epoch={keep.history}")
        del model
        h.free_gpu()
        h.gpu_note("fine-tune")

    h.log(f"TOTAL minutes={(time.time() - t0) / 60:.1f}")
    with open(out_dir / "hyps.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["i", "english", "reference"] + list(outputs))
        for i, r in enumerate(test):
            w.writerow([i, r["prakrit"], r["english"]] + [outputs[k][i] for k in outputs])
    h.log("=== HYPS BEGIN (i<TAB>system<TAB>hypothesis) ===")
    for k, hs in outputs.items():
        for i, x in enumerate(hs):
            h.log(f"{i}\t{k}\t{x}")
    h.log("=== HYPS END ===")


def swap(prows):
    """Stage-1 pairs come as Sanskrit -> English; this direction needs English -> Sanskrit."""
    return [{"prakrit": r["english"], "english": r["prakrit"], "subset": "pretrain"} for r in prows]
