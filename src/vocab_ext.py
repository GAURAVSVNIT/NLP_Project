"""
Source-vocabulary extension for IndicTrans2 (built by experiments/028_vocab_ext/build_vocab.py).

A config sets {"vocab_ext": {"dir": "data/vocab_ext/k8000", "init": "sanskrit"}}. The tokenizer
then uses the extended model.SRC / dict.SRC.json, and the encoder's embedding table gets one new
row per new piece, initialised by one of:

  random      per-dimension mean + std of the old rows times Gaussian noise
  old_pieces  mean of the old rows of the pieces the old tokenizer cut the new piece into
  sanskrit    mean of the old rows of the Sanskrit substrings the piece was produced from
              (located through the sound-change alignment), weighted by corpus frequency;
              pieces without a Sanskrit source fall back to old_pieces

pieces.tsv already holds the old-vocabulary ids of both, so nothing here needs the old tokenizer.
"""
import csv
import json
import shutil
from pathlib import Path

import torch

INITS = ("random", "old_pieces", "sanskrit")


def tokenizer_dir(model_path, ext_dir, work="work"):
    """A folder with the base model's tokenizer files and the extended source files."""
    out = Path(work) / f"tok_{Path(ext_dir).name}"
    out.mkdir(parents=True, exist_ok=True)
    for f in Path(model_path).iterdir():
        if f.is_file() and not f.name.endswith((".bin", ".safetensors", ".pt")) and ".index." not in f.name:
            shutil.copy2(f, out / f.name)
    for name in ("model.SRC", "dict.SRC.json"):
        shutil.copy2(Path(ext_dir) / name, out / name)
    return str(out)


def read_pieces(ext_dir):
    with open(Path(ext_dir) / "pieces.tsv", encoding="utf-8", newline="") as f:
        return [{"id": int(r["id"]), "piece": r["piece"], "old_ids": json.loads(r["old_ids"]),
                 "sanskrit": json.loads(r["sanskrit_sources"])} for r in csv.DictReader(f, delimiter="\t")]


def new_rows(old_emb, ext_dir, init, seed=42, rescale=False):
    """Embedding rows for the new pieces, in id order. old_emb: (V_old, d) tensor.
    rescale: give every new row the mean length of the old rows (averages come out shorter)."""
    rows = _rows(old_emb, ext_dir, init, seed)
    if rescale:
        fallback = rows.fallback
        rows = rows / rows.norm(dim=1, keepdim=True) * old_emb.float().norm(dim=1).mean()
        rows.fallback = fallback
    return rows


def _rows(old_emb, ext_dir, init, seed):
    assert init in INITS, init
    pieces = read_pieces(ext_dir)
    E = old_emb.float()
    assert pieces[0]["id"] == E.shape[0], (pieces[0]["id"], E.shape)
    if init == "random":
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(len(pieces), E.shape[1], generator=g)
        rows = E.mean(0) + noise * E.std(0)
        rows.fallback = 0
        return rows
    rows, fallback = [], 0
    for p in pieces:
        v = None
        if init == "sanskrit":
            acc, tot = torch.zeros(E.shape[1]), 0.0
            for _text, _start, w, ids in p["sanskrit"]:
                if ids:
                    acc += w * E[ids].mean(0)
                    tot += w
            if tot:
                v = acc / tot
            else:
                fallback += 1
        if v is None:
            v = E[p["old_ids"]].mean(0) if p["old_ids"] else E.mean(0)
        rows.append(v)
    rows = torch.stack(rows)
    rows.fallback = fallback
    return rows


def extend(model, rows):
    """Append rows to the encoder's embedding table (in place) and record the new size in the config."""
    emb = model.model.encoder.embed_tokens
    old_n, d = emb.weight.shape
    new = torch.nn.Embedding(old_n + rows.shape[0], d, padding_idx=emb.padding_idx, dtype=emb.weight.dtype)
    with torch.no_grad():
        new.weight[:old_n] = emb.weight
        new.weight[old_n:] = rows.to(emb.weight.dtype)
    model.model.encoder.embed_tokens = new.to(emb.weight.device)
    model.config.encoder_vocab_size = old_n + rows.shape[0]
    return model
