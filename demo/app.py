"""Live demo: Prakrit verse -> English, plus the Sanskrit -> Prakrit sound-change converter.

    python demo/app.py --model <folder saved by the demo-model run>   [--share] [--port 7860]

The model folder is models/release/demo_release on the HPC (copy it to this machine first).
Without --model only the sound-change tab works, which needs no GPU and no download.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402

from soundchange import Converter  # noqa: E402

EXAMPLES = json.loads((Path(__file__).with_name("examples.json")).read_text(encoding="utf-8"))
CONVERTER = Converter.load(str(ROOT / "data" / "lexicon" / "sa2pra_rules.json"))


class Translator:
    def __init__(self, model_dir):
        import torch
        from IndicTransToolkit.processor import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        meta = json.loads((Path(model_dir) / "prakrit_release.json").read_text(encoding="utf-8"))
        self.src, self.tgt = meta["src_tag"], meta["tgt_tag"]
        self.decode, self.max_len = meta["decode"], meta["max_len"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=dtype).to(self.device).eval()
        self.ip = IndicProcessor(inference=True)
        print(f"model loaded from {model_dir} on {self.device}", flush=True)

    def __call__(self, text):
        # The training verses keep both half-lines on one line, separated by a comma.
        lines = [l.strip(" ,।॥") for l in text.replace("।", "\n").replace("॥", "\n").splitlines()]
        verse = ", ".join(l for l in lines if l)
        if not verse:
            return ""
        pre = self.ip.preprocess_batch([verse], src_lang=self.src, tgt_lang=self.tgt)
        enc = self.tok(pre, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_len).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, num_beams=self.decode["num_beams"], max_length=self.max_len,
                                      repetition_penalty=self.decode["repetition_penalty"],
                                      no_repeat_ngram_size=self.decode["no_repeat_ngram_size"])
        raw = self.tok.batch_decode(out, skip_special_tokens=True)
        return self.ip.postprocess_batch(raw, lang=self.tgt)[0]


def build(translator):
    with gr.Blocks(title="Prakrit to English") as app:
        gr.Markdown("# Prakrit → English machine translation\n"
                    "IndicTrans2 1B, pretrained on 75,161 Sanskrit verses rewritten into Prakrit spelling by "
                    "dictionary-learned sound laws, then fine-tuned on Sattasai (Maharashtri) and "
                    "Uttarajjhaya (Ardhamagadhi) verses.")
        with gr.Tab("Translate Prakrit"):
            if translator is None:
                gr.Markdown("**No model loaded.** Start the app with `--model <folder>` to translate.")
            src = gr.Textbox(label="Prakrit verse (Devanagari)", lines=3)
            out = gr.Textbox(label="English translation", lines=3)
            ref = gr.Textbox(label="Published translation (for the examples)", lines=3)
            btn = gr.Button("Translate", variant="primary", interactive=translator is not None)
            if translator is not None:
                btn.click(translator, inputs=src, outputs=out)
            gr.Examples([[e["prakrit"], e["english"]] for e in EXAMPLES["translate"]], inputs=[src, ref],
                        label="Verses held out from the demo model's training")
        with gr.Tab("Sanskrit → Prakrit sound laws"):
            gr.Markdown("The rules were learned from 9,247 Sanskrit–Prakrit word pairs in the Pāia-sadda-mahaṇṇavo "
                        "dictionary. This is how the 75,161 pretraining verses were rewritten.")
            sa = gr.Textbox(label="Sanskrit (Devanagari)", lines=2)
            pra = gr.Textbox(label="Predicted Prakrit form", lines=2)
            gr.Button("Apply sound laws", variant="primary").click(CONVERTER.convert_text, inputs=sa, outputs=pra)
            gr.Examples([[s] for s in EXAMPLES["sanskrit"]], inputs=[sa])
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="folder saved by the demo-model run")
    ap.add_argument("--share", action="store_true", help="also open a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build(Translator(a.model) if a.model else None).launch(server_port=a.port, share=a.share)
