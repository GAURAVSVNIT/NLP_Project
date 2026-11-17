# Live demo

A Gradio page with two tabs: **Translate Prakrit** (verse → English with the demo model) and
**Sanskrit → Prakrit sound laws** (the dictionary-learned converter; needs no model or GPU).

## 1. Environment (once)

On Windows keep the environment at a short path: transformers has files whose full path passes
the 260-character limit inside a deep project folder.

```sh
uv venv C:/Users/<you>/.prakrit_demo --python 3.12
uv pip install --python C:/Users/<you>/.prakrit_demo/Scripts/python.exe -r demo/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
```

## 2. Model (once)

The "Demo model" experiment saves it on the cluster at `~/prakrit_pp/models/release/demo_release`
(about 2 GB, bf16). Copy that folder to `demo/model/`:

```sh
scp -r <user>@<cluster>:prakrit_pp/models/release/demo_release demo/model
```

## 3. Run

```sh
C:/Users/<you>/.prakrit_demo/Scripts/python.exe demo/app.py --model demo/model           # http://127.0.0.1:7860
C:/Users/<you>/.prakrit_demo/Scripts/python.exe demo/app.py --model demo/model --share   # adds a public gradio.live link (72 h)
```

The six translation examples come from the 10% of verses the demo model did not train on
(`demo/make_examples.py`). The demo model is trained on all other verses, so its outputs are not
the cross-validation results reported in the paper.
