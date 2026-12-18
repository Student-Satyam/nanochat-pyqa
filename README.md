# nanochat-pyqa

[![Streamlit App](https://img.shields.io/badge/Demo-Streamlit%20Community%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://share.streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)

A from-scratch **0.85M-parameter decoder-only Transformer** for Python Q&A inspired by Andrej Karpathy's `nanoGPT` / `nanochat` workflow—built end-to-end with a custom BPE tokenizer, base pretraining, prompt-masked SFT, AST/eval diagnostics, `pytest` unit tests, and an interactive Streamlit UI.

> **Honest scope note:** This is a compact educational & systems-engineering reproduction trained on a small curated Python Q&A split (`56` train / `14` val), not a competitor to `karpathy/nanochat` or general-purpose coding LLMs. Its primary value is demonstrating training mechanics, regression detection, and clean serving.

---

## Why This Project Exists

Most student LLM repos stop at calling an external API or plotting a single loss curve. `nanochat-pyqa` focuses on the parts interviewers actually probe:

- **End-to-end ownership:** Custom BPE tokenizer (`vocab_size=512`, special tokens `<user>`, `<assistant>`, `<eos>`), PyTorch decoder block (`src/model.py`), base pretraining (`src/train_base.py`), and `-100`-masked SFT (`src/train_sft.py`).
- **Evaluation skepticism:** Catching metric blind spots where syntactic validity (`ast.parse`) does not guarantee semantic correctness.
- **Deployable UX:** Repo-relative artifact resolution in `src/app.py` so the frontend runs locally and on Streamlit Community Cloud without hardcoded Colab paths.

---

## Architecture & Pipeline

```text
pyqa_train.jsonl / pyqa_val.jsonl
        │
        ├──► BPE Tokenizer (vocab=512, <user>, <assistant>, <eos>)
        │
        ├──► Base Pretraining (src/train_base.py) ──► checkpoints/base.pt
        │
        ├──► Prompt-Masked SFT (src/train_sft.py) ──► checkpoints/sft.pt
        │
        ├──► Evaluation & Error Analysis (src/eval_pyqa.py) ──► artifacts/eval_val_report.json
        │
        └──► Streamlit UI (src/app.py) + Unit Tests (tests/)
