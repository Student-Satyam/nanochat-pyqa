# nanochat-pyqa

From-scratch 0.85M-parameter decoder-only Transformer for Python Q&A with a custom BPE tokenizer, base pretraining, prompt-masked SFT, pytest coverage, and a Streamlit UI.

## Validation Summary (pyqa_val.jsonl, n=14)
- Base ast.parse pass rate: 0.9286 (13/14)
- SFT ast.parse pass rate: 0.7143 (10/14)
- Key finding: Syntax validity alone can be fooled by unrelated valid snippets (e.g., zeros = [0]), and small-dataset SFT (56 train rows) showed overfitting/template blending.

## Run Locally
streamlit run src/app.py
