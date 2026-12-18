import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st
import torch

from src.eval_pyqa import load_checkpoint_model
from src.tokenizer import load_tokenizer

st.set_page_config(page_title="nanochat-pyqa", page_icon="🐍", layout="wide")
st.title("nanochat-pyqa — Mini GPT Python Q&A")
st.caption("From-scratch BPE tokenizer + base pretraining + masked SFT + AST syntax evals")

default_root = os.getenv("NANOCHAT_ARTIFACTS", str(REPO_ROOT / "artifacts"))
root_dir = Path(st.sidebar.text_input("Artifacts directory", value=default_root))
tok_path = root_dir / "tokenizer" / "tokenizer.json"
base_ckpt = root_dir / "checkpoints" / "base.pt"
sft_ckpt = root_dir / "checkpoints" / "sft.pt"

eval_candidates = [
    root_dir / "eval_val_report.json",
    root_dir / "eval_report.json",
    REPO_ROOT / "artifacts" / "eval_val_report.json",
    REPO_ROOT / "artifacts" / "eval_report.json",
]
eval_path = next((p for p in eval_candidates if p.exists()), eval_candidates[0])

ckpt_choice = st.sidebar.selectbox("Checkpoint", ["sft.pt", "base.pt"])
temperature = st.sidebar.slider("Temperature", 0.05, 1.5, 0.3, 0.05)
top_k = st.sidebar.slider("Top-K", 1, 50, 10, 1)
max_new_tokens = st.sidebar.slider("Max new tokens", 16, 160, 64, 8)

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt_path = sft_ckpt if ckpt_choice == "sft.pt" else base_ckpt


@st.cache_resource
def load_bundle(tok_file: str, ckpt_file: str, dev: str):
    tok = load_tokenizer(Path(tok_file))
    model = load_checkpoint_model(Path(ckpt_file), dev)
    return tok, model


if tok_path.exists() and ckpt_path.exists():
    tok, model = load_bundle(str(tok_path), str(ckpt_path), device)
    prompt = st.text_area(
        "Ask a Python question",
        value="How do I reverse a list in Python?",
        height=90,
    )
    if st.button("Generate"):
        formatted = f"<user>{prompt.strip()}<assistant>"
        idx = torch.tensor([tok.encode(formatted).ids], dtype=torch.long, device=device)
        eos_id = tok.token_to_id("<eos>")
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_id=eos_id,
        )
        st.markdown("### Output")
        st.code(tok.decode(out[0].tolist()), language="python")
else:
    st.warning(f"Missing tokenizer or checkpoint under {root_dir}.")

if eval_path.exists():
    st.markdown(f"### Saved Eval Report (`{eval_path.name}`)")
    st.json(json.loads(eval_path.read_text(encoding="utf-8")))

if eval_path.exists():
    st.markdown("### Saved Eval Report (base vs. sft)")
    st.json(json.loads(eval_path.read_text(encoding="utf-8")))

