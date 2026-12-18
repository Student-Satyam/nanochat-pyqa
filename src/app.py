from pathlib import Path
import json, os
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.getenv("NANOCHAT_ARTIFACTS", str(REPO_ROOT / "artifacts")))
EVAL_PATH = REPO_ROOT / "artifacts" / "eval_val_report.json"

st.set_page_config(page_title="nanochat-pyqa", layout="wide")
st.title("nanochat-pyqa")
st.caption("0.85M-parameter Python Q&A mini-GPT demo")

tok_path = ARTIFACTS_DIR / "tokenizer" / "tokenizer.json"
sft_ckpt = ARTIFACTS_DIR / "checkpoints" / "sft.pt"
if not (tok_path.exists() and sft_ckpt.exists()):
st.info("Place tokenizer.json and checkpoints/sft.pt under artifacts/ for live generation.")

if EVAL_PATH.exists():
st.subheader("Validation Eval Report")
st.json(json.loads(EVAL_PATH.read_text(encoding="utf-8")))
