import inspect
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

st.set_page_config(
    page_title="nanochat-pyqa",
    page_icon="🐍",
    layout="wide",
)
st.title("nanochat-pyqa — Mini GPT Python Q&A")
st.caption("From-scratch BPE tokenizer + base pretraining + masked SFT + AST syntax evals")

DEFAULT_ARTIFACTS = REPO_ROOT / "artifacts"
default_root = os.getenv("NANOCHAT_ARTIFACTS", str(DEFAULT_ARTIFACTS))
root_input = st.sidebar.text_input("Artifacts directory", value=default_root).strip()
root_dir = Path(root_input) if root_input else DEFAULT_ARTIFACTS

if not root_dir.is_absolute():
    root_dir = (REPO_ROOT / root_dir).resolve()

tok_path = root_dir / "tokenizer" / "tokenizer.json"
base_ckpt = root_dir / "checkpoints" / "base.pt"
sft_ckpt = root_dir / "checkpoints" / "sft.pt"

ckpt_choice = st.sidebar.selectbox("Checkpoint", ["sft.pt", "base.pt"])
temperature = st.sidebar.slider("Temperature", 0.05, 1.5, 0.3, 0.05)
top_k = st.sidebar.slider("Top-K", 1, 50, 10, 1)
max_new_tokens = st.sidebar.slider("Max new tokens", 16, 160, 64, 8)
strip_prompt = st.sidebar.checkbox("Show only assistant completion", value=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt_path = sft_ckpt if ckpt_choice == "sft.pt" else base_ckpt


def _call_load_checkpoint(ckpt_file: Path, dev: str):
    sig = inspect.signature(load_checkpoint_model)
    params = list(sig.parameters.values())
    if len(params) >= 2:
        try:
            return load_checkpoint_model(ckpt_file, dev)
        except TypeError:
            return load_checkpoint_model(str(ckpt_file), map_location=dev)
    return load_checkpoint_model(ckpt_file)


@st.cache_resource(show_spinner="Loading tokenizer and checkpoint...")
def load_bundle(tok_file: str, ckpt_file: str, dev: str):
    tok = load_tokenizer(Path(tok_file))
    model = _call_load_checkpoint(Path(ckpt_file), dev)
    if hasattr(model, "to"):
        model = model.to(dev)
    if hasattr(model, "eval"):
        model.eval()
    return tok, model


def _encode_prompt(tok, text: str) -> list[int]:
    if hasattr(tok, "encode"):
        enc = tok.encode(text)
        if hasattr(enc, "ids"):
            return list(enc.ids)
        if isinstance(enc, list):
            return enc
    raise RuntimeError("Tokenizer does not expose a supported encode() interface.")


def _decode_ids(tok, token_ids: list[int]) -> str:
    try:
        return tok.decode(token_ids, skip_special_tokens=False)
    except TypeError:
        return tok.decode(token_ids)


if tok_path.exists() and ckpt_path.exists():
    try:
        tok, model = load_bundle(str(tok_path), str(ckpt_path), device)
    except Exception as exc:
        st.error(f"Failed to load model bundle from {root_dir}: {exc}")
        st.stop()

    prompt = st.text_area(
        "Ask a Python question",
        value="How do I reverse a list in Python?",
        height=90,
    )

    if st.button("Generate", type="primary"):
        clean_prompt = prompt.strip()
        if not clean_prompt:
            st.warning("Enter a Python question first.")
        else:
            formatted = f"<user>{clean_prompt}<assistant>"
            prompt_ids = _encode_prompt(tok, formatted)
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            eos_id = tok.token_to_id("<eos>") if hasattr(tok, "token_to_id") else None
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_k": top_k,
            }
            gen_sig = inspect.signature(model.generate)
            if "eos_id" in gen_sig.parameters and eos_id is not None:
                gen_kwargs["eos_id"] = eos_id

            with torch.inference_mode():
                out = model.generate(idx, **gen_kwargs)

            out_ids = out[0].tolist() if hasattr(out, "tolist") else list(out)
            if strip_prompt and len(out_ids) >= len(prompt_ids) and out_ids[: len(prompt_ids)] == prompt_ids:
                display_ids = out_ids[len(prompt_ids) :]
            else:
                display_ids = out_ids

            st.markdown("### Output")
            st.code(_decode_ids(tok, display_ids), language="python")
else:
    missing = [str(p) for p in (tok_path, ckpt_path) if not p.exists()]
    st.warning("Missing required artifacts:\n- " + "\n- ".join(missing))

eval_candidates = [
    root_dir / "eval_val_v2.json",
    root_dir / "eval_val_report.json",
    root_dir / "eval_report.json",
    REPO_ROOT / "artifacts" / "eval_val_v2.json",
    REPO_ROOT / "artifacts" / "eval_val_report.json",
    REPO_ROOT / "artifacts" / "eval_report.json",
]
eval_path = next((p for p in eval_candidates if p.exists()), None)

if eval_path is not None:
    st.markdown(f"### Saved Eval Report (`{eval_path.name}`)")
    try:
        st.json(json.loads(eval_path.read_text(encoding="utf-8")))
    except Exception as exc:
        st.info(f"Could not parse {eval_path.name}: {exc}")
