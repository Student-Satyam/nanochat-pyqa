import ast
import json
import re
from pathlib import Path
import torch
from src.model import GPT, GPTConfig
from src.tokenizer import load_tokenizer


def extract_python_code(text: str) -> str:
    match = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    if "<assistant>" in text:
        tail = text.split("<assistant>", 1)[1]
        return tail.replace("<eos>", "").replace("```", "").strip()
    return text.strip()


def is_valid_python(code: str) -> bool:
    if not code:
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def load_checkpoint_model(ckpt_path: Path, device: str) -> GPT:
    ckpt = torch.load(ckpt_path, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def evaluate_checkpoint(
    ckpt_path: Path,
    tokenizer_path: Path,
    prompts: list[str],
    device: str = "cuda",
    max_new_tokens: int = 60,
) -> dict:
    tok = load_tokenizer(tokenizer_path)
    model = load_checkpoint_model(ckpt_path, device)
    eos_id = tok.token_to_id("<eos>")

    records = []
    syntax_pass = 0
    total_tokens = 0

    for prompt in prompts:
        formatted = f"<user>{prompt}<assistant>"
        prompt_ids = tok.encode(formatted).ids
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            top_k=10,
            eos_id=eos_id,
        )
        decoded = tok.decode(out[0].tolist())
        code = extract_python_code(decoded)
        valid_syntax = is_valid_python(code)
        if valid_syntax:
            syntax_pass += 1
        gen_len = max(len(out[0].tolist()) - len(prompt_ids), 0)
        total_tokens += gen_len
        records.append(
            {
                "prompt": prompt,
                "valid_syntax": valid_syntax,
                "gen_tokens": gen_len,
                "code_preview": code[:160],
            }
        )

    n = max(len(prompts), 1)
    return {
        "checkpoint": str(ckpt_path),
        "num_prompts": len(prompts),
        "syntax_pass_rate": round(syntax_pass / n, 4),
        "avg_gen_tokens": round(total_tokens / n, 2),
        "records": records,
    }


def main():
    tok_path = Path("/content/drive/MyDrive/nanochat-pyqa/tokenizer/tokenizer.json")
    base_ckpt = Path("/content/drive/MyDrive/nanochat-pyqa/checkpoints/base.pt")
    sft_ckpt = Path("/content/drive/MyDrive/nanochat-pyqa/checkpoints/sft.pt")
    out_path = Path("/content/nanochat-pyqa/artifacts/eval_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompts = [
        "How do I reverse a list in Python?",
        "How do I safely read a key from a dictionary?",
        "How do I check if a file exists using pathlib?",
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    report = {
        "base": evaluate_checkpoint(base_ckpt, tok_path, prompts, device=device),
        "sft": evaluate_checkpoint(sft_ckpt, tok_path, prompts, device=device),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
