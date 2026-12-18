import json
from pathlib import Path
import torch
from src.model import GPT, GPTConfig
from src.tokenizer import load_tokenizer


def build_token_stream(jsonl_path: Path, tok) -> torch.Tensor:
    texts = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(f"<user>{row['prompt']}<assistant>{row['response']}<eos>")
    full_text = "\n".join(texts)
    ids = tok.encode(full_text).ids
    return torch.tensor(ids, dtype=torch.long)


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str):
    if len(data) <= block_size:
        # Repeat tiny seed dataset so block_size + 1 is always available
        repeats = (block_size * 2) // len(data) + 2
        data = data.repeat(repeats)
    max_start = len(data) - block_size - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def train_base(
    data_path: Path,
    tokenizer_path: Path,
    save_path: Path,
    steps: int = 300,
    batch_size: int = 8,
    block_size: int = 64,
    lr: float = 3e-3,
    device: str = "cuda",
):
    tok = load_tokenizer(tokenizer_path)
    data = build_token_stream(data_path, tok)

    config = GPTConfig(
        vocab_size=tok.get_vocab_size(),
        block_size=block_size,
        n_layer=4,
        n_head=4,
        n_embd=128,
        dropout=0.1,
    )
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    history = []
    model.train()
    for step in range(1, steps + 1):
        x, y = get_batch(data, batch_size, block_size, device)
        _, loss = model(x, targets=y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == steps:
            val = round(loss.item(), 4)
            history.append({"step": step, "loss": val})
            print(f"Step {step:3d}/{steps} | loss: {val:.4f}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": config.__dict__, "history": history}, save_path)
    print("Saved base checkpoint to:", save_path)
    return model, tok, history
