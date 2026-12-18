import json
from pathlib import Path
import torch
from src.model import GPT, GPTConfig
from src.tokenizer import load_tokenizer


def build_sft_examples(jsonl_path: Path, tok, block_size: int):
    pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0
    eos_id = tok.token_to_id("<eos>")

    examples = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt_ids = tok.encode(f"<user>{row['prompt']}<assistant>").ids
            resp_ids = tok.encode(row["response"]).ids
            if eos_id is not None:
                resp_ids = resp_ids + [eos_id]

            full_ids = (prompt_ids + resp_ids)[:block_size]
            if len(full_ids) < 2:
                continue

            # Shift for next-token prediction; mask prompt tokens with -100
            prompt_len = min(len(prompt_ids), len(full_ids))
            x = full_ids[:-1]
            y = full_ids[1:]
            masked_y = [
                -100 if i < max(prompt_len - 1, 0) else tok_id
                for i, tok_id in enumerate(y)
            ]

            # Pad to block_size - 1 so batches stack cleanly
            target_len = block_size - 1
            if len(x) < target_len:
                pad_len = target_len - len(x)
                x = x + [pad_id] * pad_len
                masked_y = masked_y + [-100] * pad_len

            examples.append((torch.tensor(x, dtype=torch.long), torch.tensor(masked_y, dtype=torch.long)))
    return examples


def train_sft(
    data_path: Path,
    tokenizer_path: Path,
    base_ckpt_path: Path,
    save_path: Path,
    epochs: int = 25,
    batch_size: int = 4,
    lr: float = 1e-3,
    device: str = "cuda",
):
    tok = load_tokenizer(tokenizer_path)
    ckpt = torch.load(base_ckpt_path, map_location=device)
    cfg_dict = ckpt["config"]
    config = GPTConfig(**cfg_dict)

    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state"])

    examples = build_sft_examples(data_path, tok, config.block_size)
    assert len(examples) > 0, "No SFT examples found."

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = []

    model.train()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(examples))
        epoch_losses = []
        for start in range(0, len(examples), batch_size):
            batch_idx = perm[start : start + batch_size]
            x = torch.stack([examples[i][0] for i in batch_idx]).to(device)
            y = torch.stack([examples[i][1] for i in batch_idx]).to(device)

            _, loss = model(x, targets=y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            history.append({"epoch": epoch, "loss": round(avg_loss, 4)})
            print(f"Epoch {epoch:2d}/{epochs} | SFT loss: {avg_loss:.4f}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": cfg_dict, "history": history}, save_path)
    print("Saved SFT checkpoint to:", save_path)
    return model, tok, history
