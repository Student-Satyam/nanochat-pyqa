from pathlib import Path
import json
from tokenizers import Tokenizer

SPECIAL_TOKENS = ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>"]

try:
    from tokenizers import decoders, pre_tokenizers, trainers
    from tokenizers.models import BPE
except ImportError:
    decoders = None
    pre_tokenizers = None
    trainers = None
    BPE = None


def load_jsonl_texts(jsonl_path: Path) -> list[str]:
    texts: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(f"<user>{row['prompt']}<assistant>{row['response']}<eos>")
    return texts


def train_bpe_tokenizer(
    corpus_texts: list[str],
    vocab_size: int = 300,
    save_dir: Path = Path("artifacts/tokenizer"),
) -> Tokenizer:
    if decoders is None or pre_tokenizers is None or trainers is None or BPE is None:
        raise ImportError(
            "Tokenizer training requires tokenizers with decoders, pre_tokenizers, trainers, and BPE."
        )
    save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=1,
    )
    tokenizer.train_from_iterator(corpus_texts, trainer=trainer)
    tokenizer.save(str(save_dir / "tokenizer.json"))
    return tokenizer


def load_tokenizer(tokenizer_path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(tokenizer_path))


def format_chat_prompt(prompt: str, response: str | None = None) -> str:
    if response is None:
        return f"<user>{prompt}<assistant>"
    return f"<user>{prompt}<assistant>{response}<eos>"
