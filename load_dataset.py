import json
import random
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

SEED = 42
random.seed(SEED)

MODEL = "Qwen/Qwen3-32B"
tokenizer = None


def _require_tokenizer():
    if tokenizer is None:
        raise RuntimeError("Tokenizer is not initialized. Call set_tokenizer() first.")


def _split_by_token_budget(samples, train_tokens):
    train, valid, running = [], [], 0
    for ids in samples:
        if running < train_tokens:
            train.append(ids)
        else:
            valid.append(ids)
        running += len(ids)
    return train, valid


def _stream_text_dataset(
    repo_id,
    text_field,
    train_tokens,
    valid_tokens,
    name=None,
    split="train",
    prefer_streaming=True,
):
    _require_tokenizer()
    budget = train_tokens + valid_tokens
    num_tokens = 0
    samples = []

    kwargs = {"split": split}
    if name is not None:
        kwargs["name"] = name

    if prefer_streaming:
        try:
            ds = load_dataset(repo_id, streaming=True, **kwargs)
        except Exception:
            ds = load_dataset(repo_id, streaming=False, **kwargs).shuffle(seed=SEED)
    else:
        ds = load_dataset(repo_id, streaming=False, **kwargs).shuffle(seed=SEED)

    for row in ds:
        ids = tokenizer.encode(row[text_field], add_special_tokens=False)
        samples.append(ids)
        num_tokens += len(ids)
        if num_tokens >= budget:
            break

    return _split_by_token_budget(samples, train_tokens)


def load_fineweb_edu(train_tokens, valid_tokens):
    return _stream_text_dataset(
        repo_id="HuggingFaceFW/fineweb-edu",
        name="CC-MAIN-2025-26",
        text_field="text",
        train_tokens=train_tokens,
        valid_tokens=valid_tokens,
        split="train",
        prefer_streaming=True,
    )


def load_instruction_replay(train_tokens, valid_tokens):
    _require_tokenizer()
    budget = train_tokens + valid_tokens
    num_tokens = 0
    samples = []

    instruct = load_dataset(
        "nvidia/Nemotron-Post-Training-Dataset-v2",
        split="stem",
        streaming=True,
    )

    for row in instruct:
        # Store the messages list as JSON so it can be parsed later for apply_chat_template().
        text = json.dumps(row["messages"])
        ids = tokenizer.encode(text, add_special_tokens=False)

        # Budget on CONTENT only so JSON keys/punctuation do not eat the share.
        content = "\n".join(m["content"] for m in row["messages"])
        n_content = len(tokenizer.encode(content, add_special_tokens=False))

        samples.append(ids)
        num_tokens += n_content
        if num_tokens >= budget:
            break

    return _split_by_token_budget(samples, train_tokens)


def load_chempile(train_tokens, valid_tokens):
    return _stream_text_dataset(
        repo_id="jablonkagroup/chempile-paper",
        name="arxiv-cond-mat.mtrl-sci_processed-default",
        text_field="text",
        train_tokens=train_tokens,
        valid_tokens=valid_tokens,
        split="train",
        prefer_streaming=True,
    )


def load_interleaved_smiles(train_tokens, valid_tokens):
    return _stream_text_dataset(
        repo_id="sauravroy34/smiles-interleaved-Pubmed",
        text_field="text",
        train_tokens=train_tokens,
        valid_tokens=valid_tokens,
        split="train",
        prefer_streaming=True,
    )


def load_unichem(train_tokens, valid_tokens):
    _require_tokenizer()

    def take(split, budget):
        ds = load_dataset(
            "Codemaster67/Unichem_scaffold_split_deepchem",
            split=split,
        ).shuffle(seed=SEED)

        out, num_tokens = [], 0
        for row in ds:
            ids = tokenizer.encode(row["smiles"], add_special_tokens=False)
            out.append(ids)
            num_tokens += len(ids)
            if num_tokens >= budget:
                break
        return out, num_tokens

    train, n_train = take("train", train_tokens)
    valid, n_valid = take("test", valid_tokens)

    print(f"train {n_train:,} tokens / {len(train):,} molecules")
    print(f"valid {n_valid:,} tokens / {len(valid):,} molecules")
    return train, valid


LOADERS = {
    "smiles":      load_unichem,
    "interleaved": load_interleaved_smiles,
    "instruction": load_instruction_replay,
    "fineweb":     load_fineweb_edu,
    "chempile":    load_chempile,
}


def set_tokenizer(name):
    global tokenizer, MODEL
    MODEL = name
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    return tokenizer


def build_mixture(total_tokens, mix, valid_fraction=0.01):
    _require_tokenizer()
    assert abs(sum(mix.values()) - 1.0) < 1e-6, f"mix must sum to 1, got {sum(mix.values())}"
    for name in mix:
        assert name in LOADERS, f"unknown source {name!r}; have {sorted(LOADERS)}"

    train_rows, valid_rows = [], []

    for name, ratio in mix.items():
        n_train = int(total_tokens * ratio)
        n_valid = int(n_train * valid_fraction)
        print(
            f"\n=== {name}: {n_train:,} train + {n_valid:,} valid "
            f"(extra) = {n_train + n_valid:,} ==="
        )

        tr_ids, va_ids = LOADERS[name](n_train, n_valid)

        for ids in tr_ids:
            train_rows.append((tokenizer.decode(ids, skip_special_tokens=False), name))
        for ids in va_ids:
            valid_rows.append((tokenizer.decode(ids, skip_special_tokens=False), name))

    random.shuffle(train_rows)
    random.shuffle(valid_rows)
    return train_rows, valid_rows


def to_dataset(train_rows, valid_rows):
    def make(rows):
        return Dataset.from_dict({
            "text":   [t for t, _ in rows],
            "source": [s for _, s in rows],
        })

    return DatasetDict({"train": make(train_rows), "valid": make(valid_rows)})


def summarise(ds):
    for split in ds:
        print(f"\n{split}: {ds[split].num_rows:,} rows")
        counts = {}
        for s in ds[split]["source"]:
            counts[s] = counts.get(s, 0) + 1
        for s, c in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {s:<14} {c:>10,} rows  ({c/ds[split].num_rows:.1%})")


if __name__ == "__main__":
    TOKENIZER_NAME = "Qwen/Qwen3-32B"
    TOTAL_TOKENS   = 1_000_000
    MIX = {
        "smiles":      0.65,
        "interleaved": 0.15,
        "instruction": 0.10,
        "fineweb":     0.05,
        "chempile":    0.05,
    }
    VALID_FRACTION = 0.01
    PUSH_TO        = None  # e.g. "Codemaster67/chem_mixture"

    set_tokenizer(TOKENIZER_NAME)
    train_rows, valid_rows = build_mixture(TOTAL_TOKENS, MIX, VALID_FRACTION)
    ds = to_dataset(train_rows, valid_rows)
    summarise(ds)

    n_tr = sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in ds["train"]["text"])
    print(f"\ntrain {n_tr:,} tokens (asked {TOTAL_TOKENS:,})")

    if PUSH_TO:
        ds.push_to_hub(PUSH_TO)
        print(f"\npushed to https://huggingface.co/datasets/{PUSH_TO}")
