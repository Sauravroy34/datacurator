from dataset import load_dataset
from transformers import AutoTokenizer
import random

SEED = 42
random.seed(SEED)


MODEL = "Qwen/Qwen3.8-27B"
tokenizer = AutoTokenizer(MODEL,trust_remote_code=True)


def load_fineweb_edu(train_tokens, valid_tokens):
    budget = train_tokens + valid_tokens
    num_tokens = 0
    samples = []

    fineweb = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="CC-MAIN-2025-26",
        split="train",
        streaming=True,
    )  # <- the random part

    for row in fineweb:                              # <- stops at the budget
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        samples.append(ids)
        num_tokens += len(ids)
        if num_tokens >= budget:
            break

    train, valid, running = [], [], 0
    for ids in samples:
        if running < train_tokens:
            train.append(ids)
        else:
            valid.append(ids)
        running += len(ids)

    return train, valid


def load_instruction_replay(train_tokens , valid_tokens):
    budget = train_tokens + valid_tokens
    num_tokens = 0
    samples = []

    num_tokens = 0
    samples = []

    instruct = load_dataset(
        "nvidia/Nemotron-Post-Training-Dataset-v2",
        split = "stem",
        streaming = True
    )

    for row in instruct:                              # <- stops at the budget
        ids = tokenizer.encode(row["messages"], add_special_tokens=False)
        samples.append(ids)
        num_tokens += len(ids)
        if num_tokens >= budget:
            break

    train, valid, running = [], [], 0
    for ids in samples:
        if running < train_tokens:
            train.append(ids)
        else:
            valid.append(ids)
        running += len(ids)

    return train, valid


def load_chempile(train_tokens , valid_tokens):
    budget = train_tokens + valid_tokens
    num_tokens = 0
    samples = []

    chempaper = load_dataset(
        "jablonkagroup/chempile-paper",
        name="arxiv-cond-mat.mtrl-sci_processed-default",
        split="train",
        streaming=True,
    )  

    for row in chempaper:                            
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        samples.append(ids)
        num_tokens += len(ids)
        if num_tokens >= budget:
            break

    train, valid, running = [], [], 0
    for ids in samples:
        if running < train_tokens:
            train.append(ids)
        else:
            valid.append(ids)
        running += len(ids)

    return train, valid



def load_unichem(train_tokens, valid_tokens):

    def take(split, budget):
        """Fill `budget` tokens from one split only."""
        ds = load_dataset(
            "Codemaster67/Unichem_scaffold_split_deepchem",
            split=split,
        ).shuffle()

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
    """Run each loader with its share of the budget.

    total_tokens   : tokens across the whole mixture
    mix            : {"smiles": 0.8, "instruction": 0.1, ...}, must sum to 1
    valid_fraction : share of each source's budget held out for valid

    Returns (train_rows, valid_rows); each row is (text, source).
    """
    assert abs(sum(mix.values()) - 1.0) < 1e-6, f"mix must sum to 1, got {sum(mix.values())}"
    for name in mix:
        assert name in LOADERS, f"unknown source {name!r}; have {sorted(LOADERS)}"

    train_rows, valid_rows = [], []

    for name, ratio in mix.items():
        budget = int(total_tokens * ratio)
        n_valid = int(budget * valid_fraction)
        n_train = budget - n_valid
        print(f"\n=== {name}: {budget:,} tokens "
              f"({n_train:,} train / {n_valid:,} valid) ===")

        tr_ids, va_ids = LOADERS[name](n_train, n_valid)

        # loaders hand back token ids; the dataset wants text
        for ids in tr_ids:
            train_rows.append((tokenizer.decode(ids), name))
        for ids in va_ids:
            valid_rows.append((tokenizer.decode(ids), name))

    random.shuffle(train_rows)
    random.shuffle(valid_rows)
    return train_rows, valid_rows


def to_dataset(train_rows, valid_rows):
    """Build a DatasetDict with `text` and `source` columns."""
    from datasets import Dataset, DatasetDict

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
    # ---- the three knobs ----
    TOKENIZER_NAME = "Qwen/Qwen3-32B"
    TOTAL_TOKENS   = 1_000_000
    MIX            = {"smiles": 0.8, "instruction": 0.1, "fineweb": 0.05, "chempile": 0.05}
    VALID_FRACTION = 0.01
    PUSH_TO        = None          # e.g. "Codemaster67/chem_mixture"

    set_tokenizer(TOKENIZER_NAME)
    train_rows, valid_rows = build_mixture(TOTAL_TOKENS, MIX, VALID_FRACTION)
    ds = to_dataset(train_rows, valid_rows)
    summarise(ds)

    if PUSH_TO:
        ds.push_to_hub(PUSH_TO)
        print(f"\npushed to https://huggingface.co/datasets/{PUSH_TO}")