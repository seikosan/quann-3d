"""SST-2 data pipeline for the v2 prototype.

* Loads SST-2 (HuggingFace ``nyu-mll/glue``, config ``sst2``; 67349/872/1821).
* Splits ALL examples 80/10/10 with ``random.seed(42)`` (repo rule AGENTS.md §4.1).
* Subsamples 20K train / 5K val / 2K test (task constraint; Config).
* Word-level tokenizer (no BPE): lowercase ``[a-z']+`` tokens; vocab from the
  train split (top ``vocab_size`` words + ``<pad>``=0, ``<unk>``=1).
* OOD corruptions (task §3.2): token shuffle + random token replacement.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .config import Config

PAD, UNK = 0, 1
PAD_WORD, UNK_WORD = "<pad>", "<unk>"
_TOKEN_RE = re.compile(r"[a-z']+")


def load_sst2() -> list[tuple[str, int]]:
    """SST-2 examples with valid labels as (sentence, label) pairs.

    Uses only the ``train`` and ``validation`` splits. The HF ``test`` split
    is excluded because its labels are all -1 (held out for the GLUE
    leaderboard), which would corrupt the 80/10/10 split and crash
    cross-entropy.
    """
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", "sst2")
    pairs: list[tuple[str, int]] = []
    for split in ("train", "validation"):
        for ex in ds[split]:
            pairs.append((ex["sentence"], int(ex["label"])))
    return pairs


def split_80_10_10(
    pairs: list[tuple[str, int]], seed: int = 42
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:
    """AGENTS.md §4.1: shuffle with ``random.seed(seed)``, cut 80/10/10."""
    random.seed(seed)
    shuffled = list(pairs)
    random.shuffle(shuffled)
    n = len(shuffled)
    tr, va = int(n * 0.8), int(n * 0.1)
    return shuffled[:tr], shuffled[tr : tr + va], shuffled[tr + va :]


def build_vocab(texts: list[str], max_size: int) -> dict[str, int]:
    """Word vocab: ``<pad>``=0, ``<unk>``=1, then the ``max_size`` most frequent words.

    Deterministic: ties broken alphabetically.
    """
    freq: dict[str, int] = {}
    for t in texts:
        for w in _TOKEN_RE.findall(t.lower()):
            freq[w] = freq.get(w, 0) + 1
    words = sorted(freq, key=lambda w: (-freq[w], w))[:max_size]
    vocab = {PAD_WORD: PAD, UNK_WORD: UNK}
    for i, w in enumerate(words):
        vocab[w] = i + 2
    return vocab


def tokenize(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    """Tokenize to indices, truncated to ``max_len``.

    Edge case: a sentence with no alphabetic tokens yields a single ``<unk>``
    (an all-padding sequence would break the transformer's masked attention).
    """
    ids = [vocab.get(w, UNK) for w in _TOKEN_RE.findall(text.lower())]
    if not ids:
        ids = [UNK]
    return ids[:max_len]


@dataclass
class SST2Dataset(Dataset):
    """Tokenized SST-2 subset; sequences right-padded to ``max_len``."""

    pairs: list[tuple[str, int]]
    vocab: dict[str, int]
    max_len: int

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        text, label = self.pairs[i]
        ids = tokenize(text, self.vocab, self.max_len)
        L = len(ids)
        input_ids = torch.tensor(ids + [PAD] * (self.max_len - L), dtype=torch.long)
        mask = torch.tensor([True] * L + [False] * (self.max_len - L), dtype=torch.bool)
        return input_ids, mask, label


def corrupt_shuffle(ids: torch.Tensor, mask: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """OOD corruption 1: permute the valid tokens among their positions.

    The token multiset is preserved (same words, scrambled order).
    """
    out = ids.clone()
    pos = mask.nonzero().flatten().tolist()
    vals = ids[pos].tolist()
    rng.shuffle(vals)
    out[pos] = torch.tensor(vals, dtype=torch.long)
    return out


def corrupt_replace(
    ids: torch.Tensor, mask: torch.Tensor, vocab_size: int, rng: random.Random, frac: float = 0.3
) -> torch.Tensor:
    """OOD corruption 2: replace each valid token with a random content word w.p. ``frac``.

    ``vocab_size`` is the total vocab size (content words live in [2, vocab_size-1]).
    Padding positions are never touched.
    """
    out = ids.clone()
    for i in mask.nonzero().flatten().tolist():
        if rng.random() < frac:
            out[i] = rng.randint(2, vocab_size - 1)
    return out


def corrupt_heavy(
    ids: torch.Tensor, mask: torch.Tensor, vocab_size: int, rng: random.Random
) -> torch.Tensor:
    """OOD corruption 3 (heavier): replace EVERY valid token with a random content word.

    The token multiset is destroyed (no original word survives). This is a
    stronger in-domain corruption than ``corrupt_replace`` (frac=1.0).
    """
    out = ids.clone()
    for i in mask.nonzero().flatten().tolist():
        out[i] = rng.randint(2, vocab_size - 1)
    return out


def corrupt_char(
    text: str, vocab: dict[str, int], max_len: int, rng: random.Random, char_frac: float = 0.5
) -> list[int]:
    """OOD corruption 4 (heavier, character-level): mutate characters, re-tokenize.

    For each word, replace ``char_frac`` of its alphabetic characters with a
    random lowercase letter. The mutated words are usually out-of-vocabulary,
    so re-tokenization maps them to ``<unk>``. This tests robustness to
    sub-word / OOV corruption, which token-level replacement cannot produce.

    Returns the tokenized (truncated) list of ids.
    """
    words = text.lower().split()
    mutated: list[str] = []
    for w in words:
        chars = list(w)
        for i in range(len(chars)):
            if chars[i].isalpha() and rng.random() < char_frac:
                chars[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
        mutated.append("".join(chars))
    return tokenize(" ".join(mutated), vocab, max_len)


def load_ag_news(n: int) -> list[str]:
    """Different-domain OOD source: AG News headlines (HF ``ag_news``).

    AG News is a news-headline corpus, a different domain from SST-2 movie
    reviews. Tokenized with the SST-2 vocab it yields many ``<unk>`` tokens,
    a true domain shift (not an in-domain corruption).
    """
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news", split="train")
    # NOTE: index row-by-row; in this `datasets` version ds[:n] is not a
    # Dataset slice (iterating it yields column names, not rows).
    return [ds[i]["text"] for i in range(min(n, len(ds)))]


def load_data(cfg: Config) -> tuple[SST2Dataset, SST2Dataset, SST2Dataset, dict[str, int]]:
    """Full pipeline: load -> 80/10/10 split (seed 42) -> subsample -> tokenize.

    Returns:
        (train_ds, val_ds, test_ds, vocab).
    """
    pairs = load_sst2()
    tr, va, te = split_80_10_10(pairs, seed=cfg.seed)
    tr, va, te = tr[: cfg.n_train], va[: cfg.n_val], te[: cfg.n_test]
    vocab = build_vocab([t for t, _ in tr], cfg.vocab_size)
    return (
        SST2Dataset(tr, vocab, cfg.max_len),
        SST2Dataset(va, vocab, cfg.max_len),
        SST2Dataset(te, vocab, cfg.max_len),
        vocab,
    )
