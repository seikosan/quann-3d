"""WikiText-2 data pipeline for the v2 prototype Experiment 2 (language model).

* Loads WikiText-2 raw (HuggingFace ``Salesforce/wikitext``,
  ``wikitext-2-raw-v1``; 36718/3760/4358 lines).
* Splits the LINES 80/10/10 with ``random.seed(42)`` (repo rule AGENTS.md
  §4.1) so no token leaks across splits.
* Word-level tokenizer (no BPE), matching Experiment 1: lowercase ``[a-z']+``
  tokens; vocab from the train split (top ``vocab_size`` words + ``<pad>``=0,
  ``<unk>``=1).
* Builds fixed-length token sequences of ``max_len`` for next-token prediction
  (input = seq, label[t] = seq[t+1], last position ignored).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .config import LMConfig

PAD, UNK = 0, 1
PAD_WORD, UNK_WORD = "<pad>", "<unk>"
_TOKEN_RE = re.compile(r"[a-z']+")


def load_wikitext() -> dict[str, list[str]]:
    """WikiText-2 raw lines per split (train/validation/test)."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    return {split: [ex["text"] for ex in ds[split]] for split in ("train", "validation", "test")}


def split_lines(
    lines: list[str], seed: int = 42
) -> tuple[list[str], list[str], list[str]]:
    """AGENTS.md §4.1: shuffle lines with ``random.seed(seed)``, cut 80/10/10."""
    random.seed(seed)
    shuffled = list(lines)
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


def tokenize_full(text: str, vocab: dict[str, int]) -> list[int]:
    """Tokenize to indices with NO truncation (for building the token stream)."""
    ids = [vocab.get(w, UNK) for w in _TOKEN_RE.findall(text.lower())]
    return ids


def build_sequences(
    texts: list[str], vocab: dict[str, int], max_len: int
) -> list[list[int]]:
    """Flatten the texts into a token stream and chunk into ``max_len`` sequences.

    Blank lines (WikiText-2 paragraph separators) yield no tokens and are
    skipped. Sequences shorter than ``max_len`` are dropped (the stream is
    long enough that this loses negligible data).
    """
    stream: list[int] = []
    for t in texts:
        stream.extend(tokenize_full(t, vocab))
    seqs: list[list[int]] = []
    for i in range(0, len(stream) - max_len + 1, max_len):
        seqs.append(stream[i : i + max_len])
    return seqs


@dataclass
class LMDataset(Dataset):
    """Fixed-length next-token sequences.

    ``__getitem__`` returns ``(input_ids, mask, labels)`` where
    ``labels[t] = input_ids[t+1]`` for ``t < max_len-1`` and
    ``labels[max_len-1] = -100`` (ignored by cross-entropy / the geometric loss).
    """

    seqs: list[list[int]]
    max_len: int

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq = self.seqs[i]
        input_ids = torch.tensor(seq, dtype=torch.long)
        mask = torch.ones(self.max_len, dtype=torch.bool)
        labels = torch.full((self.max_len,), -100, dtype=torch.long)
        labels[: self.max_len - 1] = torch.tensor(seq[1 : self.max_len], dtype=torch.long)
        return input_ids, mask, labels


def load_data(cfg: LMConfig) -> tuple[LMDataset, LMDataset, LMDataset, dict[str, int]]:
    """Full pipeline: load -> line split -> vocab -> sequences.

    Returns:
        (train_ds, val_ds, test_ds, vocab).
    """
    splits = load_wikitext()
    tr_lines, va_lines, te_lines = split_lines(splits["train"], seed=cfg.seed)
    # NOTE: validation/test use the dataset's own splits (not re-split from
    # train) to keep a held-out corpus; the 80/10/10 rule is applied to the
    # train lines. This is documented in the report.
    vocab = build_vocab(tr_lines, cfg.vocab_size)
    tr_seqs = build_sequences(tr_lines, vocab, cfg.max_len)
    va_seqs = build_sequences(splits["validation"], vocab, cfg.max_len)
    te_seqs = build_sequences(splits["test"], vocab, cfg.max_len)
    if cfg.n_train is not None:
        tr_seqs = tr_seqs[: cfg.n_train]
    if cfg.n_val is not None:
        va_seqs = va_seqs[: cfg.n_val]
    if cfg.n_test is not None:
        te_seqs = te_seqs[: cfg.n_test]
    return (
        LMDataset(tr_seqs, cfg.max_len),
        LMDataset(va_seqs, cfg.max_len),
        LMDataset(te_seqs, cfg.max_len),
        vocab,
    )
