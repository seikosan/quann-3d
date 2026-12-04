"""Data pipeline tests: split rule, vocab, tokenizer, corruptions (fast, no HF download)."""
from __future__ import annotations

import random

import torch

from prototype_v2 import data as data_mod


def test_split_80_10_10_rule() -> None:
    """AGENTS.md §4.1: seed 42, 80/10/10 cut, deterministic, disjoint."""
    pairs = [(f"s{i}", i % 2) for i in range(100)]
    tr, va, te = data_mod.split_80_10_10(pairs, seed=42)
    assert len(tr) == 80 and len(va) == 10 and len(te) == 10
    tr2, _, _ = data_mod.split_80_10_10(pairs, seed=42)
    assert tr == tr2  # deterministic
    s_tr = {t for t, _ in tr}
    s_va = {t for t, _ in va}
    s_te = {t for t, _ in te}
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)


def test_build_vocab_and_tokenize() -> None:
    vocab = data_mod.build_vocab(["hello world", "hello there"], max_size=10)
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1
    assert "hello" in vocab and "world" in vocab and "there" in vocab
    ids = data_mod.tokenize("Hello, world!", vocab, 8)
    assert ids == [vocab["hello"], vocab["world"]]
    assert data_mod.tokenize("!!! ???", vocab, 8) == [1]  # <unk> fallback (edge case)
    # truncation to max_len
    long_text = " ".join(["a"] * 50)
    assert len(data_mod.tokenize(long_text, vocab, 8)) == 8


def test_dataset_item_shapes() -> None:
    vocab = data_mod.build_vocab(["a b c"], max_size=10)
    ds = data_mod.SST2Dataset([("a b", 0), ("c", 1)], vocab, max_len=4)
    assert len(ds) == 2
    ids, mask, lab = ds[0]
    assert ids.shape == (4,) and mask.shape == (4,)
    assert mask.tolist() == [True, True, False, False]
    assert lab == 0
    assert ids[2:].tolist() == [0, 0]  # right-padded with <pad>


def test_corrupt_shuffle_keeps_multiset() -> None:
    rng = random.Random(0)
    ids = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])
    mask = torch.ones(8, dtype=torch.bool)
    out = data_mod.corrupt_shuffle(ids, mask, rng)
    assert sorted(out.tolist()) == sorted(ids.tolist())  # same multiset
    # padding positions must stay untouched
    ids2 = torch.tensor([5, 6, 0, 0])
    mask2 = torch.tensor([True, True, False, False])
    out2 = data_mod.corrupt_shuffle(ids2, mask2, rng)
    assert out2[2:].tolist() == [0, 0]


def test_corrupt_replace_only_valid_positions() -> None:
    rng = random.Random(0)
    ids = torch.tensor([5, 6, 0, 0])
    mask = torch.tensor([True, True, False, False])
    out = data_mod.corrupt_replace(ids, mask, vocab_size=10, rng=rng, frac=1.0)
    assert out[2:].tolist() == [0, 0]  # padding untouched
    assert all(2 <= v <= 9 for v in out[:2].tolist())  # content-word range
