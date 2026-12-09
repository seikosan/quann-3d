"""(a) Split determinizmi: seed=42, aynı girdi → aynı bölünüm.

AGENTS §4.1'in dilimleme kodbloğuyla (random.seed(42); random.shuffle;
int(n*0.8) dilimleri) birebir eşitlik doğrulanır; kesişimsizlik ve
seed değişiminin permütasyonu değiştirdiği sınanır.
"""
from __future__ import annotations

import random

from indexscale.common import SEED, load_sentences, split_80_10_10


def _toy(n: int = 1000) -> list:
    return [f"cümle {i}" for i in range(n)]


def test_split_deterministic_same_input_same_split():
    """Aynı girdi + aynı seed → iki çağrı birebir aynı üç bölümü döner."""
    texts = _toy()
    a = split_80_10_10(texts, seed=SEED)
    b = split_80_10_10(list(texts), seed=SEED)
    assert a == b


def test_split_sizes_and_disjointness():
    """80/10/10 oranları ve çift çift kesişimsizlik; birleşim = girdi."""
    texts = _toy(1000)
    tr, va, te = split_80_10_10(texts, seed=SEED)
    assert (len(tr), len(va), len(te)) == (800, 100, 100)
    assert not (set(tr) & set(va))
    assert not (set(tr) & set(te))
    assert not (set(va) & set(te))
    assert set(tr) | set(va) | set(te) == set(texts)


def test_split_matches_agents_snippet():
    """AGENTS §4.1 kod bloğuyla birebir aynı permütasyon (seed=42)."""
    texts = _toy(500)
    data = list(texts)
    random.seed(42)
    random.shuffle(data)
    n = len(data)
    tr, va = int(n * 0.8), int(n * 0.1)
    expect = (data[:tr], data[tr:tr + va], data[tr + va:])
    assert split_80_10_10(texts, seed=42) == expect


def test_split_seed_changes_permutation():
    """Farklı seed → aynı multiset, farklı sıralama (shuffle gerçekten shuffle)."""
    texts = _toy(200)
    a = split_80_10_10(texts, seed=42)
    b = split_80_10_10(texts, seed=7)
    assert sorted(a[0] + a[1] + a[2]) == sorted(texts)
    assert a != b


def test_load_sentences_skips_blank_and_max_texts(tmp_path):
    """Boş satırlar atlanır; max_texts üst sınırı uygundur; UTF-8 okunur."""
    f = tmp_path / "corpus.txt"
    f.write_text("bir\n\niki\n  üç  \n\ndört\n", encoding="utf-8")
    got = load_sentences(f)
    assert got == ["bir", "iki", "üç", "dört"]
    assert load_sentences(f, max_texts=2) == ["bir", "iki"]
