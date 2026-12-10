"""(b) İndeks boyutu parametresi gerçekten o kadar cümle indeksliyor.

select_index_source tam N cümle döner (tavan: len(train)); encode_split'in
ürettiği index_ids sayısı = indeks cümle sayısı; build_index çift sayısı
Σ(len-1) ile birebir; JumpModel.score sembol uzayı boyutunda ve normalize.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Modül adı çakışması kilidi: run_scale → `from metrics import ...`; üst-düzey
# `metrics` adı fraud/src ile genmetrics arasında çakışıyor. Takım-koşusunda
# fraud testleri fraud/src'i sys.path başına koymuş olabilir; genmetrics'i
# path başına sabitle + önbelleği düşür, taze çözümlə (conftest başlangıçta
# yüklenir, fraud koleksiyonundan ÖNCE — kilit test modülünün import anında
# çalışmalı).
_GM = Path(__file__).resolve().parents[2] / "genmetrics"
if str(_GM) in sys.path:
    sys.path.remove(str(_GM))
sys.path.insert(0, str(_GM))
sys.modules.pop("metrics", None)

from indexscale.common import SEED, build_vocab, split_80_10_10, tokenize
from indexscale.jump import (
    JumpModel,
    build_follower_matrix,
    build_index,
    cluster_words,
    row_denominators,
    word_embeddings,
)
from indexscale.run_scale import encode_split, select_index_source


def _toy_corpus(n: int = 400) -> list:
    # Kelime dağarcığı dar: min_freq=2 testi için tekrarlı kelimeler.
    vocab_pool = ["ev", "su", "ekmek", "yol", "güneş", "deniz", "rüzgar"]
    rng = np.random.default_rng(0)
    return [" ".join(vocab_pool[i] for i in rng.integers(0, len(vocab_pool), 8))
            for _ in range(n)]


def test_select_index_source_exact_count():
    """N > corpus → tavan (tüm train); N < corpus → TAM N, ön ek."""
    texts = _toy_corpus(300)
    train, _va, _te = split_80_10_10(texts, seed=SEED)
    assert len(train) == 240
    assert len(select_index_source(train, 100)) == 100
    assert select_index_source(train, 100) == train[:100]
    # Tavan davranışı: 1.5M'lik train'de 2M istenseydi hepsi kullanılırdı.
    assert len(select_index_source(train, 10_000)) == 240


def test_select_index_source_rejects_nonpositive():
    import pytest
    with pytest.raises(ValueError):
        select_index_source(["a"], 0)


def test_encode_split_index_ids_match_index_size():
    """İndeks boyutu N → index_ids tam N satır; val/test ayrı tutulur."""
    texts = _toy_corpus(400)
    train, val, test = split_80_10_10(texts, seed=SEED)
    index_texts = select_index_source(train, 150)
    vocab, itos, index_ids, val_ids, test_ids = encode_split(
        index_texts, val, test, min_freq=1)
    assert len(index_ids) == 150 == len(index_texts)
    assert len(val_ids) == len(val)
    assert len(test_ids) == len(test)
    assert len(itos) == len(vocab)
    # encode: UNK = len(vocab) sabidi; her id yarıçapın içinde
    assert all(0 <= w < len(vocab) + 1 for seq in index_ids for w in seq)


def test_build_index_pair_count():
    """Çift sayısı = her cümle için len-1 (cümle sonu takipçi taşımaz)."""
    ids = [[0, 1, 2], [3], [1, 1, 0, 2]]  # 2 + 0 + 3 = 5 çift
    words, followers = build_index(ids)
    assert words.shape[0] == followers.shape[0] == 5
    assert list(zip(words, followers)) == [
        (0, 1), (1, 2), (1, 1), (1, 0), (0, 2)]


def test_jump_model_distribution_shape_and_normalization():
    """score(): (m,) boyut, toplam≈1; boş bağlam → unigram_p."""
    texts = _toy_corpus(200)
    train, _va, _te = split_80_10_10(texts, seed=SEED)
    index_texts = select_index_source(train, 100)
    vocab, _itos, index_ids, _v, _t = encode_split(
        index_texts, [], [], min_freq=1)
    m = len(vocab) + 1
    words, followers = build_index(index_ids)
    mat = build_follower_matrix(words, followers, m)
    counts = np.bincount(np.asarray(followers, dtype=np.int64),
                         minlength=m).astype(np.float64)
    alpha = 1e-4
    unigram_p = ((counts + 1.0) / (float(words.shape[0]) + 1.0 * m))
    emb = word_embeddings(m, 8, seed=SEED)
    _lab, centroids, members = cluster_words(emb, 2, seed=SEED)
    model = JumpModel(
        emb=emb, centroids=centroids, members=members, follower_mat=mat,
        row_denom=row_denominators(mat, alpha, m), alpha=alpha,
        unigram_p=unigram_p, ctx_k=3, top_m=5, n_clusters_use=2,
        temperature=0.1, ctx_decay=0.1, uni_mix=0.2)
    p = model.score([0, 1, 2])
    assert p.shape == (m,)
    assert abs(float(p.sum()) - 1.0) < 1e-6
    p_empty = model.score([])
    assert np.allclose(p_empty, unigram_p)


def test_min_freq_drops_rare_words():
    """min_freq=2: tek geçen kelime vocab dışı kalır (UNK'a düşer)."""
    texts = ["alfa beta gama", "alfa beta delta", "alfa epsilon"]
    vocab, _itos = build_vocab(texts, min_freq=2)
    assert "alfa" in vocab and "beta" in vocab
    assert "gama" not in vocab and "delta" not in vocab
    assert "epsilon" not in vocab
