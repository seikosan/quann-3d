"""indexlm birim testleri: split determinizmi, PPL hesabı, oy verme.

Hepsi sentetik mini verikle koşar; corpus dosyasına dokunmaz.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import split_80_10_10  # noqa: E402
from phase0_ngram import count_ngrams, recursive_p  # noqa: E402
from phase1_jump import (  # noqa: E402
    JumpModel,
    build_follower_matrix,
    build_index,
    row_denominators,
    word_embeddings,
)


def test_split_determinism_and_disjoint():
    """Aynı seed → aynı bölme; %80/10/10 boyutları; kesişim yok."""
    texts = [f"c{i}" for i in range(100)]
    a_tr, a_va, a_te = split_80_10_10(texts, seed=42)
    b_tr, b_va, b_te = split_80_10_10(texts, seed=42)
    assert (a_tr, a_va, a_te) == (b_tr, b_va, b_te), "seed=42 aynı split'i vermedi"
    assert (len(a_tr), len(a_va), len(a_te)) == (80, 10, 10)
    all_parts = a_tr + a_va + a_te
    assert len(set(all_parts)) == 100, "split parçaları kesişiyor/eksik"
    # Farklı seed → farklı sıra ( olasılıksal ama 100 öğede neredeyse kesin )
    c_tr, _, _ = split_80_10_10(texts, seed=7)
    assert c_tr != a_tr


def test_count_ngrams_int_keys():
    """Kayan pencere n-gram sayacı doğru anahtar/sayı üretir."""
    seqs = [[0, 1, 2, 1]]
    # bigramlar: (0,1)=1, (1,2)=1, (2,1)=1
    big = count_ngrams(seqs, 2, m=3)
    assert big == {0 * 3 + 1: 1, 1 * 3 + 2: 1, 2 * 3 + 1: 1}
    # trigram: (0,1,2)=1, (1,2,1)=1
    tri = count_ngrams(seqs, 3, m=3)
    assert tri == {((0 * 3 + 1) * 3 + 2): 1, ((1 * 3 + 2) * 3 + 1): 1}


def test_recursive_p_hand_computed():
    """Jelinek-Mercer p(w|ctx) elle hesaplanan değerlerle uyuşur.

    Corpus 'a b c' (id 0,1,2), m=3, alpha=1, N=3:
      p_0(a) = (1+1)/(3+1*3) = 1/3
      ctx=(a): p = (c(a,b)+1*p_0(b))/(c(a)+1) = (1+1/3)/2 = 2/3
      ctx=(a,b): önce k=1 → 2/3; sonra k=2 → (c(a,b,c)+1*2/3)/(c(a,b)+1) = 5/6
    """
    models = {
        1: {0: 1, 1: 1, 2: 1},
        2: {0 * 3 + 1: 1, 1 * 3 + 2: 1},
        3: {((0 * 3 + 1) * 3 + 2): 1},
    }
    total = 3
    p_a = recursive_p(0, (), models, n=3, m=3, alpha=1.0, total_tokens=total)
    assert math.isclose(p_a, 1 / 3, rel_tol=1e-12)
    p_b = recursive_p(1, (0,), models, n=3, m=3, alpha=1.0, total_tokens=total)
    assert math.isclose(p_b, 2 / 3, rel_tol=1e-12)
    p_c = recursive_p(2, (0, 1), models, n=3, m=3, alpha=1.0, total_tokens=total)
    assert math.isclose(p_c, 5 / 6, rel_tol=1e-12)
    # Görülmeyen bağlam → alt dereceye düşer (p > 0, tanamlı)
    p_x = recursive_p(2, (1, 0), models, n=3, m=3, alpha=1.0, total_tokens=total)
    assert p_x > 0.0


def test_jump_voting_follows_index():
    """Komşu oylaması: tek kelime bağlamı kendi takipçisine oy verir.

    Mini vocab (m=4): 0:'a' 1:'b' 2:'c' 3=UNK. İndeks: a→b, a→b, a→c, b→c.
    'a' gömmesi kendini en yakın bulur → oy a'nın takipçilerine (b ağırlıklı).
    p(b) > p(c) > p(UNK) olmalı; dağılım toplamı 1.
    """
    m, dim = 4, 8
    emb = word_embeddings(m, dim, seed=42)
    words = np.array([0, 0, 0, 1], dtype=np.int32)
    followers = np.array([1, 1, 2, 2], dtype=np.int32)
    mat = build_follower_matrix(words, followers, m)
    denom = row_denominators(mat, alpha=1.0, m=m)
    # Tek bölge: tüm kelimeler merkez = ortalama gömme; basitlik için
    # centroids/members elle kurulur (k-means'siz deterministik test).
    centroids = emb.mean(axis=0, keepdims=True)
    members = [np.arange(m, dtype=np.int32)]
    model = JumpModel(
        emb=emb, centroids=centroids, members=members,
        follower_mat=mat, row_denom=denom, alpha=1.0,
        unigram_p=np.full(m, 1.0 / m, dtype=np.float32),
        ctx_k=1, top_m=2, n_clusters_use=1, temperature=0.5,
    )
    p = model.score([0])
    assert p.shape == (m,)
    # float32 gömmeler → toplam 1'den ~3e-8 sapabilir; tolerans 1e-6
    assert math.isclose(float(p.sum()), 1.0, rel_tol=1e-6), f"toplam={p.sum()}"
    assert p[1] > p[2] > p[3], f"oy sırası beklenenden farklı: {p}"
    # Bağlam boş → unigram
    p0 = model.score([])
    assert np.allclose(p0, model.unigram_p)


def test_follower_matrix_sums_and_sparsity():
    """Ham sayım matrisi: satır toplamı = çift sayısı; seyrek kalır."""
    words = np.array([0, 0, 1], dtype=np.int32)
    followers = np.array([1, 2, 2], dtype=np.int32)
    mat = build_follower_matrix(words, followers, m=3)
    assert mat.format == "csr"
    assert mat.nnz == 3  # (0,1),(0,2),(1,2) — yoğunlaşma YOK
    rows = np.diff(mat.indptr)
    assert rows.tolist() == [2, 1, 0]
