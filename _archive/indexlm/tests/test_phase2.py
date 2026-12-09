"""indexlm Faz 2 birim testleri: konum-ağırlığı monotonluğu, cümle kapısı
oy dışarlama, IDF monotonluğu. Sentetik mini verikle koşar, corpus'a dokunmaz.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phase1_jump import build_follower_matrix, row_denominators  # noqa: E402
from phase2_jump import (  # noqa: E402
    Phase2Model,
    build_idf,
    candidate_grid,
    candidate_to_kwargs,
    position_weights,
)


def test_position_weights_monotonic():
    """Konum ağırlıkları: ctx sırasıyla (0=en eski) ARTAN, toplam=1.

    Yarı-ömrü küçüldükçe ağırlık son kelimeye daha dik düşer (orta
    konumların ağırlığı küçülür) — monotonluk + diklik koşulu birlikte.
    """
    w = position_weights(1.0, 4)
    assert w.shape == (4,)
    assert math.isclose(float(w.sum()), 1.0, rel_tol=1e-12)
    assert (np.diff(w) > 0).all(), f"ağırlıklar monotun değil: {w}"
    # Son kelime (index -1) en büyük
    assert w[-1] == float(np.max(w))
    # Yarı-ömre duyarlılığı: küçük yarı-ömür → eski konumlar daha hafif
    w_steep = position_weights(0.5, 4)
    w_flat = position_weights(2.0, 4)
    assert w_steep[0] < w_flat[0]
    assert w_steep[-1] > w_flat[-1]


def test_idf_decreases_with_frequency():
    """IDF: indekste sık geçen kelimenin ağırlığı seyrek olandan küçük."""
    # df: kelime0=3, kelime1=1, kelime2=0 (hiç indeks kelimesi değil)
    words = np.array([0, 0, 0, 1], dtype=np.int32)
    followers = np.array([1, 2, 2, 2], dtype=np.int32)
    mat = build_follower_matrix(words, followers, m=3)
    idf = build_idf(mat)
    assert idf[2] > idf[1] > idf[0], f"IDF monoton değil: {idf}"


def _tiny_gate_model(sent_thr: float) -> Phase2Model:
    """Mini kapı modeli: 4 kelime, one-hot gömme; 0→1 ve 2→3 takipçileri.

    Cümle yapıları: kelime0,1 → cümle0 (gömmesi emb[0] ile hizalı);
    kelime2 → cümle1 (emb[2] hizalı); kelime3 → hiç cümle yok.
    """
    m = 4
    emb = np.eye(m, dtype=np.float32)
    words = np.array([0, 2], dtype=np.int32)
    followers = np.array([1, 3], dtype=np.int32)
    mat = build_follower_matrix(words, followers, m)
    sent_embs = np.array([[1.0, 0, 0, 0], [0.0, 1.0, 0, 0]],
                         dtype=np.float32)
    # w0→[cümle0], w1→[cümle0], w2→[cümle1], w3→[] (CSR başlangıçları)
    ws_start = np.array([0, 1, 2, 3, 3], dtype=np.int64)
    ws_sents = np.array([0, 0, 1], dtype=np.int64)
    return Phase2Model(
        emb=emb, centroids=emb.mean(axis=0, keepdims=True),
        members=[np.arange(m, dtype=np.int32)],
        follower_mat=mat,
        row_denom=row_denominators(mat, 0.0001, m),
        alpha=0.0001, unigram_p=np.full(m, 0.25, dtype=np.float32),
        ctx_k=1, top_m=1, n_clusters_use=1, temperature=0.1,
        ctx_decay=1.0, uni_mix=0.0,
        sent_thr=sent_thr, sent_embs=sent_embs,
        ws_start=ws_start, ws_sents=ws_sents,
    )


def test_sentence_gate_excludes_votes():
    """Cümle kapısı: eşik aşılınca oy geçer, aşılmayınca oy dışlanır.

    Bağlam=[kelime0] → tek komşu kelime0 (d²=0). Kelime0'ın cümlesi (sent0)
    bağlamla cosine=1.0:
      thr=0.5 → kapı açık → oy takipçi kelime1'e akar (p[1] baskın).
      thr=1.5 → imkânsız eşik → kapı kapalı → oy yok, dağılım unigram'a düşer.
    """
    p_open = _tiny_gate_model(0.5).score([0])
    assert p_open.shape == (4,)
    assert p_open[1] > 0.5, f"kapı açık ama oy takipçiye gitmedi: {p_open}"
    p_closed = _tiny_gate_model(1.5).score([0])
    assert p_closed[1] < p_open[1], "kapı oyu dışlamadı"
    # Kapalıyken tüm kelimeler eşit (unigram fallback): toplam dağılım 1
    assert np.allclose(p_closed, 0.25), f"unigram fallback beklenirdi: {p_closed}"


def test_candidate_grid_and_kwargs():
    """Izgara boyutları + varyant→bayrak eşlemesi beklenen biçimde."""
    grid = candidate_grid(["v1", "v2", "v3", "v1v2v3"])
    # v1: 3 yarı-ömür × 2 idf = 6; v2: 3; v3: 3; birleşik: 1 → toplam 13
    assert len(grid) == 13
    kw = candidate_to_kwargs({"variant": "v1v3", "half_life": 2.0,
                              "use_idf": True, "sent_thr": 0.7})
    assert kw["per_position"] is True
    assert kw["half_life"] == 2.0
    assert kw["use_idf"] is True
    assert kw["sent_thr"] == 0.7
    assert kw["n_clusters_use"] == 4  # v2 bayrağı yok
    kw2 = candidate_to_kwargs({"variant": "v2", "top_r": 8})
    assert kw2["n_clusters_use"] == 8
    assert kw2["top_m"] == 100  # V2_TOP_M