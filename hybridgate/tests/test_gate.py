"""Kapı formülü + entropi + VAL seçimi + indeks retriever'ı (sentetik, hermetik).

Kural (görev hipotezi): H(p_cloud) > τ ise p = (1−λ)·p_cloud + λ·p_index,
değilse p = p_cloud BİREBİR. λ=0 → pure. Seçim: min VAL PPL; eşitlikte
küçük λ, sonra küçük τ (muhafazakâr bağ).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from hybridgate.gate import (
    build_retriever,
    cloud_entropy_nats,
    gate_context,
    mix_log_prob,
    ppl_from_losses,
    select_tau_lambda,
)


# ---- Entropi ----

def test_entropy_uniform_equals_ln_v():
    """Düz dağılım entropisi = ln(V) nat (kapının üst sınırı sezgisi)."""
    v = 100
    logits = torch.zeros(2, v)
    h = cloud_entropy_nats(logits)
    assert torch.allclose(h, torch.tensor([math.log(v), math.log(v)]), atol=1e-4)


def test_entropy_onehot_near_zero():
    """Tek-token garantili dağılım → entropi ≈ 0 (kapı asla açmaz)."""
    logits = torch.full((1, 50), -20.0)
    logits[0, 7] = 20.0
    assert float(cloud_entropy_nats(logits)[0]) < 1e-3


# ---- Kapı formülü ----

def test_gate_below_threshold_is_p_cloud_exactly():
    """H ≤ τ → harmanlanmış log-p, p_cloud'un log-p'sine BİREBİR eşit."""
    lpc = np.array([math.log(0.2), math.log(0.3)])
    lpi = np.array([math.log(0.7), math.log(0.6)])
    ent = np.array([1.0, 2.999])  # ikisi de τ=3.0 altında (2.999 ≤ 3.0)
    out = mix_log_prob(lpc, lpi, ent, tau=3.0, lam=0.5)
    np.testing.assert_array_equal(out, lpc)


def test_gate_above_threshold_is_mixture():
    """H > τ → log((1−λ)·p_cloud(t) + λ·p_index(t))."""
    lpc = np.array([math.log(0.3)])
    lpi = np.array([math.log(0.6)])
    ent = np.array([4.0])  # τ=3.0 üstü
    out = mix_log_prob(lpc, lpi, ent, tau=3.0, lam=0.5)
    np.testing.assert_allclose(out, [math.log(0.5 * 0.3 + 0.5 * 0.6)], rtol=1e-12)


def test_gate_lambda_zero_is_pure():
    """λ=0 → her entropide p_cloud birebir (görev testi: λ=0 → pure)."""
    rng = np.random.default_rng(42)
    lpc = np.log(rng.random(64) * 0.9 + 1e-6)
    lpi = np.log(rng.random(64) * 0.9 + 1e-6)
    ent = rng.random(64) * 8.0
    for tau in (0.0, 1.0, 5.0):
        out = mix_log_prob(lpc, lpi, ent, tau=tau, lam=0.0)
        np.testing.assert_array_equal(out, lpc)


def test_gate_threshold_strict_inequality():
    """H == τ → kapı AÇILMAZ (koşul katı: H > τ)."""
    lpc = np.array([math.log(0.4)])
    lpi = np.array([math.log(0.9)])
    out = mix_log_prob(lpc, lpi, np.array([3.0]), tau=3.0, lam=0.9)
    np.testing.assert_array_equal(out, lpc)


# ---- Paket-ortalama PPL ----

def test_ppl_from_losses_batch_mean_and_clamp():
    """avg = paket ortalamalarının ortalaması; exp(min(avg,20)) tavanı."""
    losses = np.array([1.0, 3.0, 1.0, 5.0])
    batch_ids = np.array([0, 0, 1, 1])  # paket ort: [2.0, 3.0] → avg 2.5
    assert abs(ppl_from_losses(losses, batch_ids) - math.exp(2.5)) < 1e-9
    assert ppl_from_losses(np.array([25.0]), np.array([0])) == math.exp(20.0)


# ---- VAL seçimi ----

def test_selection_tiebreak_prefers_small_lambda_then_small_tau():
    """Kapı hiç açılmasa tüm ızgara pure'e eşit → en küçük (λ, τ) kazanır."""
    n = 500
    ent = np.full(n, 0.1)  # tüm τ'ların altında → gate_rate=0, hepsi pure
    lpc = np.full(n, math.log(0.05))
    lpi = np.full(n, math.log(0.02))
    batch_ids = np.arange(n) % 64
    winner, results = select_tau_lambda(ent, lpc, lpi, batch_ids)
    assert len(results) == 7 * 5  # TAU_GRID × LAM_GRID
    assert winner.lam == 0.1 and winner.tau == 1.5
    assert all(r.gate_rate == 0.0 for r in results)


def test_selection_prefers_index_when_it_helps():
    """İndeks hedefte belirgin iyiyse yüksek λ'lı nokta seçilir (sinyâl testi)."""
    n = 2000
    rng = np.random.default_rng(7)
    ent = rng.random(n) * 6.0  # dağılım τ aralığını kapsasın
    lpc = np.full(n, math.log(0.02))
    lpi = np.full(n, math.log(0.5))  # indeks neredeyse her yerde daha iyi
    batch_ids = np.arange(n) % 64
    winner, _ = select_tau_lambda(ent, lpc, lpi, batch_ids)
    assert winner.lam == 0.9  # en büyük λ (indeks neredeyse her yerde iyi)


# ---- İndeks retriever (sentetik; m=50) ----

def _toy_index_rows():
    return [[0, 1, 2, 1, 0, 2, 1], [1, 2, 0, 2, 1, 0], [2, 0, 1, 0, 2, 1, 2]]


def test_retriever_score_is_distribution_and_deterministic():
    """score(): toplamı 1, negatif yok, aynı girdi → aynı çıktı; boş ctx → unigram."""
    r = build_retriever(_toy_index_rows(), m=50)
    p1 = r.score([1, 2])
    p2 = r.score([1, 2])
    assert p1.shape == (50,)
    assert (p1 >= 0).all()
    assert abs(float(p1.sum()) - 1.0) < 1e-9
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(r.score([]), r.unigram_p)


def test_retriever_context_uses_last_ctx_k_tokens():
    """Bağlam son ctx_k=3 token ile sınırlı: daha uzun ctx'nin ön eki aynı skoru verir."""
    r = build_retriever(_toy_index_rows(), m=50)
    short_ctx = [0, 2, 1]
    long_ctx = [1, 2, 0, 2, 1]  # son 3'ü = short_ctx
    np.testing.assert_array_equal(r.score(short_ctx), r.score(long_ctx))


def test_gate_context_takes_last_three():
    """gate_context pencerenin son ctx_k token'ını alır."""
    window = list(range(10))
    assert gate_context(window) == [7, 8, 9]
    assert gate_context([1, 2]) == [1, 2]  # kısa ctx olduğu gibi
