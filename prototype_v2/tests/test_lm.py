"""Tests for the Experiment 2 LM module (prototype_v2/lm/).

Covers: data pipeline (split/vocab/sequences/dataset), causal encoder
(causality!), hierarchical store (KMeans init + lookup + frozen buffers),
full model forward/predict shapes, and the geometric loss.
"""
from __future__ import annotations

import torch

from prototype_v2.lm import data as lm_data
from prototype_v2.lm.config import LMConfig
from prototype_v2.lm.model import (
    BaselineLM,
    GeometricLM,
    HierarchicalAttractorStore,
    lm_geometric_loss,
)


def make_cfg() -> LMConfig:
    """Tiny config for fast tests (same architecture, smaller dimensions)."""
    return LMConfig(
        D=4,
        T=2,
        C=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        max_len=8,
        window=4,
        proj_hidden=8,
        evo_hidden=8,
        cloud_hidden=8,
        point_head_hidden=8,
        vocab_size=50,
        batch_size=4,
    )


# ---------------------------------------------------------------- data


def test_split_lines_80_10_10() -> None:
    lines = [f"line {i}" for i in range(100)]
    tr, va, te = lm_data.split_lines(lines, seed=42)
    assert len(tr) == 80 and len(va) == 10 and len(te) == 10
    assert not set(tr) & set(va) and not set(va) & set(te) and not set(tr) & set(te)
    tr2, va2, te2 = lm_data.split_lines(lines, seed=42)
    assert tr == tr2 and va == va2 and te == te2  # deterministic


def test_build_vocab() -> None:
    texts = ["a a a b b c d e f g h i j k l m n o p q r s t u v w x y z"]
    vocab = lm_data.build_vocab(texts, max_size=5)
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1
    assert vocab["a"] == 2 and vocab["b"] == 3  # frequency order
    assert len(vocab) == 7  # pad + unk + 5


def test_build_vocab_tie_break_alphabetical() -> None:
    texts = ["b a c"]  # all frequency 1 -> alphabetical
    vocab = lm_data.build_vocab(texts, max_size=2)
    assert vocab["a"] == 2 and vocab["b"] == 3


def test_build_sequences_and_dataset() -> None:
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    seqs = lm_data.build_sequences(["a b a b a b a b a b a b a b a b a b a b a b a b"], vocab, 8)
    assert all(len(s) == 8 for s in seqs)
    assert len(seqs) == 3  # 30 tokens -> 3 chunks of 8 (6-token tail dropped)
    ds = lm_data.LMDataset(seqs, 8)
    ids, mask, labels = ds[0]
    assert mask.all()
    assert labels.tolist() == ids[1:].tolist() + [-100]


# ---------------------------------------------------------------- encoder


def test_causal_encoder_no_future_leak() -> None:
    cfg = make_cfg()
    enc = GeometricLM(cfg).encoder.eval()
    ids1 = torch.randint(2, 52, (1, 8))
    ids2 = ids1.clone()
    ids2[0, 5:] = torch.randint(2, 52, (3,))  # change the FUTURE
    mask = torch.ones(1, 8, dtype=torch.bool)
    h1 = enc(ids1, mask)
    h2 = enc(ids2, mask)
    assert h1.shape == (1, 8, cfg.d_model)
    assert torch.allclose(h1[:, :5], h2[:, :5], atol=1e-5)  # past unchanged
    assert not torch.allclose(h1[:, 5:], h2[:, 5:], atol=1e-5)  # future changed


# ---------------------------------------------------------------- store


def _synthetic_q_targets(cfg: LMConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Two well-separated groups of predicted next-points."""
    torch.manual_seed(0)
    q1 = torch.randn(100, cfg.D) + 5.0
    q2 = torch.randn(100, cfg.D) - 5.0
    Q = torch.cat([q1, q2])
    targets = torch.cat([torch.full((100,), 2), torch.full((100,), 3)])
    return Q, targets


def test_store_init_and_lookup() -> None:
    cfg = make_cfg()
    store = HierarchicalAttractorStore(cfg)
    Q, targets = _synthetic_q_targets(cfg)
    store.initialize(Q, targets, cfg, seed=42)
    assert store.initialized
    assert store.cluster_attractors.shape == (cfg.C, cfg.D)
    assert store.word_attractors.shape == (cfg.vocab_size + 2, cfg.D)
    # every word is assigned to a cluster
    assert store.cluster_of.shape == (cfg.vocab_size + 2,)
    assert (store.cluster_of >= 0).all() and (store.cluster_of < cfg.C).all()
    # no empty cluster
    counts = torch.bincount(store.cluster_of, minlength=cfg.C)
    assert (counts > 0).all()

    # query exactly at word 2's attractor -> word 2, d_min ~ 0
    q = store.word_attractors[2:3]
    tokens, d_min, c_star = store.lookup(q)
    assert tokens[0].item() == 2
    assert d_min[0].item() < 1e-4
    assert c_star[0].item() == store.cluster_of[2].item()
    conf = store.confidence(d_min)
    assert 0.0 <= conf[0].item() <= 1.0


def test_store_lookup_batch_valid_tokens() -> None:
    cfg = make_cfg()
    store = HierarchicalAttractorStore(cfg)
    Q, targets = _synthetic_q_targets(cfg)
    store.initialize(Q, targets, cfg, seed=42)
    q = torch.randn(7, cfg.D)
    tokens, d_min, c_star = store.lookup(q)
    assert tokens.shape == (7,) and d_min.shape == (7,) and c_star.shape == (7,)
    assert (tokens >= 0).all() and (tokens < cfg.vocab_size + 2).all()
    assert (d_min >= 0).all()


def test_store_frozen_after_optimizer_step() -> None:
    cfg = make_cfg()
    model = GeometricLM(cfg)
    Q, targets = _synthetic_q_targets(cfg)
    model.store.initialize(Q, targets, cfg, seed=42)
    before = model.store.word_attractors.clone()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ids = torch.randint(2, 52, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.bool)
    labels = torch.randint(2, 52, (2, 8))
    loss, _, _ = model(ids, mask, labels, use_store=True)
    loss.backward()
    opt.step()
    assert torch.equal(model.store.word_attractors, before)  # buffers untouched


# ---------------------------------------------------------------- model


def test_geometric_lm_forward_and_predict() -> None:
    cfg = make_cfg()
    model = GeometricLM(cfg).eval()
    B, L = 3, 8
    ids = torch.randint(2, 52, (B, L))
    mask = torch.ones(B, L, dtype=torch.bool)
    labels = torch.randint(2, 52, (B, L))
    loss, geo_loss, ce_loss = model(ids, mask, labels, use_store=False)
    assert abs(loss.item() - (geo_loss.item() + cfg.gamma * ce_loss.item())) < 1e-5
    assert torch.isfinite(loss)
    p_next = model(ids, mask)
    assert p_next.shape == (B, L, cfg.D)
    # predict requires an initialized store
    Q, targets = _synthetic_q_targets(cfg)
    model.store.initialize(Q, targets, cfg, seed=42)
    tokens, conf, d_min = model.predict(ids, mask)
    assert tokens.shape == (B, L) and conf.shape == (B, L) and d_min.shape == (B, L)
    assert ((conf >= 0) & (conf <= 1)).all()
    assert (d_min >= 0).all()


def test_baseline_lm_forward() -> None:
    cfg = make_cfg()
    model = BaselineLM(cfg).eval()
    B, L = 3, 8
    ids = torch.randint(2, 52, (B, L))
    mask = torch.ones(B, L, dtype=torch.bool)
    logits = model(ids, mask)
    assert logits.shape == (B, L, cfg.vocab_size + 2)
    assert torch.isfinite(logits).all()


def test_windows_and_mask() -> None:
    cfg = make_cfg()
    model = GeometricLM(cfg)
    P0 = torch.arange(cfg.max_len * cfg.D, dtype=torch.float).reshape(1, cfg.max_len, cfg.D)
    windows, mask = model._build_windows(P0)
    assert windows.shape == (1, cfg.max_len, cfg.window, cfg.D)
    assert mask.shape == (1, cfg.max_len, cfg.window)
    # position t has min(t+1, window) valid points
    for t in range(cfg.max_len):
        assert int(mask[0, t].sum()) == min(t + 1, cfg.window)
    # window at t ends at P0[t]
    assert torch.equal(windows[0, 0, -1], P0[0, 0])
    assert torch.equal(windows[0, 7, -1], P0[0, 7])
    # left padding is zero
    assert (windows[0, 0, :3] == 0).all()


def test_lm_geometric_loss_monotone() -> None:
    A_y = torch.zeros(1, 4)
    A_neg = torch.tensor([[5.0, 0.0, 0.0, 0.0]])
    l_near = lm_geometric_loss(torch.zeros(1, 4), A_y, A_neg, 0.05)
    l_far = lm_geometric_loss(torch.tensor([[100.0, 0.0, 0.0, 0.0]]), A_y, A_neg, 0.05)
    assert l_near.item() < l_far.item()


def test_head_param_counts() -> None:
    cfg = make_cfg()
    model = GeometricLM(cfg)
    head = model.count_output_head_params()
    assert head["point_head_params"] == (
        (cfg.cloud_hidden + cfg.D) * cfg.point_head_hidden + cfg.point_head_hidden
        + cfg.point_head_hidden * cfg.D + cfg.D
    )
    assert head["word_head_params"] == cfg.d_model * (cfg.vocab_size + 2) + (cfg.vocab_size + 2)
    assert head["attractor_store_params"] == (cfg.vocab_size + 2) * cfg.D + cfg.C * cfg.D
