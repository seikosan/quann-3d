"""Model-level tests: forward shapes, loss, mask correctness, query integration."""
from __future__ import annotations

import torch

from prototype_v2 import geometry
from prototype_v2.config import Config
from prototype_v2.model import (
    BaselineSoftmax,
    GeometricConvergenceSystem,
    geometric_loss,
)


def make_cfg() -> Config:
    """Tiny config for fast tests (same architecture, smaller dimensions)."""
    return Config(
        vocab_size=50,
        max_len=8,
        D=4,
        T=2,
        K=2,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        proj_hidden=8,
        evo_hidden=8,
    )


def test_geo_forward_shapes() -> None:
    cfg = make_cfg()
    model = GeometricConvergenceSystem(cfg).eval()
    B, L = 3, 5
    ids = torch.randint(2, 52, (B, L))
    mask = torch.ones(B, L, dtype=torch.bool)
    out = model(ids, mask, return_clouds=True, return_trajectory=True)
    assert out.k_star.shape == (B,)
    assert out.conf.shape == (B,)
    assert out.centroid.shape == (B, cfg.D)
    assert out.variance.shape == (B,)
    assert out.distances.shape == (B, cfg.K)
    assert out.P0 is not None and out.P0.shape == (B, L, cfg.D)
    assert out.P_T is not None and out.P_T.shape == (B, L, cfg.D)
    assert out.traj_centroid.shape == (B, cfg.T + 1, cfg.D)
    assert out.traj_variance.shape == (B, cfg.T + 1)
    assert torch.isfinite(out.centroid).all()
    assert torch.isfinite(out.conf).all()
    assert ((out.conf >= 0) & (out.conf <= 1)).all()
    assert (out.variance >= 0).all()


def test_geo_padding_invariance() -> None:
    """A sequence and its padded version must give the same decision (mask correctness)."""
    cfg = make_cfg()
    model = GeometricConvergenceSystem(cfg).eval()
    ids = torch.tensor([[5, 7, 9, 11]])
    mask = torch.tensor([[True, True, True, True]])
    ids_pad = torch.tensor([[5, 7, 9, 11, 0, 0, 0, 0]])
    mask_pad = torch.tensor([[True, True, True, True, False, False, False, False]])
    with torch.no_grad():
        o1 = model(ids, mask)
        o2 = model(ids_pad, mask_pad)
    assert int(o1.k_star[0]) == int(o2.k_star[0])
    assert torch.allclose(o1.conf, o2.conf, atol=1e-5)
    assert torch.allclose(o1.centroid, o2.centroid, atol=1e-4)


def test_geometric_loss_scalar_and_gradients() -> None:
    cfg = make_cfg()
    model = GeometricConvergenceSystem(cfg)
    ids = torch.randint(2, 52, (4, 6))
    mask = torch.ones(4, 6, dtype=torch.bool)
    labels = torch.tensor([0, 1, 0, 1])
    out = model(ids, mask)
    loss = geometric_loss(out, labels, cfg.alpha, cfg.beta)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_loss_decreases_on_synthetic() -> None:
    """Sanity: Adam steps on separable synthetic data reduce the geometric loss."""
    cfg = make_cfg()
    model = GeometricConvergenceSystem(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    ids = torch.randint(2, 11, (8, 5))
    ids[4:] = torch.randint(20, 41, (4, 5))
    mask = torch.ones(8, 5, dtype=torch.bool)
    labels = torch.tensor([0] * 4 + [1] * 4)
    first: float | None = None
    last = torch.tensor(0.0)
    for _ in range(50):
        out = model(ids, mask)
        loss = geometric_loss(out, labels, cfg.alpha, cfg.beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if first is None:
            first = float(loss.detach())
        last = loss
    assert float(last.detach()) < first


def test_baseline_forward_shapes() -> None:
    cfg = make_cfg()
    model = BaselineSoftmax(cfg).eval()
    ids = torch.randint(2, 52, (3, 5))
    mask = torch.ones(3, 5, dtype=torch.bool)
    logits = model(ids, mask)
    assert logits.shape == (3, cfg.K)
    assert torch.isfinite(logits).all()


def test_geometric_query_on_model() -> None:
    """End-to-end geometric query through the real T-step evolution."""
    cfg = make_cfg()
    model = GeometricConvergenceSystem(cfg).eval()
    ids = torch.randint(2, 52, (1, 6))
    mask = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        out = model(ids, mask, return_clouds=True)
        assert out.P0 is not None
        res = geometry.geometric_query_example(
            out.P0[0], mask[0], model.evolve, model.attractors(), 0.05, 0.05
        )
    assert res is not None
    assert res["n_tokens"] == 6
    assert res["flip"].shape == (6,)
    assert res["var_increase"].shape == (6,)
    assert res["conf_decrease"].shape == (6,)
    assert res["critical"].shape == (6,)
    assert torch.isfinite(torch.tensor([res["var"], res["conf"]])).all()


def test_evolution_permutation_equivariance() -> None:
    """Evolving a permuted cloud must equal the permuted evolved cloud (set semantics)."""
    torch.manual_seed(0)
    cfg = make_cfg()
    op = GeometricConvergenceSystem(cfg).evolution.eval()
    P = torch.randn(2, 5, 4)
    perm = torch.tensor([[3, 0, 4, 1, 2], [1, 4, 2, 0, 3]])
    idx = perm.unsqueeze(-1).expand(-1, -1, P.shape[-1])
    P_perm = P.gather(1, idx)
    with torch.no_grad():
        out = op(P)
        out_perm = op(P_perm)
    assert torch.allclose(out_perm, out.gather(1, idx), atol=1e-5)


def test_evolution_edge_cases_no_nan() -> None:
    torch.manual_seed(0)
    cfg = make_cfg()
    op = GeometricConvergenceSystem(cfg).evolution.eval()
    with torch.no_grad():
        # single point: no neighbors
        out1 = op(torch.randn(1, 1, 4))
        # all points identical: zero distances
        out2 = op(torch.ones(2, 3, 4))
        # one valid point among padding
        out3 = op(torch.randn(1, 4, 4), torch.tensor([[True, False, False, False]]))
    for out in (out1, out2, out3):
        assert torch.isfinite(out).all()
    assert out1.shape == (1, 1, 4)
    assert out3[0, 1:].abs().sum() == 0  # padding stays zero
