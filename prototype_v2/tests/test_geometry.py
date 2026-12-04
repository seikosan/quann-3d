"""Unit tests for the pure geometric functions (spec A-E). Fast, synthetic data."""
from __future__ import annotations

import math

import torch

from prototype_v2 import geometry


def test_centroid_and_variance_known_values() -> None:
    p = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    c = geometry.centroid(p)
    assert torch.allclose(c, torch.tensor([2.0, 0.0]))
    assert math.isclose(float(geometry.variance(p)), 1.0, rel_tol=1e-6)
    assert math.isclose(float(geometry.std(p)), 1.0, rel_tol=1e-6)


def test_centroid_variance_masked() -> None:
    p = torch.tensor([[1.0, 0.0], [3.0, 0.0], [100.0, 0.0]])
    mask = torch.tensor([True, True, False])
    assert torch.allclose(geometry.centroid(p, mask), torch.tensor([2.0, 0.0]))
    assert math.isclose(float(geometry.variance(p, mask)), 1.0, rel_tol=1e-6)


def test_covariance_and_eigenvalues() -> None:
    p = torch.tensor([[1.0, 0.0], [3.0, 0.0], [2.0, 1.0], [2.0, -1.0]])
    cov = geometry.covariance(p)
    assert cov.shape == (2, 2)
    # variances: x in {1,3,2,2} -> 0.5 ; y in {0,0,1,-1} -> 0.5
    assert math.isclose(float(cov[0, 0]), 0.5, rel_tol=1e-5)
    assert math.isclose(float(cov[1, 1]), 0.5, rel_tol=1e-5)
    lam = geometry.eigenvalues(cov)
    assert lam.shape == (2,)
    assert float(lam[0]) >= float(lam[1]) - 1e-6  # descending
    assert math.isclose(float(geometry.second_eigenvalue_ratio(cov)), 1.0, rel_tol=1e-4)


def test_attractor_decision_nearest() -> None:
    A = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    c = torch.tensor([[1.0, 0.0], [9.0, 0.0]])
    k, d = geometry.decide(c, A)
    assert k.tolist() == [0, 1]
    assert torch.allclose(d[0], torch.tensor([1.0, 9.0]))


def test_confidence_formula() -> None:
    # conf = 1 - d_min / d_max  [0187]
    d = torch.tensor([[1.0, 3.0], [2.0, 2.0]])
    conf = geometry.confidence(d)
    assert math.isclose(float(conf[0]), 1 - 1 / 3, rel_tol=1e-6)
    assert math.isclose(float(conf[1]), 0.0, abs_tol=1e-6)


def test_ood_flag_thresholds() -> None:
    sigma = torch.tensor([0.1, 0.9, 0.5, 0.5])
    dmin = torch.tensor([0.1, 0.1, 0.9, 0.1])
    flag = geometry.ood_flag(sigma, dmin, 0.5, 0.5)
    assert flag.tolist() == [False, True, True, False]


def test_ood_score_matches_flag() -> None:
    sigma = torch.tensor([0.1, 0.9, 0.5, 0.5])
    dmin = torch.tensor([0.1, 0.1, 0.9, 0.1])
    s = geometry.ood_score(sigma, dmin, torch.tensor(0.5), torch.tensor(0.5))
    flag = geometry.ood_flag(sigma, dmin, 0.5, 0.5)
    assert torch.equal(s > 1.0, flag)


def test_geometric_query_synthetic() -> None:
    """Identity evolution: P_T = P_0.

    Cloud {A=[0,0], B=[1,0], C=[100,0]}, attractors {[0,0], [100,0]}:
    original centroid 33.67 -> k*=0, var=2200.22, conf=0.4924.
    Remove A: centroid 50.5 -> k*=1 (flip), var=2450.25 (increase), conf=0.0198 (decrease).
    Remove B: centroid 50 -> k*=0 (tie, argmin=0), var=2500 (increase), conf=0 (decrease).
    Remove C: centroid 0.5 -> k*=0, var=0.25 (decrease), conf=0.995 (increase).
    """

    def evolve(P: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return P

    P0 = torch.tensor([[0.0, 0.0], [1.0, 0.0], [100.0, 0.0]])
    mask = torch.ones(3, dtype=torch.bool)
    A = torch.tensor([[0.0, 0.0], [100.0, 0.0]])
    res = geometry.geometric_query_example(P0, mask, evolve, A, delta_var=0.05, delta_conf=0.05)
    assert res is not None
    assert res["k_star"] == 0
    assert res["flip"].tolist() == [True, False, False]
    assert res["var_increase"].tolist() == [True, True, False]
    assert res["conf_decrease"].tolist() == [True, True, False]
    assert res["critical"].tolist() == [True, True, False]


def test_geometric_query_single_point_returns_none() -> None:
    def evolve(P: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return P

    P0 = torch.tensor([[0.0, 0.0]])
    res = geometry.geometric_query_example(
        P0, torch.ones(1, dtype=torch.bool), evolve, torch.tensor([[0.0, 0.0]])
    )
    assert res is None


def test_pair_geometry_symmetry() -> None:
    torch.manual_seed(0)
    p = torch.randn(1, 4, 3)
    f = geometry.pair_geometry(p)
    d = f["dist"][0]
    assert torch.allclose(d, d.T, atol=1e-6)
    c = f["cos"][0]
    assert torch.allclose(c, c.T, atol=1e-6)
    assert torch.allclose(f["diff"][0], -f["diff"][0].transpose(0, 1), atol=1e-6)
    assert (f["norm_dist"][0] <= 1.0 + 1e-6).all()
    assert torch.allclose(torch.diag(f["dist"][0]), torch.zeros(4), atol=1e-6)
