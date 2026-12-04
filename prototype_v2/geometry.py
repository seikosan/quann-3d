"""Pure geometric functions of the Geometric Convergence Neural System (v2).

Implements the deterministic, parameter-free parts of the spec
(``patentson/v2/patent_v2.md``, DETAILED DESCRIPTION A-E):

* Geometric Reader 118 [0099]-[0113]: centroid, variance, std, covariance,
  eigenvalues, second-eigenvalue ratio, attractor distances, nearest index.
* Inference [0181]-[0190]: decision ``k* = argmin_k d_k`` [0112], confidence
  ``conf = 1 - d_k*/max_k d_k`` [0187], OOD flag
  ``(sigma > sigma_thr) OR (d_min > d_thr)`` [0188].
* Geometric Query (point removal) [0195]-[0204]: remove point k from P_0,
  re-run the evolution, compare the final geometric state.

All functions are batched over a leading batch dimension and accept an
optional mask (bool/float, 1 = valid point) for padding-aware computation.
"""
from __future__ import annotations

import torch


def centroid(points: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Centroid c(P) = (1/N) * sum_i p_i  [0101].

    Args:
        points: (..., N, D) point cloud.
        mask: (..., N) optional, 1 = valid point.

    Returns:
        (..., D) centroid.
    """
    if mask is None:
        return points.mean(dim=-2)
    m = mask.to(points.dtype).unsqueeze(-1)
    n = m.sum(dim=-2).clamp_min(1.0)
    return (points * m).sum(dim=-2) / n


def variance(points: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Variance sigma^2(P) = (1/N) * sum_i ||p_i - c(P)||^2  [0103].

    Args:
        points: (..., N, D) point cloud.
        mask: (..., N) optional, 1 = valid point.

    Returns:
        (...) variance (mean squared distance to the centroid).
    """
    c = centroid(points, mask)
    d2 = (points - c.unsqueeze(-2)) ** 2
    d2 = d2.sum(dim=-1)
    if mask is None:
        return d2.mean(dim=-1)
    m = mask.to(d2.dtype)
    n = m.sum(dim=-1).clamp_min(1.0)
    return (d2 * m).sum(dim=-1) / n


def std(points: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Standard deviation sigma(P) = sqrt(sigma^2(P))  [0105]."""
    return variance(points, mask).sqrt()


def covariance(points: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Covariance C(P) = (1/N) * sum_i (p_i - c)(p_i - c)^T  [0107].

    Args:
        points: (B, N, D) point cloud.
        mask: (B, N) optional, 1 = valid point.

    Returns:
        (B, D, D) covariance matrix.
    """
    c = centroid(points, mask)
    x = points - c.unsqueeze(-2)
    if mask is not None:
        x = x * mask.to(x.dtype).unsqueeze(-1)
        n = mask.to(x.dtype).sum(dim=-1).clamp_min(1.0)[..., None, None]
    else:
        n = float(points.shape[-2])
    return torch.einsum("...pi,...pj->...ij", x, x) / n


def eigenvalues(cov: torch.Tensor) -> torch.Tensor:
    """Eigenvalues of the covariance, descending: lambda_1 >= ... >= lambda_D  [0108].

    Args:
        cov: (..., D, D) symmetric PSD matrix.

    Returns:
        (..., D) eigenvalues in descending order.
    """
    lam = torch.linalg.eigvalsh(cov)  # ascending
    return lam.flip(dims=(-1,))


def second_eigenvalue_ratio(cov: torch.Tensor) -> torch.Tensor:
    """Second eigenvalue ratio lambda_2 / lambda_1  [0109] (collapse indicator)."""
    lam = eigenvalues(cov)
    lam1 = lam[..., 0].clamp_min(1e-12)
    if lam.shape[-1] >= 2:
        lam2 = lam[..., 1]
    else:
        lam2 = torch.zeros_like(lam1)
    return lam2 / lam1


def pair_geometry(points: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pair Geometry Encoder 114 [0068]-[0074].

    Computes the pairwise geometric features between all points in the cloud.
    Symmetric: features for (i, j) equal those for (j, i) up to the sign of
    the difference vector [0074].

    Args:
        points: (B, N, D) point cloud.

    Returns:
        Dict of (B, N, N) tensors:
          ``diff``:      d_ij = p_i - p_j  [0069]
          ``dist``:      ||d_ij||_2  [0070]
          ``cos``:       cosine similarity  [0071]
          ``norm_dist``: ||d_ij|| / max_k ||d_ik||  [0072]
    """
    diff = points.unsqueeze(2) - points.unsqueeze(1)  # (B, N, N, D)
    dist = diff.norm(dim=-1)  # (B, N, N)
    pi = points.norm(dim=-1).unsqueeze(2)  # (B, N, 1)
    pj = points.norm(dim=-1).unsqueeze(1)  # (B, 1, N)
    cos = (points.unsqueeze(2) * points.unsqueeze(1)).sum(dim=-1) / (pi * pj).clamp_min(1e-12)
    norm_dist = dist / dist.amax(dim=-1, keepdim=True).clamp_min(1e-12)
    return {"diff": diff, "dist": dist, "cos": cos, "norm_dist": norm_dist}


def attractor_distances(centroid: torch.Tensor, attractors: torch.Tensor) -> torch.Tensor:
    """Attractor distances d_k = ||c(P_T) - A_k|| for all k  [0110].

    Args:
        centroid: (..., D) cloud centroid.
        attractors: (K, D) attractor points.

    Returns:
        (..., K) distances.
    """
    return (centroid.unsqueeze(-2) - attractors).norm(dim=-1)


def decide(centroid: torch.Tensor, attractors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decision k* = argmin_k d_k  [0112].

    Args:
        centroid: (..., D) cloud centroid.
        attractors: (K, D) attractor points.

    Returns:
        (k_star (...,), distances (..., K)).
    """
    d = attractor_distances(centroid, attractors)
    return d.argmin(dim=-1), d


def confidence(distances: torch.Tensor) -> torch.Tensor:
    """Confidence conf = 1 - d_k* / max_k d_k  [0187].

    Args:
        distances: (..., K) attractor distances.

    Returns:
        (...) confidence in [0, 1].
    """
    d_min = distances.min(dim=-1).values
    d_max = distances.max(dim=-1).values.clamp_min(1e-12)
    return 1.0 - d_min / d_max


def ood_flag(
    sigma: torch.Tensor, d_min: torch.Tensor, sigma_thr: float, d_thr: float
) -> torch.Tensor:
    """OOD flag: OOD = (sigma > sigma_thr) OR (d_min > d_thr)  [0188].

    Args:
        sigma: (...) final cloud standard deviation.
        d_min: (...) minimum attractor distance.
        sigma_thr: variance/std threshold.
        d_thr: distance threshold.

    Returns:
        (...) boolean flag.
    """
    return (sigma > sigma_thr) | (d_min > d_thr)


def ood_score(
    sigma: torch.Tensor, d_min: torch.Tensor, sigma_thr: torch.Tensor, d_thr: torch.Tensor
) -> torch.Tensor:
    """Continuous OOD score for ranking (AUROC): max(sigma/sigma_thr, d_min/d_thr).

    The spec defines a binary flag [0188]; this is the documented continuous
    extension of the same two quantities (score > 1  <=>  flag True).

    Args:
        sigma: (...) final cloud standard deviation.
        d_min: (...) minimum attractor distance.
        sigma_thr: scalar threshold tensor.
        d_thr: scalar threshold tensor.

    Returns:
        (...) score, higher = more out-of-distribution.
    """
    return torch.maximum(sigma / sigma_thr.clamp_min(1e-12), d_min / d_thr.clamp_min(1e-12))


def geometric_query_example(
    P0: torch.Tensor,
    mask: torch.Tensor,
    evolve: "callable",
    attractors: torch.Tensor,
    delta_var: float = 0.05,
    delta_conf: float = 0.05,
) -> dict | None:
    """Geometric Query (point removal) for ONE example, spec section E [0195]-[0204].

    For each valid point k: remove it from P_0, re-run the full evolution, and
    compare the final geometric state (decision, variance, confidence). The
    query is exact: the full T-step evolution is re-executed [0205].

    Args:
        P0: (N, D) initial point cloud.
        mask: (N,) bool, valid points.
        evolve: callable (P (B, N, D), mask (B, N)) -> P_T (B, N, D); the
            T-step evolution (e.g. ``GeometricConvergenceSystem.evolve``).
        attractors: (K, D) attractor points.
        delta_var: variance-increase threshold [0201].
        delta_conf: confidence-decrease threshold [0204].

    Returns:
        None if fewer than 2 valid points (removal would empty the cloud).
        Otherwise a dict with per-token boolean tensors ``flip``,
        ``var_increase``, ``conf_decrease``, ``critical`` (critical = flip OR
        var_increase, per spec Experiment 3 [0287]) and the original
        final-state scalars.
    """
    n_valid = int(mask.sum())
    if n_valid < 2:
        return None
    P0v = P0[mask]  # (Nv, D)
    ones = torch.ones(1, n_valid, dtype=torch.bool, device=P0.device)
    # original final state [0197]
    P_T = evolve(P0v.unsqueeze(0), ones)[0]
    c = centroid(P_T)
    var = variance(P_T)
    d = attractor_distances(c, attractors)
    k_star = int(d.argmin())
    conf = confidence(d)
    # removals: variant k = cloud without point k  [0198]
    keep = ~torch.eye(n_valid, dtype=torch.bool, device=P0.device)  # (Nv, Nv)
    P0_var = P0v.unsqueeze(0).expand(n_valid, n_valid, P0.shape[-1]) * keep.unsqueeze(-1)
    P_T_var = evolve(P0_var, keep)  # (Nv, Nv, D)  [0199]
    c_var = centroid(P_T_var, keep)  # (Nv, D)
    var_var = variance(P_T_var, keep)  # (Nv,)
    d_var = attractor_distances(c_var, attractors)  # (Nv, K)
    k_var = d_var.argmin(dim=-1)
    conf_var = confidence(d_var)
    flip = k_var != k_star  # [0203]
    var_increase = (var_var - var) > delta_var  # [0201]
    conf_decrease = (conf_var - conf) < -delta_conf  # [0204]
    critical = flip | var_increase
    return {
        "n_tokens": n_valid,
        "flip": flip,
        "var_increase": var_increase,
        "conf_decrease": conf_decrease,
        "critical": critical,
        "k_star": k_star,
        "conf": float(conf),
        "var": float(var),
    }
