"""Neural modules of the Geometric Convergence Neural System (v2 patent prototype).

Spec references: ``patentson/v2/patent_v2.md``, DETAILED DESCRIPTION A-C:

* ``ContextEncoder``        -- Context Encoder 110 [0053]-[0060]
* ``PointProjection``       -- Point Projection 112 [0061]-[0067]
* ``EvolutionOperator``     -- Geometric Evolution Operator 116 [0075]-[0097]
* ``AttractorStore``        -- Attractor Store 120 [0114]-[0122]
* ``GeometricConvergenceSystem`` -- full forward: encode -> project -> evolve
  -> read -> decide (inference procedure [0181]-[0190])
* ``geometric_loss``        -- Geometric Loss Function [0145]-[0156]
* ``BaselineSoftmax``       -- same encoder + standard softmax head (accuracy
  baseline, same training budget)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from . import geometry
from .config import Config


class ContextEncoder(nn.Module):
    """Context Encoder 110 [0053]-[0060].

    Small trainable transformer (task constraint): d_model=128, 2 layers,
    4 heads. Position-aware embodiment [0066] (positional embeddings) so the
    encoder can use word order; the point-cloud evolution itself is
    permutation-invariant (set-based).
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size + 2, cfg.d_model)  # + <pad>, <unk>
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=cfg.n_layers, enable_nested_tensor=False
        )
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Encode tokens into contextual representations h_1..h_N [0060].

        Args:
            input_ids: (B, L) long token indices.
            attn_mask: (B, L) bool, True = valid token (False = padding).

        Returns:
            (B, L, d_model) contextual representations.
        """
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0)
        x = self.encoder(x, src_key_padding_mask=~attn_mask)
        return self.ln(x)


class PointProjection(nn.Module):
    """Point Projection 112 [0061]-[0067]: p_i = pi(h_i; theta_pi) in R^D.

    Two-layer MLP with tanh activation [0063].
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.proj_hidden),
            nn.Tanh(),
            nn.Linear(cfg.proj_hidden, cfg.D),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Project representations to the initial point cloud P_0 [0065].

        Args:
            h: (B, L, d_model) contextual representations.

        Returns:
            (B, L, D) initial point cloud.
        """
        return self.net(h)


class EvolutionOperator(nn.Module):
    """Geometric Evolution Operator 116 [0075]-[0097].

    One step F_t: P_t = F_t(P_{t-1}; theta_t). The shared embodiment [0092]
    (F_1 = ... = F_T, claim 3) is used: the same weights at every step.

    Per step, for each point p_i [0078]-[0091]:
      (1) pairwise features with all other points (pair geometry encoder [0068]);
      (2) w_ij = softmax(-||p_i - p_j|| / tau) over j != i  [0081];
      (3) n_i = (sum_j w_ij p_j) / (sum_j w_ij)  [0084] (softmax => denom 1);
      (4) dp_i = MLP([p_i; n_i; ||p_i - n_i||]), (D+D+1 -> d_hidden -> D), GELU [0086];
      (5) p_i' = p_i + eta * dp_i  [0089].

    The update depends only on the point's location and its neighbors'
    locations [0094]; the operator is permutation-equivariant.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.tau = cfg.tau
        self.eta = cfg.eta
        self.mlp = nn.Sequential(
            nn.Linear(2 * cfg.D + 1, cfg.evo_hidden),
            nn.GELU(),
            nn.Linear(cfg.evo_hidden, cfg.D),
        )

    def forward(self, points: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply one evolution step to a batch of clouds.

        Args:
            points: (B, N, D) point cloud at step t.
            mask: (B, N) bool/float, 1 = valid point (padding-aware).

        Returns:
            (B, N, D) evolved cloud; padded slots stay zero.
        """
        B, N, D = points.shape
        if mask is None:
            mask = torch.ones(B, N, device=points.device, dtype=torch.bool)
        else:
            mask = mask.bool()
        # (1) pairwise features [0068]-[0072]; attention uses the Euclidean distance [0081]
        feats = geometry.pair_geometry(points)
        dist = feats["dist"]  # (B, N, N)
        neg = -dist / self.tau
        eye = torch.eye(N, device=points.device, dtype=torch.bool).unsqueeze(0)
        invalid_j = ~mask.unsqueeze(1)  # (B, 1, N)
        neg = neg.masked_fill(eye | invalid_j, float("-inf"))
        no_neighbor = neg.isinf().all(dim=-1)  # (B, N): no valid j != i
        neg = neg.masked_fill(no_neighbor.unsqueeze(-1), 0.0)
        w = neg.softmax(dim=-1)  # (B, N, N), rows sum to 1
        # (3) weighted neighbor average [0084]
        n = torch.bmm(w, points)
        n = torch.where(no_neighbor.unsqueeze(-1), points, n)
        # (4) update vector [0086]
        d_pn = (points - n).norm(dim=-1, keepdim=True)
        dp = self.mlp(torch.cat([points, n, d_pn], dim=-1))
        # (5) update [0089]
        new_points = points + self.eta * dp
        return new_points * mask.unsqueeze(-1).to(new_points.dtype)


class AttractorStore(nn.Module):
    """Attractor Store 120 [0114]-[0122].

    K learnable attractor points A_k in R^D, one per class [0117].
    Initialized uniformly in [-1, 1]^D [0121].
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.attractors = nn.Parameter(torch.empty(cfg.K, cfg.D).uniform_(-1.0, 1.0))

    def forward(self) -> torch.Tensor:
        """Returns:
            (K, D) attractor points.
        """
        return self.attractors


@dataclass
class GeometricOutput:
    """Output of the full forward pass (inference procedure [0181]-[0190])."""

    k_star: torch.Tensor  # (B,) nearest attractor index [0112]
    conf: torch.Tensor  # (B,) confidence [0187]
    centroid: torch.Tensor  # (B, D) c(P_T) [0101]
    variance: torch.Tensor  # (B,) sigma^2(P_T) [0103]
    distances: torch.Tensor  # (B, K) d_k [0110]
    attractors: torch.Tensor  # (K, D) attractor points (for the loss)
    P0: torch.Tensor | None = None  # (B, L, D) initial cloud
    P_T: torch.Tensor | None = None  # (B, L, D) final cloud
    traj_centroid: torch.Tensor | None = None  # (B, T+1, D)
    traj_variance: torch.Tensor | None = None  # (B, T+1)


class GeometricConvergenceSystem(nn.Module):
    """Full system [0053]-[0122]: encode -> project -> evolve -> read -> decide."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = ContextEncoder(cfg)
        self.projection = PointProjection(cfg)
        self.evolution = EvolutionOperator(cfg)
        self.attractors = AttractorStore(cfg)

    def evolve(
        self, P0: torch.Tensor, mask: torch.Tensor, return_trajectory: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the shared operator T times [0092]: P_T = F_T(...F_1(P_0)).

        Args:
            P0: (B, N, D) initial cloud.
            mask: (B, N) valid-point mask.
            return_trajectory: if True, also return the trajectory analyzer
                output [0133]-[0134]: (c(P_t), sigma^2(P_t)) for t = 0..T.

        Returns:
            P_T (B, N, D), or (P_T, traj_centroid (B, T+1, D), traj_variance (B, T+1)).
        """
        P = P0
        cs: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        if return_trajectory:
            cs.append(geometry.centroid(P, mask))
            vs.append(geometry.variance(P, mask))
        for _ in range(self.cfg.T):
            P = self.evolution(P, mask)
            if return_trajectory:
                cs.append(geometry.centroid(P, mask))
                vs.append(geometry.variance(P, mask))
        if return_trajectory:
            return P, torch.stack(cs, dim=1), torch.stack(vs, dim=1)
        return P

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        return_clouds: bool = False,
        return_trajectory: bool = False,
    ) -> GeometricOutput:
        """Inference procedure [0181]-[0190].

        Args:
            input_ids: (B, L) long token indices.
            attn_mask: (B, L) bool, True = valid token.
            return_clouds: also return P_0 and P_T (needed by the geometric query).
            return_trajectory: also return the (centroid, variance) trajectory.

        Returns:
            GeometricOutput with decision k*, confidence, centroid, variance,
            attractor distances.
        """
        h = self.encoder(input_ids, attn_mask)  # [0182]
        P0 = self.projection(h)  # [0183]
        if return_trajectory:
            P_T, traj_c, traj_v = self.evolve(P0, attn_mask, return_trajectory=True)
        else:
            P_T = self.evolve(P0, attn_mask)  # [0184]
        c = geometry.centroid(P_T, attn_mask)  # [0185]
        var = geometry.variance(P_T, attn_mask)
        d = geometry.attractor_distances(c, self.attractors())
        k_star = d.argmin(dim=-1)  # [0186]
        conf = geometry.confidence(d)  # [0187]
        out = GeometricOutput(
            k_star=k_star,
            conf=conf,
            centroid=c,
            variance=var,
            distances=d,
            attractors=self.attractors(),
        )
        if return_clouds:
            out.P0, out.P_T = P0, P_T
        if return_trajectory:
            out.traj_centroid, out.traj_variance = traj_c, traj_v
        return out


def geometric_loss(out: GeometricOutput, labels: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    """Geometric Loss Function [0145]-[0156].

    L = L_attractor + alpha * L_variance + beta * L_margin (batch mean):
      L_attractor = ||c(P_T) - A_y||^2  [0149]
      L_variance  = sigma^2(P_T)  [0152]
      L_margin    = max(0, 1 - (d_k' - d_k*))  [0155],
                    k* = argmin_k d_k (nearest), k' = second-nearest.

    Args:
        out: GeometricOutput of a forward pass.
        labels: (B,) correct class indices.
        alpha: variance term weight [0157].
        beta: margin term weight [0157].

    Returns:
        Scalar batch-mean loss.
    """
    A_y = out.attractors[labels]  # (B, D)
    l_attractor = ((out.centroid - A_y) ** 2).sum(dim=-1)  # (B,)
    l_variance = out.variance  # (B,)
    d_sorted = out.distances.sort(dim=-1).values  # (B, K) ascending
    if d_sorted.shape[-1] >= 2:
        l_margin = (1.0 - (d_sorted[..., 1] - d_sorted[..., 0])).clamp_min(0.0)
    else:
        l_margin = torch.zeros_like(l_variance)
    return (l_attractor + alpha * l_variance + beta * l_margin).mean()


class BaselineSoftmax(nn.Module):
    """Accuracy baseline: the SAME ContextEncoder + a standard softmax head.

    Mean-pools the contextual representations over valid tokens and applies a
    linear map to K logits. Trained with cross-entropy under the same budget
    as the geometric system (task constraint).
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = ContextEncoder(cfg)
        self.head = nn.Linear(cfg.d_model, cfg.K)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Args:
            input_ids: (B, L) long token indices.
            attn_mask: (B, L) bool, True = valid token.

        Returns:
            (B, K) logits.
        """
        h = self.encoder(input_ids, attn_mask)
        m = attn_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return self.head(pooled)
