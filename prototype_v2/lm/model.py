"""Language model embodiment of the Geometric Convergence Neural System (v2).

Spec references: ``patentson/v2/patent_v2.md``:
* DETAILED DESCRIPTION F [0212]-[0230] (LM embodiment)
* [0123]-[0132] (hierarchical attractor store + lookup)
* [0158]-[0163] (LM geometric loss + hybrid loss)
* claim 16 (hierarchical store + KMeans init + geometric lookup)
* claim 17 (confidence = 1 - d_min/max_dist)
* claim 18 (OOD when d_min > threshold)
* claim 20 (hybrid loss; word head used in training, removed at inference)

Architecture (aligned with the actual prototype, task constraint): a small
trainable causal transformer (d_model=128, 2 layers, 4 heads) and a
word-level tokenizer (no BPE), matching Experiment 1.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import geometry
from ..model import EvolutionOperator
from .config import LMConfig


class CausalEncoder(nn.Module):
    """Causal Transformer Encoder 920 [0214].

    Small trainable transformer (task constraint): d_model=128, 2 layers,
    4 heads. Causal (autoregressive) attention: position t attends only to
    positions <= t, so no future information leaks into the next-token
    prediction.
    """

    def __init__(self, cfg: LMConfig) -> None:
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
        """Encode tokens into contextual representations h_1..h_N [0214].

        Args:
            input_ids: (B, L) long token indices.
            attn_mask: (B, L) bool, True = valid token.

        Returns:
            (B, L, d_model) contextual representations (causal).
        """
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0)
        causal = torch.triu(
            torch.ones(L, L, device=input_ids.device, dtype=torch.bool), diagonal=1
        )
        x = self.encoder(x, mask=causal, src_key_padding_mask=~attn_mask)
        return self.ln(x)


class WordToPoint(nn.Module):
    """Word-to-Point Projection 930 [0215]: p_i = pi(h_i) in R^D.

    Two-layer MLP with tanh activation [0063].
    """

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.proj_hidden),
            nn.Tanh(),
            nn.Linear(cfg.proj_hidden, cfg.D),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Project representations to points.

        Args:
            h: (..., d_model) contextual representations.

        Returns:
            (..., D) points.
        """
        return self.net(h)


class CloudEncoder(nn.Module):
    """Cloud Encoder 940 [0216]: pair geometry -> cloud state representation.

    Computes the centroid, variance, mean pairwise distance, and mean pairwise
    cosine of the (evolved) cloud and maps them to a fixed-size cloud state via
    an MLP.

    The centroid alone is a low-variance feature (it is the mean of the cloud
    points, so averaging collapses the directional spread that the point head
    needs to produce distinct next-points). We therefore also feed the most
    recent cloud point (the evolved P_t, always the last, valid entry) so the
    cloud state retains the per-position directional signal.
    """

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * cfg.D + 3, cfg.cloud_hidden),
            nn.GELU(),
            nn.Linear(cfg.cloud_hidden, cfg.cloud_hidden),
        )

    def forward(self, P_T: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Args:
            P_T: (..., w, D) evolved cloud.
            mask: (..., w) bool, valid points.

        Returns:
            (..., cloud_hidden) cloud state.
        """
        c = geometry.centroid(P_T, mask)  # (..., D)
        var = geometry.variance(P_T, mask)  # (...)
        # pair_geometry expects (B, N, D): flatten the leading dims
        w = P_T.shape[-2]
        lead = P_T.shape[:-2]
        P_flat = P_T.reshape(-1, w, P_T.shape[-1])  # (B*L, w, D)
        feats = geometry.pair_geometry(P_flat)  # (B*L, w, w)
        dist = feats["dist"].view(*lead, w, w)  # (..., w, w)
        cos = feats["cos"].view(*lead, w, w)  # (..., w, w)
        eye = torch.eye(w, device=P_T.device, dtype=torch.bool)
        eye = eye.view(*([1] * (dist.dim() - 2)), w, w)
        valid = (~eye) & mask.unsqueeze(-2) & mask.unsqueeze(-1)  # (..., w, w)
        valid = valid.to(dist.dtype)
        n_pairs = valid.sum(dim=(-2, -1)).clamp_min(1.0)
        mean_dist = (dist * valid).sum(dim=(-2, -1)) / n_pairs  # (...)
        mean_cos = (cos * valid).sum(dim=(-2, -1)) / n_pairs  # (...)
        # Most recent cloud point (last entry, always valid): retains the
        # per-position directional signal that the centroid averages away.
        p_last = P_T[..., -1, :]  # (..., D)
        x = torch.cat(
            [c, p_last, var.unsqueeze(-1), mean_dist.unsqueeze(-1), mean_cos.unsqueeze(-1)],
            dim=-1,
        )  # (..., 2D+3)
        return self.mlp(x)  # (..., cloud_hidden)


class PointHead(nn.Module):
    """Point Head 950 [0217]: predicts the next token's point from the cloud.

    Two-layer MLP (d_cloud + D -> d_hidden -> D). The input is the cloud state
    (a low-variance summary of the window) concatenated with the most recent
    evolved point ``p_last`` (the per-position directional signal that the
    cloud summary averages away). Feeding ``p_last`` directly is what lets the
    head emit distinct next-points per position; with the cloud state alone the
    head output collapses to a single direction and the nearest-attractor
    lookup degenerates.
    """

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.cloud_hidden + cfg.D, cfg.point_head_hidden),
            nn.GELU(),
            nn.Linear(cfg.point_head_hidden, cfg.D),
        )

    def forward(self, cloud_state: torch.Tensor, p_last: torch.Tensor) -> torch.Tensor:
        """Args:
            cloud_state: (..., cloud_hidden).
            p_last: (..., D) most recent evolved point.

        Returns:
            (..., D) predicted next-point.
        """
        x = torch.cat([cloud_state, p_last], dim=-1)
        return self.net(x)


class HierarchicalAttractorStore(nn.Module):
    """Hierarchical Attractor Store 960 [0218], [0123]-[0132].

    Two levels:
      Level 1 (cluster): C cluster attractors B_c in R^D.
      Level 2 (word):    one word attractor A_w in R^D per vocabulary word,
                         each assigned to a cluster (``cluster_of[w]``).

    Initialized by KMeans on predicted next-points (claim 16, [0230]):
      * cluster attractors = KMeans centroids on Q (predicted next-points);
      * word attractors    = mean of predicted next-points per target word
        (token-anchored, so each attractor corresponds to a specific token);
      * cluster_of[w]      = argmin_c ||A_w - B_c|| (nearest cluster).

    Stored as frozen buffers (not learnable) [0122].
    """

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.D = cfg.D
        self.C = cfg.C
        self.vocab_size = cfg.vocab_size + 2  # + <pad>, <unk>
        self.register_buffer("cluster_attractors", torch.zeros(cfg.C, cfg.D))
        self.register_buffer("word_attractors", torch.zeros(self.vocab_size, cfg.D))
        self.register_buffer("cluster_of", torch.zeros(self.vocab_size, dtype=torch.long))
        self.register_buffer("cluster_word_ids", torch.zeros(cfg.C, 1, dtype=torch.long))
        self.register_buffer("cluster_word_counts", torch.zeros(cfg.C, dtype=torch.long))
        self.register_buffer("max_dist", torch.tensor(1.0))
        self.initialized = False

    def initialize(
        self, Q: torch.Tensor, targets: torch.Tensor, cfg: LMConfig, seed: int = 42
    ) -> None:
        """Initialize the store from predicted next-points (claim 16, [0230]).

        Args:
            Q: (M, D) predicted next-points collected during pre-training.
            targets: (M,) target word ids corresponding to Q.
            cfg: LMConfig (for C, D, vocab_size).
            seed: KMeans random state.
        """
        from sklearn.cluster import KMeans

        device = self.cluster_attractors.device
        Q_cpu = Q.detach().cpu().numpy()
        targets_cpu = targets.detach().cpu().numpy()
        # Level 1: KMeans on Q with C clusters [0230](3)
        km = KMeans(n_clusters=cfg.C, n_init=10, random_state=seed)
        km.fit(Q_cpu)
        cluster_attractors = torch.tensor(km.cluster_centers_, dtype=torch.float32)
        # Level 2: token-anchored word attractors [0230](4)
        V = self.vocab_size
        Q_t = torch.tensor(Q_cpu, dtype=torch.float32)
        targets_t = torch.tensor(targets_cpu, dtype=torch.long)
        word_attractors = torch.zeros(V, cfg.D)
        word_attractors.scatter_add_(0, targets_t.unsqueeze(1).expand(-1, cfg.D), Q_t)
        counts = torch.bincount(targets_t, minlength=V)
        nonzero = counts > 0
        word_attractors[nonzero] = word_attractors[nonzero] / counts[nonzero].unsqueeze(1)
        # fallback for words with no targets: spread them out around the
        # global mean of Q (a single shared point would create one huge
        # cluster and break the geometric lookup). The offset scale is the
        # typical spread of Q (its per-dim std, averaged).
        global_mean = Q_t.mean(dim=0)
        no_target = ~nonzero
        n_no = int(no_target.sum())
        if n_no > 0:
            q_std = float(Q_t.std(dim=0).mean())
            gen = torch.Generator().manual_seed(seed)
            offsets = torch.randn(n_no, cfg.D, generator=gen) * (q_std * 0.5)
            word_attractors[no_target] = (
                global_mean.unsqueeze(0).repeat(n_no, 1) + offsets
            )
        # Normalize the attractors to the unit sphere so the geometric
        # space is well-conditioned (matches the normalized p_next). The
        # per-word means and KMeans centroids lie inside the sphere;
        # normalizing preserves their directions (the signal) while fixing
        # the scale, so the nearest-attractor lookup is meaningful.
        word_attractors = F.normalize(word_attractors, dim=-1)
        cluster_attractors = F.normalize(cluster_attractors, dim=-1)
        # cluster assignment: each word -> nearest cluster attractor
        d = (word_attractors.unsqueeze(1) - cluster_attractors.unsqueeze(0)).norm(dim=-1)
        cluster_of = d.argmin(dim=-1)  # (V,)
        # ensure no cluster is empty: for each empty cluster, steal its
        # closest word from a donor cluster that keeps >= 1 word. (Stealing
        # the word farthest from its own cluster bounces the same word
        # between clusters and re-empties the previous one.)
        counts_per_cluster = torch.bincount(cluster_of, minlength=cfg.C)
        for c in range(cfg.C):
            if counts_per_cluster[c] > 0:
                continue
            d_c = (word_attractors - cluster_attractors[c]).norm(dim=-1)  # (V,)
            donor_ok = counts_per_cluster[cluster_of] >= 2
            if not bool(donor_ok.any()):  # V > C guarantees a donor; be safe
                donor_ok = torch.ones(V, dtype=torch.bool)
            d_c = torch.where(donor_ok, d_c, torch.full_like(d_c, float("inf")))
            w = int(d_c.argmin())
            cluster_of[w] = c
            counts_per_cluster = torch.bincount(cluster_of, minlength=cfg.C)
        W_max = max(1, int(counts_per_cluster.max()))
        cluster_word_ids = torch.full((cfg.C, W_max), -1, dtype=torch.long)
        for c in range(cfg.C):
            words = (cluster_of == c).nonzero().squeeze(-1)
            n = len(words)
            if n > 0:
                cluster_word_ids[c, :n] = words
        # max distance in the attractor space (for confidence, claim 17)
        global_mean_w = word_attractors.mean(dim=0)
        dist_to_mean = (word_attractors - global_mean_w).norm(dim=-1)
        max_dist = 2.0 * dist_to_mean.max()
        # assign to buffers (on the model's device)
        self.cluster_attractors = cluster_attractors.to(device)
        self.word_attractors = word_attractors.to(device)
        self.cluster_of = cluster_of.to(device)
        self.cluster_word_ids = cluster_word_ids.to(device)
        self.cluster_word_counts = counts_per_cluster.to(device)
        self.max_dist = max_dist.to(device)
        self.initialized = True

    def lookup(self, p_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Geometric Lookup 970 [0219], [0126]-[0131].

        Args:
            p_next: (B, D) predicted next-points.

        Returns:
            (tokens (B,), d_min (B,), c_star (B,)).
            tokens: predicted word ids (nearest word attractor in the nearest
                cluster).
            d_min: distance to the nearest word attractor (OOD score, claim 18).
            c_star: selected cluster ids.
        """
        B = p_next.shape[0]
        # Level 1: nearest cluster [0127]-[0128]
        d_c = (p_next.unsqueeze(1) - self.cluster_attractors.unsqueeze(0)).norm(dim=-1)
        c_star = d_c.argmin(dim=-1)  # (B,)
        # Level 2: nearest word in the selected cluster [0129]-[0131]
        word_ids = self.cluster_word_ids[c_star]  # (B, W_max), -1 padded
        valid = word_ids >= 0  # (B, W_max)
        w_attr = self.word_attractors[word_ids.clamp(min=0)]  # (B, W_max, D)
        d_w = (p_next.unsqueeze(1) - w_attr).norm(dim=-1)  # (B, W_max)
        d_w = d_w.masked_fill(~valid, float("inf"))
        w_star = d_w.argmin(dim=-1)  # (B,)
        tokens = word_ids[torch.arange(B, device=p_next.device), w_star]  # (B,)
        d_min = d_w.gather(1, w_star.unsqueeze(1)).squeeze(1)  # (B,)
        return tokens, d_min, c_star

    def confidence(self, d_min: torch.Tensor) -> torch.Tensor:
        """Confidence = 1 - d_min / max_dist (claim 17, [0224])."""
        return 1.0 - d_min / self.max_dist.clamp_min(1e-12)


def lm_geometric_loss(
    p_next: torch.Tensor, A_y: torch.Tensor, A_neg: torch.Tensor, alpha: float
) -> torch.Tensor:
    """LM geometric loss [0159]: ||p_next - A_y||^2 + alpha * margin.

    The margin term uses the nearest negative (hardest negative) over a sampled
    set of negative tokens [0160].

    Args:
        p_next: (N, D) predicted next-points.
        A_y: (N, D) word attractor of the target.
        A_neg: (N, N_neg, D) word attractors of negative tokens.
        alpha: margin weight.

    Returns:
        Scalar batch-mean loss.
    """
    l_attractor = ((p_next - A_y) ** 2).sum(dim=-1)  # (N,)
    d_y = (p_next - A_y).norm(dim=-1)  # (N,)
    d_neg = (p_next.unsqueeze(1) - A_neg).norm(dim=-1)  # (N, N_neg)
    d_neg_min = d_neg.min(dim=-1).values  # (N,) hardest negative
    l_margin = (1.0 - (d_neg_min - d_y)).clamp_min(0.0)  # (N,)
    return (l_attractor + alpha * l_margin).mean()


class GeometricLM(nn.Module):
    """Full LM embodiment [0212]-[0219]: encode -> project -> (window) evolve
    -> read cloud state -> point head -> geometric lookup.

    Plus a training-only word head (d_model -> V) for the cross-entropy term of
    the hybrid loss [0227]/[0228]; removed at inference (claim 20).
    """

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = CausalEncoder(cfg)
        self.projection = WordToPoint(cfg)
        self.evolution = EvolutionOperator(cfg)
        self.cloud_encoder = CloudEncoder(cfg)
        self.point_head = PointHead(cfg)
        self.store = HierarchicalAttractorStore(cfg)
        self.word_head = nn.Linear(cfg.d_model, cfg.vocab_size + 2)  # training-only
        # Pretraining proxy targets: deterministic, seeded, well-spread unit
        # vectors (one per token). The learned projection pi(emb) is
        # directionally concentrated (measured mean pairwise cos ~0.998), so
        # using it as the geometric-loss target gives the geometric path no
        # spread to push p_next toward: the point head collapses to a single
        # direction, the store inherits the collapse, and the nearest-attractor
        # lookup is degenerate. Fixed random directions are well-conditioned
        # (pairwise cos ~0) and give the geometric path a strong signal to
        # spread. They are a pretraining-only scaffold; the store's word
        # attractors (learned from Q) replace them in the finetune phase.
        gen = torch.Generator().manual_seed(cfg.seed)
        proxy = torch.randn(cfg.vocab_size + 2, cfg.D, generator=gen)
        self.register_buffer("proxy_attractors", F.normalize(proxy, dim=-1))

    def _build_windows(self, P0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the per-position sliding-window clouds.

        Args:
            P0: (B, L, D) initial points.

        Returns:
            windows: (B, L, w, D) — ``windows[:, t]`` is the cloud for position
                t (the last ``w`` points ending at t, left-padded with zeros).
            mask: (B, L, w) bool — valid points in each window.
        """
        B, L, D = P0.shape
        w = self.cfg.window
        pad = torch.zeros(B, w - 1, D, device=P0.device)
        P0_pad = torch.cat([pad, P0], dim=1)  # (B, L + w - 1, D)
        # windows[:, t, k] = P0_pad[:, t + k]: the last w points ending at t
        idx = (
            torch.arange(L, device=P0.device).unsqueeze(1)
            + torch.arange(w, device=P0.device).unsqueeze(0)
        )  # (L, w)
        windows = P0_pad[:, idx, :]  # (B, L, w, D)
        t_idx = torch.arange(L, device=P0.device)
        n_valid = torch.clamp(t_idx + 1, max=w)  # (L,)
        j_idx = torch.arange(w, device=P0.device)
        mask = j_idx.unsqueeze(0) >= (w - n_valid).unsqueeze(1)  # (L, w)
        mask = mask.unsqueeze(0).expand(B, -1, -1)  # (B, L, w)
        return windows, mask

    def _evolve(self, windows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Evolve each window cloud over T steps (shared operator, [0092]).

        Args:
            windows: (B, L, w, D).
            mask: (B, L, w).

        Returns:
            (B, L, w, D) evolved clouds.
        """
        B, L, w, D = windows.shape
        flat = windows.reshape(B * L, w, D)
        mask_flat = mask.reshape(B * L, w)
        P = flat
        for _ in range(self.cfg.T):
            P = self.evolution(P, mask_flat)
        return P.reshape(B, L, w, D)

    def _forward_features(
        self, input_ids: torch.Tensor, attn_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode -> project -> window -> evolve -> cloud state -> p_next.

        Returns:
            h: (B, L, d_model) contextual representations.
            p_next: (B, L, D) predicted next-points (``p_next[:, t]`` predicts
                the token at position t+1).
        """
        h = self.encoder(input_ids, attn_mask)  # (B, L, d_model)
        P0 = self.projection(h)  # (B, L, D)
        windows, mask = self._build_windows(P0)  # (B, L, w, D), (B, L, w)
        P_T = self._evolve(windows, mask)  # (B, L, w, D)
        cloud_state = self.cloud_encoder(P_T, mask)  # (B, L, cloud_hidden)
        p_last = P_T[..., -1, :]  # (B, L, D) most recent evolved point
        p_next = self.point_head(cloud_state, p_last)  # (B, L, D)
        # Normalize to the unit sphere so the geometric space is
        # well-conditioned (directions carry the signal; the raw MLP
        # outputs collapse to a tiny ball near the origin, which breaks
        # the nearest-attractor lookup).
        p_next = F.normalize(p_next, dim=-1)
        return h, p_next

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        targets: torch.Tensor | None = None,
        use_store: bool = True,
    ):
        """Forward pass.

        Args:
            input_ids: (B, L).
            attn_mask: (B, L) bool.
            targets: (B, L) target word ids (-100 = ignored). If provided,
                compute the hybrid loss.
            use_store: if True (and the store is initialized), the geometric
                loss targets the store's word attractors (finetune phase); if
                False, it targets the proxy pi(emb(target)) (pretrain phase).

        Returns:
            If ``targets`` is None: p_next (B, L, D).
            Else: (loss, geo_loss, ce_loss).
        """
        h, p_next = self._forward_features(input_ids, attn_mask)
        if targets is None:
            return p_next
        valid = targets != -100  # (B, L)
        p_next_v = p_next[valid]  # (N, D)
        targets_v = targets[valid]  # (N,)
        use_real = use_store and self.store.initialized
        if use_real:
            A_y = self.store.word_attractors[targets_v]  # (N, D)
        else:
            # Pretraining proxy: fixed, well-spread unit vectors (see
            # __init__). The learned projection is too directionally
            # concentrated to serve as a geometric-loss target.
            A_y = self.proxy_attractors[targets_v]  # (N, D)
        # negatives (sampled, excluding the target) [0160]
        n_neg = 32
        neg_ids = torch.randint(
            2, self.cfg.vocab_size + 2, (p_next_v.shape[0], n_neg), device=p_next_v.device
        )
        is_target = neg_ids == targets_v.unsqueeze(1)
        if bool(is_target.any()):
            repl = torch.where(
                targets_v == 2,
                torch.tensor(3, device=p_next_v.device),
                torch.tensor(2, device=p_next_v.device),
            )
            neg_ids = torch.where(is_target, repl.unsqueeze(1).expand_as(neg_ids), neg_ids)
        if use_real:
            A_neg = self.store.word_attractors[neg_ids]  # (N, n_neg, D)
        else:
            A_neg = self.proxy_attractors[neg_ids]  # (N, n_neg, D)
        geo_loss = lm_geometric_loss(p_next_v, A_y, A_neg, self.cfg.beta)
        # cross-entropy on the word head [0228]
        logits = self.word_head(h)  # (B, L, V)
        logits_v = logits[valid]  # (N, V)
        ce_loss = F.cross_entropy(logits_v, targets_v)
        loss = geo_loss + self.cfg.gamma * ce_loss
        return loss, geo_loss, ce_loss

    @torch.no_grad()
    def predict(
        self, input_ids: torch.Tensor, attn_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inference via geometric lookup (word head removed, claim 20).

        Returns:
            tokens: (B, L) predicted next-token ids (``tokens[:, t]`` predicts
                position t+1).
            conf: (B, L) confidence (claim 17).
            d_min: (B, L) distance to the nearest word attractor (OOD score,
                claim 18).
        """
        _, p_next = self._forward_features(input_ids, attn_mask)
        B, L, D = p_next.shape
        tokens, d_min, _ = self.store.lookup(p_next.reshape(-1, D))
        tokens = tokens.reshape(B, L)
        d_min = d_min.reshape(B, L)
        conf = self.store.confidence(d_min)
        return tokens, conf, d_min

    def count_output_head_params(self) -> dict:
        """Output head parameter counts (for the efficiency claim [0221])."""
        return {
            "point_head_params": sum(p.numel() for p in self.point_head.parameters()),
            "word_head_params": sum(p.numel() for p in self.word_head.parameters()),
            "attractor_store_params": (
                self.store.word_attractors.numel() + self.store.cluster_attractors.numel()
            ),
        }


class BaselineLM(nn.Module):
    """Standard causal transformer LM baseline (same encoder, softmax head).

    Trained with cross-entropy only. Provides the PPL comparison for
    Experiment 2 (patent [0286]).
    """

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = CausalEncoder(cfg)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size + 2)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Args:
            input_ids: (B, L).
            attn_mask: (B, L) bool.

        Returns:
            (B, L, V) logits (logits[:, t] predicts position t+1).
        """
        h = self.encoder(input_ids, attn_mask)
        return self.head(h)
