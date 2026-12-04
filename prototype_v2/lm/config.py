"""Configuration for the v2 prototype Experiment 2 (WikiText-2 language model).

Spec references: ``patentson/v2/patent_v2.md`` — Prototype Validation
[0286], claim 16 (hierarchical attractor store + KMeans init + geometric
lookup), DETAILED DESCRIPTION F [0212]-[0230].

Architecture is aligned with the actual prototype (task constraint): a small
trainable transformer (d_model=128, 2 layers, 4 heads) and a word-level
tokenizer (no BPE), matching Experiment 1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LMConfig:
    """All hyperparameters for one Experiment 2 run (frozen -> JSON-able)."""

    # --- spec Experiment 2 (patent_v2.md [0286]) / claim 16 ---
    D: int = 16  # geometric space dimensionality
    T: int = 5  # evolution steps (aligned with the prototype; spec [0286] says 10)
    C: int = 256  # number of cluster attractors (spec [0218], [0286])

    # --- context encoder (task constraint: small trainable transformer) ---
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 512
    max_len: int = 64  # LM context length (longer than Experiment 1's 32)
    window: int = 16  # context window for the per-position cloud (deviation)
    dropout: float = 0.1

    # --- point projection [0063] (two-layer MLP, tanh) ---
    proj_hidden: int = 64

    # --- geometric evolution operator [0081], [0086], [0089] ---
    evo_hidden: int = 64
    tau: float = 1.0
    eta: float = 0.1

    # --- cloud encoder + point head [0216]-[0217] ---
    cloud_hidden: int = 64  # cloud-state MLP width
    point_head_hidden: int = 64  # point-head MLP width

    # --- geometric / hybrid loss [0158], [0227] ---
    beta: float = 0.05  # margin term weight in the geometric loss
    gamma: float = 0.3  # cross-entropy weight in the hybrid loss [0227]

    # --- data (AGENTS.md §4.1: 80/10/10, seed=42) ---
    vocab_size: int = 20_000  # content-word budget (+ <pad>, <unk>)
    n_train: int | None = None  # None = full WikiText-2 train split
    n_val: int | None = None
    n_test: int | None = None
    seed: int = 42

    # --- training (3-phase: pretrain -> KMeans init -> finetune) ---
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    pretrain_epochs: int = 10  # phase 1: learn the point head (collect next-points)
    finetune_epochs: int = 15  # phase 3: hybrid loss with the frozen store
    patience: int = 5  # early stopping on val PPL
    kmeans_samples: int = 20_000  # predicted next-points collected for KMeans [0230]

    # --- OOD thresholds (spec [0188]/claim 18; how to set them is not fixed) ---
    ood_quantile: float = 0.95

    @property
    def tag(self) -> str:
        """Run tag (AGENTS.md §11): <model>_<corpus>_<config>."""
        return f"prototype_v2_wiki2_d{self.D}t{self.T}c{self.C}"

    def to_dict(self) -> dict:
        return asdict(self)
