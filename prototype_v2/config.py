"""Configuration for the Geometric Convergence Neural System v2 prototype.

Spec references: ``patentson/v2/patent_v2.md`` — Prototype Validation
[0284]-[0289], Experiment 1 (D=16, T=5, K=2).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    """All hyperparameters for one prototype run (frozen -> JSON-able, hashable)."""

    # --- spec Experiment 1 (patent_v2.md [0285]) ---
    D: int = 16  # geometric space dimensionality [0063]
    T: int = 5  # number of evolution steps [0093]
    K: int = 2  # attractors = number of classes [0117]

    # --- context encoder (task constraint: small trainable transformer) ---
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 512
    max_len: int = 32
    dropout: float = 0.1

    # --- point projection [0063] (two-layer MLP, tanh) ---
    proj_hidden: int = 64

    # --- geometric evolution operator [0081], [0086], [0089] ---
    evo_hidden: int = 64  # MLP hidden width (D+D+1 -> d_hidden -> D); spec does not fix it
    tau: float = 1.0  # attention temperature [0082]
    eta: float = 0.1  # step size [0090]

    # --- geometric loss [0146]-[0157] ---
    alpha: float = 0.1  # variance term weight [0157]
    beta: float = 0.05  # margin term weight [0157]

    # --- data (AGENTS.md §4.1: 80/10/10, seed=42) ---
    n_train: int = 20_000
    n_val: int = 5_000
    n_test: int = 2_000
    vocab_size: int = 20_000  # content-word budget (+ <pad>, <unk>)
    seed: int = 42

    # --- training ---
    lr: float = 3e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    max_epochs: int = 10
    patience: int = 3  # early stopping on val accuracy

    # --- geometric query thresholds (spec E [0201]-[0204]) ---
    delta_var: float = 0.05  # matches spec Experiment 3 "variance increase > 0.05" [0287]
    delta_conf: float = 0.05  # documented choice (spec leaves delta_conf open)

    # --- OOD thresholds (spec [0188]; how to set them is not fixed by spec) ---
    ood_quantile: float = 0.95  # thresholds = this quantile of in-distribution val scores

    @property
    def tag(self) -> str:
        """Run tag used in log headers and checkpoint names (AGENTS.md §11)."""
        return f"prototype_v2_sst2_d{self.D}t{self.T}k{self.K}"

    def to_dict(self) -> dict:
        return asdict(self)
