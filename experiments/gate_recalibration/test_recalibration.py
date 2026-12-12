from __future__ import annotations

import numpy as np

from experiments.gate_recalibration.run_recalibration import (
    FEATURE_NAMES,
    detector_features,
    fit_detector_threshold,
    select_gate,
    tau_grid,
)


def test_tau_grid_contains_dense_validation_quantiles_and_a2_values() -> None:
    entropies = np.asarray([0.0, 1.0, 2.0, 3.0])
    grid = tau_grid(entropies, {"high": {"quantile": 0.75, "tau_nats": 2.5}})
    values = [row["tau_nats"] for row in grid]
    assert values == sorted(set(values))
    assert 2.5 in values
    assert any("A2_high_q0.75" in row["origins"] for row in grid if row["tau_nats"] == 2.5)
    assert 0.0 in values and 3.0 in values


def test_selection_maximizes_validation_em_then_minimizes_calls() -> None:
    candidates = [
        {"exact_match_count": 3, "retrieval_calls": 2, "lambda": 0.3, "tau_nats": 1.0},
        {"exact_match_count": 4, "retrieval_calls": 5, "lambda": 0.5, "tau_nats": 1.0},
        {"exact_match_count": 4, "retrieval_calls": 4, "lambda": 0.5, "tau_nats": 2.0},
        {"exact_match_count": 4, "retrieval_calls": 4, "lambda": 0.3, "tau_nats": 2.0},
    ]
    assert select_gate(candidates) == candidates[3]


def test_detector_features_use_only_inference_arrays_and_are_finite() -> None:
    cloud_logp = np.log(np.asarray([[0.7, 0.2, 0.1], [0.5, 0.3, 0.2]]))
    retrieved = np.asarray([[0.1, 0.8, 0.1], [1 / 3, 1 / 3, 1 / 3]])
    similarities = np.asarray([[0.9, 0.4, 0.0, 0.0, 0.0], [0, 0, 0, 0, 0]])
    matrix = detector_features(
        cloud_logp, np.asarray([0.8, 1.0]), retrieved, similarities, np.asarray([True, False])
    )
    assert matrix.shape == (2, len(FEATURE_NAMES))
    assert np.isfinite(matrix).all()
    assert matrix[0, FEATURE_NAMES.index("cloud_retrieved_top1_agreement")] == 0.0
    assert matrix[1, FEATURE_NAMES.index("retrieved_top1_probability")] == 0.0
    assert "gold" not in " ".join(FEATURE_NAMES)
    assert "exact_match" not in " ".join(FEATURE_NAMES)


def test_operating_threshold_obeys_validation_flag_budget() -> None:
    scores = np.asarray([0.95, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20])
    errors = np.asarray([True, True, False, True, False, True, False, False])
    threshold = fit_detector_threshold(scores, errors, flag_rate_cap=0.25)
    flagged = scores >= threshold
    assert flagged.mean() <= 0.25
    assert int((flagged & errors).sum()) == 2
