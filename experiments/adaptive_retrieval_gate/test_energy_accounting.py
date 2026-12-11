from __future__ import annotations

import numpy as np

from experiments.adaptive_retrieval_gate.run_energy_accounting import (
    evaluate_arm,
    policy_mask,
)


class FakeRetriever:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, _context_ids: list[int]) -> np.ndarray:
        self.calls += 1
        return np.asarray([0.05, 0.05, 0.85, 0.05], dtype=np.float64)


def test_safety_net_only_falls_back_for_gate_negative_errors() -> None:
    entropies = np.asarray([0.2, 0.9, 0.1, 0.8])
    cloud_predictions = np.asarray([0, 0, 0, 2])
    gold = np.asarray([0, 1, 1, 3])
    mask, second_passes = policy_mask(
        "safety_net_oracle", entropies, tau=0.5,
        cloud_predictions=cloud_predictions, gold=gold,
    )
    assert mask.tolist() == [False, True, True, True]
    assert second_passes == 1


def test_always_retrieve_masks_every_question() -> None:
    mask, second_passes = policy_mask(
        "always_retrieve", np.asarray([0.1, 9.0]), tau=0.5,
        cloud_predictions=np.asarray([0, 1]), gold=np.asarray([0, 1]),
    )
    assert mask.tolist() == [True, True]
    assert second_passes == 0


def test_evaluate_arm_counts_tokens_retrieval_and_quality() -> None:
    questions = [
        {"context_ids": list(range(10)), "answer_id": 2},
        {"context_ids": list(range(10, 20)), "answer_id": 0},
    ]
    log_probs = np.log(np.asarray([[0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1]]))
    entropies = np.asarray([0.8, 0.1])
    retriever = FakeRetriever()
    result = evaluate_arm(
        "gated", questions, log_probs, entropies, retriever,
        tau=0.5, lam=0.3, ctx_k=3, power_w=15.0,
    )
    assert result["retrieval_calls"] == 1
    assert result["lm_input_tokens"] == 20
    assert result["lm_generated_tokens"] == 2
    assert result["retrieval_query_tokens"] == 3
    assert result["total_token_operations_proxy"] == 25
    assert result["correct"] == 2
    assert retriever.calls == 1
