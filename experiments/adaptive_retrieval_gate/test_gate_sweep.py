from __future__ import annotations

import numpy as np

from experiments.adaptive_retrieval_gate.run_gate_sweep import (
    make_examples,
    select_validation_break_even,
    split_records,
    summarize_policy,
)


class FakeTokenizer:
    def encode(self, _text: str) -> list[int]:
        return list(range(15))

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


class FakeRetriever:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, _context_ids: list[int]) -> np.ndarray:
        self.calls += 1
        return np.asarray([0.05, 0.05, 0.85, 0.05], dtype=np.float64)


def test_split_records_uses_80_10_10_and_is_deterministic() -> None:
    records = [{"source_line": i, "text": str(i)} for i in range(100)]
    first = split_records(records, seed=42)
    second = split_records(records, seed=42)
    assert tuple(map(len, first)) == (80, 10, 10)
    assert first == second
    assert not ({r["source_line"] for r in first[0]} & {r["source_line"] for r in first[1]})
    assert not ({r["source_line"] for r in first[0]} & {r["source_line"] for r in first[2]})


def test_make_examples_emits_context_and_next_token() -> None:
    records = [{"source_line": 11, "text": "a source sentence"}]
    questions = make_examples(records, FakeTokenizer(), seq_len=10, cap=3, seed=5)
    assert len(questions) == 3
    assert all(len(item["context_ids"]) == 10 for item in questions)
    assert all(item["answer_id"] == item["window_start"] + 10 for item in questions)
    assert all(item["source_line"] == 11 for item in questions)


def test_summarize_policy_counts_retrieval_and_token_proxy() -> None:
    questions = [
        {"source_line": 1, "window_start": 0, "context_ids": [0, 1, 2], "answer_id": 2},
        {"source_line": 2, "window_start": 1, "context_ids": [1, 2, 3], "answer_id": 3},
    ]
    log_probs = np.log(np.asarray([[0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1]]))
    entropy = np.asarray([1.2, 0.2])
    retriever = FakeRetriever()
    baseline_known = np.asarray([True, False])
    result = summarize_policy(
        "low", 0.5, questions, log_probs, entropy, retriever,
        vocab_size=4, lam=0.3, ctx_k=3, baseline_known=baseline_known
    )
    assert result["retrieval_calls"] == 1
    assert result["retrieval_frequency"] == 0.5
    assert result["lm_input_tokens"] == 20
    assert result["lm_generated_tokens"] == 2
    assert result["retrieval_query_tokens"] == 3
    assert result["total_token_operations_proxy"] == 25
    assert retriever.calls == 1


def test_validation_break_even_selects_least_retrieval_without_loss() -> None:
    validation = {
        "policies": [
            {"policy": "no_retrieval", "accuracy": 0.70},
            {"policy": "low", "accuracy": 0.75, "accuracy_on_baseline_known_questions": 0.90, "retrieval_frequency": 0.80, "threshold_nats": 1.0},
            {"policy": "medium", "accuracy": 0.70, "accuracy_on_baseline_known_questions": 1.0, "retrieval_frequency": 0.50, "threshold_nats": 1.5},
            {"policy": "high", "accuracy": 0.65, "accuracy_on_baseline_known_questions": 1.0, "retrieval_frequency": 0.20, "threshold_nats": 2.0},
        ]
    }
    result = select_validation_break_even(
        validation, {"low": 0.25, "medium": 0.50, "high": 0.75}
    )
    assert result["selected_threshold"] == "medium"
    assert result["retrieval_frequency_reduction_vs_always_retrieve"] == 0.5


def test_validation_break_even_is_null_when_no_threshold_preserves_baseline() -> None:
    validation = {
        "policies": [
            {"policy": "no_retrieval", "accuracy": 0.8},
            {"policy": "low", "accuracy": 0.7, "retrieval_frequency": 0.8, "threshold_nats": 1.0},
        ]
    }
    result = select_validation_break_even(validation, {"low": 0.25})
    assert result["selected_threshold"] is None
    assert result["status"] == "no_validation_threshold_preserved_baseline_quality"
