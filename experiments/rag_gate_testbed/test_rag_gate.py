from __future__ import annotations

import numpy as np

from experiments.rag_gate_testbed.run_rag_gate import TfidfDocumentRetriever, evaluate_policy


class TinyTokenizer:
    def encode(self, text: str) -> list[int]:
        return [int(token) for token in text.split() if token.isdigit()]


class TinyRetriever:
    def __init__(self) -> None:
        self.calls = 0
        self.wall_seconds = 0.0
        self.retrieved_document_tokens = 0

    def reset_metrics(self) -> None:
        self.calls = 0
        self.wall_seconds = 0.0
        self.retrieved_document_tokens = 0

    def retrieve_distribution(self, _query: str, _context_ids: list[int]) -> dict[str, object]:
        self.calls += 1
        self.retrieved_document_tokens += 3
        return {
            "probabilities": np.asarray([0.05, 0.05, 0.85, 0.05]),
            "source_lines": [10],
            "similarities": [0.9],
            "evidence_source": "matched_context_continuations",
            "continuation_matches": 1,
            "retrieved_document_tokens": 3,
        }


def test_tfidf_retriever_returns_normalized_distribution_and_real_source_line() -> None:
    retriever = TfidfDocumentRetriever(
        [(10, "1 2 3 4"), (11, "9 8 7 6")], TinyTokenizer(), vocab_size=12, top_k=1
    )
    result = retriever.retrieve_distribution("1 2 3", [1, 2, 3])
    probabilities = result["probabilities"]
    assert probabilities.shape == (12,)
    assert np.isclose(probabilities.sum(), 1.0)
    assert int(probabilities.argmax()) == 4
    assert result["source_lines"] == [10]
    assert result["evidence_source"] == "matched_context_continuations"
    assert retriever.calls == 1


def test_tfidf_retriever_falls_back_to_retrieved_document_token_counts() -> None:
    retriever = TfidfDocumentRetriever(
        [(10, "1 2 3 4"), (11, "9 8 7 6")], TinyTokenizer(), vocab_size=12, top_k=1
    )
    result = retriever.retrieve_distribution("1 2 3", [5, 5, 5])
    assert result["evidence_source"] == "retrieved_document_token_frequency"
    assert np.isclose(result["probabilities"].sum(), 1.0)


def test_entropy_policy_retrieves_only_above_threshold_and_counts_work() -> None:
    questions = [
        {"source_line": 1, "window_start": 0, "context_ids": [0, 1, 2], "answer_id": 2, "question": "q1"},
        {"source_line": 2, "window_start": 1, "context_ids": [1, 2, 3], "answer_id": 3, "question": "q2"},
    ]
    log_probs = np.log(np.asarray([[0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1]]))
    entropy = np.asarray([1.2, 0.2])
    retriever = TinyRetriever()
    result = evaluate_policy(
        "entropy_gated", questions, log_probs, entropy, retriever,
        threshold_nats=0.5, lam=0.3, shared_model_seconds=1.0,
    )
    assert result["retrieval_calls"] == 1
    assert result["retrieval_frequency"] == 0.5
    assert result["retrieved_document_tokens"] == 3
    assert result["token_operations_proxy"] == 11
    assert result["per_question"][0]["retrieved"] is True
    assert result["per_question"][1]["retrieved"] is False
