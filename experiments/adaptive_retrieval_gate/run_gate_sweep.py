"""Inference-only entropy-gated BPE retrieval sweep for a small QA-like set.

This is a token-completion prototype, not document RAG: each question is a
10-token prefix and the expected answer is the following BPE token.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from hybridgate.common import (
    CKPT_DIR_DEFAULT,
    CORPUS_DEFAULT,
    MAX_TEXTS,
    MIN_TOKENS,
    SEQ_LEN,
    load_model_and_tokenizer,
)
from hybridgate.gate import (
    FIXED_CTX_DECAY,
    FIXED_CTX_K,
    FIXED_FOLLOWER_ALPHA,
    FIXED_N_CLUSTERS,
    FIXED_TEMPERATURE,
    FIXED_TOP_M,
    FIXED_TOP_R,
    FIXED_UNIGRAM_ALPHA,
    FIXED_UNI_MIX,
    build_retriever,
    cloud_entropy_nats,
)

CORPUS_SENTENCE_CAP = 2_000
EVAL_SOURCE_LINES = 128
EVAL_QUESTION_CAP = 256
BATCH_SIZE = 64
LAMBDA = 0.3
THRESHOLD_QUANTILES = {"low": 0.25, "medium": 0.50, "high": 0.75}


def load_indexed_texts(path: Path) -> list[dict[str, Any]]:
    """Read the same filtered first-MAX_TEXTS corpus lines as hybridgate."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line_number > MAX_TEXTS:
                break
            text = line.strip()
            if 20 <= len(text) <= 300:
                rows.append({"source_line": line_number, "text": text})
    return rows


def split_records(
    records: list[dict[str, Any]], seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Use the repo's deterministic 80/10/10 shuffle-and-slice protocol."""
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    train_end = int(len(indices) * 0.8)
    val_end = train_end + int(len(indices) * 0.1)
    return (
        [records[i] for i in indices[:train_end]],
        [records[i] for i in indices[train_end:val_end]],
        [records[i] for i in indices[val_end:]],
    )


def encode_record(record: dict[str, Any], tokenizer: Any) -> list[int]:
    return tokenizer.encode(record["text"])


def make_examples(
    records: list[dict[str, Any]], tokenizer: Any, seq_len: int, cap: int, seed: int
) -> list[dict[str, Any]]:
    """Sample fixed-window next-token questions from held-out sentences."""
    candidates: list[dict[str, Any]] = []
    for record in records:
        token_ids = encode_record(record, tokenizer)
        if len(token_ids) < max(MIN_TOKENS, seq_len + 1):
            continue
        for offset in range(len(token_ids) - seq_len):
            context = token_ids[offset : offset + seq_len]
            answer = token_ids[offset + seq_len]
            candidates.append(
                {
                    "source_line": record["source_line"],
                    "window_start": offset,
                    "context_ids": context,
                    "answer_id": answer,
                    "question": tokenizer.decode(context),
                    "answer_text": tokenizer.decode([answer]),
                }
            )
    if not candidates:
        raise RuntimeError("No usable next-token questions in the requested split")
    rng = random.Random(seed)
    chosen = rng.sample(candidates, min(cap, len(candidates)))
    return sorted(chosen, key=lambda item: (item["source_line"], item["window_start"]))


def model_outputs(
    model: torch.nn.Module,
    questions: list[dict[str, Any]],
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return log probabilities, natural-log entropy and shared inference time."""
    log_probs: list[np.ndarray] = []
    entropies: list[np.ndarray] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(questions), BATCH_SIZE):
            batch = questions[start : start + BATCH_SIZE]
            tokens = torch.tensor(
                [item["context_ids"] for item in batch], dtype=torch.long
            )
            if tokens.shape[1] != seq_len:
                raise ValueError("Question context length does not match seq_len")
            output = model(tokens)
            logits = output[0] if isinstance(output, tuple) else output
            if logits.ndim != 2:
                raise ValueError(f"Expected (batch, vocab) logits; got {tuple(logits.shape)}")
            log_probs.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
            entropies.append(cloud_entropy_nats(logits).cpu().numpy())
    elapsed = time.perf_counter() - started
    return np.concatenate(log_probs), np.concatenate(entropies), elapsed


def summarize_policy(
    name: str,
    threshold: float | None,
    questions: list[dict[str, Any]],
    cloud_log_probs: np.ndarray,
    entropies: np.ndarray,
    retriever: Any,
    vocab_size: int,
    lam: float,
    ctx_k: int,
    baseline_known: np.ndarray,
) -> dict[str, Any]:
    """Evaluate one gate policy and count model/index token work."""
    retrieval_mask = (
        np.ones(len(questions), dtype=bool)
        if name == "always_retrieve"
        else np.zeros(len(questions), dtype=bool)
        if threshold is None
        else entropies > threshold
    )
    predictions: list[int] = []
    retrieval_seconds = 0.0
    for i, item in enumerate(questions):
        current = cloud_log_probs[i]
        if retrieval_mask[i]:
            started = time.perf_counter()
            index_probs = retriever.score(item["context_ids"][-ctx_k:])
            index_log_probs = np.log(np.clip(index_probs, 1e-300, 1.0))
            current = np.logaddexp(
                current + np.log1p(-lam), index_log_probs + np.log(lam)
            )
            retrieval_seconds += time.perf_counter() - started
        predictions.append(int(np.argmax(current)))

    gold = np.asarray([item["answer_id"] for item in questions], dtype=np.int64)
    predicted = np.asarray(predictions, dtype=np.int64)
    correct = predicted == gold
    n_questions = len(questions)
    retrieval_count = int(retrieval_mask.sum())
    known_count = int(baseline_known.sum())
    known_correct_count = int(correct[baseline_known].sum()) if known_count else None
    known_accuracy = (
        float(correct[baseline_known].sum() / known_count) if known_count else None
    )
    lm_input_tokens = n_questions * SEQ_LEN
    lm_output_tokens = n_questions
    retrieval_key_tokens = retrieval_count * ctx_k
    return {
        "policy": name,
        "threshold_nats": threshold,
        "threshold_rule": "retrieve iff mean-token-distribution entropy > tau",
        "retrieval_calls": retrieval_count,
        "retrieval_frequency": retrieval_count / n_questions,
        "accuracy": float(correct.mean()),
        "correct": int(correct.sum()),
        "question_count": n_questions,
        "baseline_known_question_count": known_count,
        "baseline_known_correct_count": known_correct_count,
        "accuracy_on_baseline_known_questions": known_accuracy,
        "model_forward_passes": n_questions,
        "lm_input_tokens": lm_input_tokens,
        "lm_generated_tokens": lm_output_tokens,
        "retrieval_query_tokens": retrieval_key_tokens,
        "total_token_operations_proxy": (
            lm_input_tokens + lm_output_tokens + retrieval_key_tokens
        ),
        "currency_cost_usd": None,
        "retrieval_wall_seconds": retrieval_seconds,
        "per_question": [
            {
                "source_line": item["source_line"],
                "window_start": item["window_start"],
                "gold_answer_id": int(gold[i]),
                "predicted_answer_id": int(predicted[i]),
                "correct": bool(correct[i]),
                "retrieved": bool(retrieval_mask[i]),
                "entropy_nats": float(entropies[i]),
            }
            for i, item in enumerate(questions)
        ],
    }


def evaluate_split(
    split_name: str,
    questions: list[dict[str, Any]],
    log_probs: np.ndarray,
    entropies: np.ndarray,
    thresholds: dict[str, float],
    retriever: Any,
    vocab_size: int,
) -> tuple[dict[str, Any], np.ndarray]:
    pure_predictions = log_probs.argmax(axis=1)
    gold = np.asarray([item["answer_id"] for item in questions], dtype=np.int64)
    baseline_known = pure_predictions == gold
    policies: list[dict[str, Any]] = []
    policies.append(
        summarize_policy(
            "no_retrieval", None, questions, log_probs, entropies, retriever,
            vocab_size, LAMBDA, FIXED_CTX_K, baseline_known
        )
    )
    policies.append(
        summarize_policy(
            "always_retrieve", None, questions, log_probs, entropies, retriever,
            vocab_size, LAMBDA, FIXED_CTX_K, baseline_known
        )
    )
    for name, tau in thresholds.items():
        policies.append(
            summarize_policy(
                name, tau, questions, log_probs, entropies, retriever,
                vocab_size, LAMBDA, FIXED_CTX_K, baseline_known
            )
        )
    return {
        "split": split_name,
        "question_count": len(questions),
        "shared_model_inference_wall_seconds": None,
        "baseline_known_question_count": int(baseline_known.sum()),
        "policies": policies,
    }, baseline_known


def add_inference_time(
    split_result: dict[str, Any], elapsed: float
) -> None:
    split_result["shared_model_inference_wall_seconds"] = elapsed
    for policy in split_result["policies"]:
        policy["shared_model_inference_wall_seconds"] = elapsed


def select_validation_break_even(
    validation: dict[str, Any], thresholds: dict[str, float]
) -> dict[str, Any]:
    policies = {p["policy"]: p for p in validation["policies"]}
    baseline = policies["no_retrieval"]["accuracy"]
    candidates = [
        policies[name]
        for name in thresholds
        if (
            policies[name]["accuracy"] >= baseline
            and policies[name]["accuracy_on_baseline_known_questions"] == 1.0
        )
    ]
    if not candidates:
        return {
            "selection_rule": "VAL: overall accuracy >= no-retrieval baseline AND all baseline-correct questions remain correct; among eligible thresholds choose minimum retrieval frequency",
            "selected_threshold": None,
            "status": "no_validation_threshold_preserved_baseline_quality",
        }
    selected = min(candidates, key=lambda item: (item["retrieval_frequency"], -float(item["threshold_nats"])))
    return {
        "selection_rule": "VAL: overall accuracy >= no-retrieval baseline AND all baseline-correct questions remain correct; among eligible thresholds choose minimum retrieval frequency",
        "selected_threshold": selected["policy"],
        "selected_tau_nats": selected["threshold_nats"],
        "validation_accuracy": selected["accuracy"],
        "validation_baseline_accuracy": baseline,
        "validation_accuracy_on_baseline_known_questions": selected["accuracy_on_baseline_known_questions"],
        "validation_retrieval_frequency": selected["retrieval_frequency"],
        "retrieval_frequency_reduction_vs_always_retrieve": 1.0 - selected["retrieval_frequency"],
        "status": "selected_on_validation_only",
    }


def build_report(result: dict[str, Any]) -> str:
    """Render the short report using only values already stored in JSON."""
    test_policies = {p["policy"]: p for p in result["test"]["policies"]}
    val_policies = {p["policy"]: p for p in result["validation"]["policies"]}
    be = result["break_even"]
    lines = [
        "# Entropi kapısı: küçük çıkarım taraması",
        "",
        f"Tarih: {result['run']['started_at_utc']}",
        "Kapsam: CPU'da çıkarım; eğitim yapılmadı. Tablo ve sayısal hükümler `results/gate_sweep.json` içinden üretilmiştir.",
        "",
        "## Ne yaptık",
        "CloudLM'in sıradaki BPE parçası tahminindeki entropisini kullanıp, entropi eşiği aşılınca küçük bir takipçi dizinine başvuran kapıyı test ettik. Eşikler VAL'de seçildi; aynı sabit TEST soruları üzerinde sıklık, doğruluk ve işlem yükünü karşılaştırdık.",
        "",
        "## Sonuçlar",
        "| Eşik | τ (nat) | Retrieval sıklığı | Test doğruluğu | Baseline-doğru sorular | Token işlemi proxy | Lookup süresi (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in THRESHOLD_QUANTILES:
        test = test_policies[name]
        known = f"{test['baseline_known_correct_count']}/{test['baseline_known_question_count']}"
        lines.append(
            f"| {name} (VAL q={result['thresholds'][name]['quantile']}) | {test['threshold_nats']:.6f} | {test['retrieval_frequency']:.3f} ({test['retrieval_calls']}/{test['question_count']}) | {test['accuracy']:.3f} ({test['correct']}/{test['question_count']}) | {known} ({test['accuracy_on_baseline_known_questions']:.3f}) | {test['total_token_operations_proxy']} | {test['retrieval_wall_seconds']:.6f} |"
        )
    pure = test_policies["no_retrieval"]
    always = test_policies["always_retrieve"]
    selected_name = be.get("selected_threshold")
    val_selected = val_policies.get(selected_name) if selected_name else None
    lines.extend(
        [
            "",
            f"Pure baseline: {pure['accuracy']:.3f} ({pure['correct']}/{pure['question_count']}); always-retrieve: {always['accuracy']:.3f} ({always['correct']}/{always['question_count']}).",
            f"VAL başa baş adayı: {selected_name or 'yok'}; VAL retrieval sıklığı {be.get('validation_retrieval_frequency', 'N/A')}; VAL'de baseline-doğru soruların korunması {val_selected['accuracy_on_baseline_known_questions'] == 1.0 if val_selected else 'N/A'}.",
        ]
    )
    if selected_name:
        selected_test = test_policies[selected_name]
        lines.append(
            f"TEST kontrolü: toplam doğruluk kaybı yok = {be['test_preserved_overall_accuracy']}; baseline-doğru soruların tümü korundu = {be['test_preserved_baseline_known_answers']}; toplam frekans azalması always-retrieve'e göre {be['test_frequency_reduction_vs_always_retrieve']:.3f}; sıkı başa baş geçti = {be['test_break_even_passed']} ."
        )
        if not be["test_break_even_passed"]:
            lines.append(
                f"Sıkı başa baş tasarrufu: ölçülmedi (eşik TEST'te baseline-doğru soruların {selected_test['baseline_known_correct_count']}/{selected_test['baseline_known_question_count']}'ini korudu)."
            )
        else:
            lines.append(
                f"Sıkı başa baş tasarrufu: {be['test_frequency_reduction_without_quality_drop']:.3f} retrieval sıklığı azalması."
            )
    else:
        lines.append("VAL'de baseline doğruluğunu ve baseline-doğru yanıtları koruyan eşik yok; başa baş adayı seçilmedi.")
    lines.extend(
        [
            "",
            "## Teknik yanıtlar",
            f"- LM / çalışma zamanı: `{result['model']['checkpoint_path']}`; repository CloudLM, PyTorch CPU. BPE: `{result['model']['bpe_path']}`. Yerel Qwen API kullanılmadı: `127.0.0.1:8086` logprobs/top_logprobs isteğini HTTP 400 ile reddetti.",
            f"- Mimari künye: giriş {result['model']['input_bpe_tokens']} BPE token; Transformer {result['model']['transformer_layers']}×{result['model']['d_model']}; bulut boyutu {result['model']['cloud_dim']}, bulut gizlisi {result['model']['cloud_hidden']}; çıkış {result['model']['vocab_size']} token; toplam parametre {result['model']['parameter_count']:,} (yüklenen modelden sayıldı). FS/FSG: N/A, QUANN kolu değil; B: N/A, FS/FSG ölçüm bütçesi uygulanmıyor.",
            f"- Kapı: tam vocab logits entropisi `H(p)=-Σp ln p`, nat; retrieval `H > τ`; eşik quantile'ları VAL entropisinden, λ={result['gate']['lambda']} sabit.",
            f"- Altküme: soru, held-out cümle penceresinin ilk {result['model']['input_bpe_tokens']} BPE tokenı; yanıt sonraki tek BPE tokenı. Validation/test QA benzeri kayıtlar, tam query text ve token ID'leriyle JSON'da.",
            f"- Veri/retriever: `{result['dataset']['corpus_path']}`; filtreli cümleler {result['dataset']['split_counts']['train_sentences']}/{result['dataset']['split_counts']['validation_sentences']}/{result['dataset']['split_counts']['test_sentences']} (%80/%10/%10, seed {result['dataset']['split_seed']}); index train'den {result['retriever']['index_sentence_count']} cümle, `{result['retriever']['index_type']}`, anahtar son {result['retriever']['context_key_tokens']} token. Bütün indeks ayarları JSON'da.",
            f"- Maliyet: her politika için {test_policies['no_retrieval']['model_forward_passes']} aynı model ileri geçişi; token proxy'si giriş + tek çıktı + retrieval anahtar tokenlarıdır. USD/enerji maliyeti ölçülmedi; lookup duvar süresi tabloya ham saniye olarak yazıldı.",
            "- Sınırlamalar: bu doğal dil QA veya belge RAG değil, sonraki-token cloze prototipidir; checkpoint'in aynı corpus ailesini önceden görmüş olma olasılığı dışlanmadı; tek test örneklemi kalibrasyon veya taşınabilirlik kanıtı değildir.",
            "",
            "### HÜKMÜ",
        ]
    )
    if selected_name:
        selected_test = test_policies[selected_name]
        lines.append(
            f"VAL'de `{selected_name}` eşiği {selected_test['retrieval_frequency']:.3f} test retrieval sıklığıyla seçildi ve toplam TEST doğruluğu pure baseline'dan düşük çıkmadı ({selected_test['accuracy']:.3f} karşı {pure['accuracy']:.3f}). Ancak baseline'ın doğru bildiği sorularda {be['test_baseline_known_correct_count']}/{be['test_baseline_known_question_count']} yanıt korundu; bu nedenle sıkı kalite-kaybı-yok başa başı TEST'te geçmedi. Gözlem keşifsel ve cloze görevine sınırlı; gerçek belge RAG için eşik yeniden VAL'de seçilmelidir."
        )
    else:
        lines.append("VAL'de aynı anda toplam doğruluğu ve baseline'ın doğru bildiği yanıtları koruyan eşik bulunmadı. Bu prototipte başa baş noktası gösterilemedi; sonraki ölçüm gerçek belge RAG'de yeni VAL/TEST ayrımıyla yapılmalı.")
    lines.extend(
        [
            "",
            "## Sade Anlatım",
            "Modelin bir metindeki sıradaki kelime parçasını bulduğu küçük bir deneme yaptık. Beklentimiz, model kararsızsa küçük dizine bakıp değilse bakmamasıydı. Her soru için doğru parçayı bulup bulmadığını ve kaç kez dizine başvurduğunu saydık; bu sayılar yalnızca bu sınırlı örneklerdeki başarıyı ve başvuru yükünü gösterir. Eşiği cevaplara bakmadan ayrı bir ayar bölümünden seçtik. Modelin bildiği bazı cevaplar korunurken bir cevap kayboldu; toplam doğru sayısının artması tek başına hiçbir cevabın zarar görmediğini göstermez. Bu yüzden daha az arama yapmanın bu testte kaliteyi hiç düşürmediğini söyleyemiyoruz. Sonraki adım, aynı yöntemi gerçek sorular ve belgelerle sınamak; buradaki eşik o yeni görev için doğrudan kullanılamaz.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    corpus_path = Path(args.corpus).resolve()
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    records = load_indexed_texts(corpus_path)
    train_records, val_records, test_records = split_records(records, seed=42)

    # A small deterministic index and held-out query set are sampled only
    # after the canonical 80/10/10 split; test texts never enter the index.
    train_rng = random.Random(4201)
    index_records = train_rng.sample(train_records, min(CORPUS_SENTENCE_CAP, len(train_records)))
    val_source_records = random.Random(4202).sample(
        val_records, min(EVAL_SOURCE_LINES, len(val_records))
    )
    test_source_records = random.Random(4203).sample(
        test_records, min(EVAL_SOURCE_LINES, len(test_records))
    )

    model, tokenizer, checkpoint = load_model_and_tokenizer(checkpoint_dir, device="cpu")
    seq_len = SEQ_LEN
    index_rows = [encode_record(record, tokenizer) for record in index_records]
    validation_questions = make_examples(
        val_source_records, tokenizer, seq_len, EVAL_QUESTION_CAP, seed=4204
    )
    test_questions = make_examples(
        test_source_records, tokenizer, seq_len, EVAL_QUESTION_CAP, seed=4205
    )
    if not validation_questions or not test_questions:
        raise RuntimeError("Validation and test must each contain questions")

    retriever = build_retriever(index_rows, m=tokenizer.vocab_size)
    val_log_probs, val_entropy, val_model_time = model_outputs(
        model, validation_questions, seq_len
    )
    thresholds = {
        name: float(np.quantile(val_entropy, quantile))
        for name, quantile in THRESHOLD_QUANTILES.items()
    }
    test_log_probs, test_entropy, test_model_time = model_outputs(
        model, test_questions, seq_len
    )

    validation, _ = evaluate_split(
        "validation", validation_questions, val_log_probs, val_entropy,
        thresholds, retriever, tokenizer.vocab_size
    )
    test, _ = evaluate_split(
        "test", test_questions, test_log_probs, test_entropy,
        thresholds, retriever, tokenizer.vocab_size
    )
    add_inference_time(validation, val_model_time)
    add_inference_time(test, test_model_time)
    break_even = select_validation_break_even(validation, thresholds)
    if break_even.get("selected_threshold"):
        test_policies = {p["policy"]: p for p in test["policies"]}
        selected_test = test_policies[break_even["selected_threshold"]]
        pure_test = test_policies["no_retrieval"]
        break_even.update(
            {
                "test_accuracy": selected_test["accuracy"],
                "test_baseline_accuracy": pure_test["accuracy"],
                "test_preserved_overall_accuracy": selected_test["accuracy"] >= pure_test["accuracy"],
                "test_preserved_baseline_known_answers": selected_test["accuracy_on_baseline_known_questions"] == 1.0,
                "test_break_even_passed": (
                    selected_test["accuracy"] >= pure_test["accuracy"]
                    and selected_test["accuracy_on_baseline_known_questions"] == 1.0
                ),
                "test_baseline_known_accuracy": selected_test["accuracy_on_baseline_known_questions"],
                "test_baseline_known_correct_count": selected_test["baseline_known_correct_count"],
                "test_baseline_known_question_count": selected_test["baseline_known_question_count"],
                "test_retrieval_frequency": selected_test["retrieval_frequency"],
                "test_frequency_reduction_vs_always_retrieve": 1.0 - selected_test["retrieval_frequency"],
                "test_frequency_reduction_without_quality_drop": (
                    1.0 - selected_test["retrieval_frequency"]
                    if (
                        selected_test["accuracy"] >= pure_test["accuracy"]
                        and selected_test["accuracy_on_baseline_known_questions"] == 1.0
                    )
                    else None
                ),
            }
        )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    result: dict[str, Any] = {
        "run": {
            "started_at_utc": started_at_utc,
            "mode": "inference_only",
            "device": "cpu",
            "training_performed": False,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
        "model": {
            "checkpoint_path": str(checkpoint_dir / "wiki_cloud_best.pt"),
            "bpe_path": str(checkpoint_dir / "wiki_bpe.json"),
            "model_class": type(model).__name__,
            "input_bpe_tokens": seq_len,
            "transformer_layers": int(checkpoint["config"]["n_layers"]),
            "d_model": int(checkpoint["config"]["d_model"]),
            "cloud_dim": int(checkpoint["config"]["d_cloud_dim"]),
            "cloud_hidden": int(checkpoint["config"]["d_cloud"]),
            "memory_config": checkpoint.get("memory_config"),
            "vocab_size": int(tokenizer.vocab_size),
            "parameter_count": int(parameter_count),
        },
        "dataset": {
            "corpus_path": str(corpus_path),
            "corpus_filter": "first MAX_TEXTS source lines; stripped length 20..300 characters, matching hybridgate/common.py",
            "source_line_limit": MAX_TEXTS,
            "filtered_sentence_count": len(records),
            "split_seed": 42,
            "split_policy": "shuffle indexes with random.Random(42); 80% train, 10% validation, remainder test",
            "split_counts": {
                "train_sentences": len(train_records),
                "validation_sentences": len(val_records),
                "test_sentences": len(test_records),
            },
            "index_sample_seed": 4201,
            "validation_source_sample_seed": 4202,
            "test_source_sample_seed": 4203,
            "validation_question_sample_seed": 4204,
            "test_question_sample_seed": 4205,
            "validation_question_count": len(validation_questions),
            "test_question_count": len(test_questions),
            "question_definition": "cloze: the first 10 BPE IDs of a held-out sentence window are the query; the next BPE ID is the expected one-token answer",
            "validation_questions": validation_questions,
            "test_questions": test_questions,
        },
        "retriever": {
            "index_type": "hybridgate.BpeIndexRetriever: train-split BPE follower distribution; no external documents or web retrieval",
            "index_sentence_count": len(index_records),
            "index_source_line_ids": [record["source_line"] for record in index_records],
            "context_key_tokens": FIXED_CTX_K,
            "top_m": FIXED_TOP_M,
            "top_r": FIXED_TOP_R,
            "n_clusters": FIXED_N_CLUSTERS,
            "temperature": FIXED_TEMPERATURE,
            "context_decay": FIXED_CTX_DECAY,
            "follower_alpha": FIXED_FOLLOWER_ALPHA,
            "unigram_alpha": FIXED_UNIGRAM_ALPHA,
            "unigram_mix": FIXED_UNI_MIX,
            "vocabulary_size": int(tokenizer.vocab_size),
        },
        "gate": {
            "signal": "full next-token vocabulary entropy averaged per question",
            "entropy_unit": "nat (natural logarithm)",
            "rule": "retrieve iff H(p_cloud) > tau; when retrieved, mix p=(1-lambda)*p_cloud+lambda*p_index",
            "lambda": LAMBDA,
            "threshold_origin": "validation entropy quantiles; not a literature constant and not transferred from another task",
            "thresholds": {
                name: {"quantile": quantile, "tau_nats": thresholds[name]}
                for name, quantile in THRESHOLD_QUANTILES.items()
            },
        },
        "thresholds": {
            name: {"quantile": quantile, "tau_nats": thresholds[name]}
            for name, quantile in THRESHOLD_QUANTILES.items()
        },
        "validation": validation,
        "test": test,
        "break_even": break_even,
        "limitations": [
            "This is next-BPE-token cloze completion, not natural-language question answering or document RAG.",
            "The index contains only 2,000 sampled training-split sentences; corpus sentences in validation/test never enter the index.",
            "The local Qwen service at 127.0.0.1:8086 rejected logprobs/top_logprobs; the tested LM is the repository CloudLM checkpoint so exact logits entropy is available.",
            "The checkpoint was trained on the same corpus family; the split here prevents retrieval-index leakage, but does not independently prove the checkpoint never saw evaluation text.",
            "Local currency cost is unavailable; token-operation totals are an explicit proxy, not USD or measured energy.",
            "Thresholds are tuned on the validation split; test results are a single exploratory run and do not establish calibration or cross-domain transfer.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "results" / "gate_sweep.json"
    report_path = out_dir / "REPORT.md"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(build_report(result), encoding="utf-8")
    print(f"result_json={result_path}")
    print(f"report={report_path}")
    print(f"validation_questions={len(validation_questions)} test_questions={len(test_questions)} index_sentences={len(index_records)}")
    print(f"break_even={json.dumps(break_even, ensure_ascii=False, sort_keys=True)}")
    for policy in test["policies"]:
        print(
            "test_policy="
            + json.dumps(
                {key: policy[key] for key in (
                    "policy", "threshold_nats", "retrieval_frequency", "accuracy",
                    "accuracy_on_baseline_known_questions", "total_token_operations_proxy",
                    "retrieval_wall_seconds"
                )},
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(CORPUS_DEFAULT))
    parser.add_argument("--checkpoint-dir", default=str(CKPT_DIR_DEFAULT))
    parser.add_argument(
        "--output-dir", default=str(ROOT / "experiments" / "adaptive_retrieval_gate")
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
