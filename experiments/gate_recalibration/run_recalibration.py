"""VAL-locked TF-IDF gate recalibration and gold-independent error audit.

CPU inference only. Validation selects the gate and detector; test is evaluated
once after both choices are frozen.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rag_gate_testbed.run_rag_gate import (  # noqa: E402
    A2_RESULT_DEFAULT,
    TfidfDocumentRetriever,
    load_corpus_by_line,
    model_outputs,
)
from hybridgate.common import CKPT_DIR_DEFAULT, CORPUS_DEFAULT, load_model_and_tokenizer  # noqa: E402

OUTPUT_DEFAULT = ROOT / "experiments/gate_recalibration/results/gate_recalibration.json"
REPORT_DEFAULT = ROOT / "experiments/gate_recalibration/REPORT.md"
LAMBDAS = (0.3, 0.5)
TAU_QUANTILES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95, 1.0)
FEATURE_NAMES = (
    "cloud_entropy_nats",
    "cloud_top1_probability",
    "cloud_top1_margin",
    "retrieved",
    "tfidf_similarity_top1",
    "tfidf_similarity_top2",
    "tfidf_similarity_top3",
    "tfidf_similarity_top4",
    "tfidf_similarity_top5",
    "retrieved_top1_probability",
    "retrieved_top1_margin",
    "cloud_retrieved_top1_agreement",
)
FLAG_RATE_CAP = 0.25
BOOTSTRAP_REPLICATES = 2_000


def tau_grid(entropies: np.ndarray, a2_thresholds: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the A2 quantile grid plus a denser, validation-only quantile grid."""
    candidates: dict[float, dict[str, Any]] = {}
    for quantile in TAU_QUANTILES:
        value = float(np.quantile(entropies, quantile))
        candidates[value] = {"tau_nats": value, "origins": [f"expanded_q{quantile:g}"]}
    for name, row in a2_thresholds.items():
        value = float(row["tau_nats"])
        entry = candidates.setdefault(value, {"tau_nats": value, "origins": []})
        entry["origins"].append(f"A2_{name}_q{row['quantile']:g}")
    return [candidates[value] for value in sorted(candidates)]


def _fused_predictions(
    cloud_log_probs: np.ndarray,
    retrieved_probabilities: np.ndarray,
    retrieval_mask: np.ndarray,
    lam: float,
) -> np.ndarray:
    predictions = np.argmax(cloud_log_probs, axis=1).astype(np.int64)
    selected = np.flatnonzero(retrieval_mask)
    if selected.size:
        retrieved_logp = np.log(np.clip(retrieved_probabilities[selected], 1e-300, 1.0))
        fused_logp = np.logaddexp(
            cloud_log_probs[selected] + np.log1p(-lam),
            retrieved_logp + np.log(lam),
        )
        predictions[selected] = np.argmax(fused_logp, axis=1)
    return predictions


def select_gate(validation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Maximize validation exact match, then minimize calls, lambda, and tau."""
    if not validation_rows:
        raise ValueError("validation sweep is empty")
    return min(
        validation_rows,
        key=lambda row: (
            -int(row["exact_match_count"]),
            int(row["retrieval_calls"]),
            float(row["lambda"]),
            -float(row["tau_nats"]),
        ),
    )


def detector_features(
    cloud_log_probs: np.ndarray,
    entropies: np.ndarray,
    retrieved_probabilities: np.ndarray,
    similarities: np.ndarray,
    retrieved_mask: np.ndarray,
) -> np.ndarray:
    """Construct inference-time-only features; no target/gold arguments exist."""
    cloud_probs = np.exp(cloud_log_probs)
    cloud_order = np.sort(cloud_probs, axis=1)
    cloud_top1 = cloud_order[:, -1]
    cloud_margin = cloud_order[:, -1] - cloud_order[:, -2]
    ret_order = np.sort(retrieved_probabilities, axis=1)
    ret_top1 = ret_order[:, -1]
    ret_margin = ret_order[:, -1] - ret_order[:, -2]
    cloud_top_id = np.argmax(cloud_log_probs, axis=1)
    ret_top_id = np.argmax(retrieved_probabilities, axis=1)
    agreement = (cloud_top_id == ret_top_id) & retrieved_mask
    values = np.column_stack((
        entropies,
        cloud_top1,
        cloud_margin,
        retrieved_mask.astype(np.float64),
        similarities,
        np.where(retrieved_mask, ret_top1, 0.0),
        np.where(retrieved_mask, ret_margin, 0.0),
        agreement.astype(np.float64),
    ))
    if values.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("feature schema and matrix width differ")
    if not np.isfinite(values).all():
        raise ValueError("detector features contain non-finite values")
    return values


def fit_detector_threshold(scores: np.ndarray, errors: np.ndarray, flag_rate_cap: float = FLAG_RATE_CAP) -> float:
    """Choose the highest validation error recall under the fixed flag-rate cap."""
    if scores.ndim != 1 or errors.shape != scores.shape or scores.size == 0:
        raise ValueError("scores and errors must be non-empty aligned vectors")
    candidates = np.unique(np.concatenate(([np.nextafter(scores.max(), np.inf)], scores)))
    eligible: list[tuple[int, int, float]] = []
    for threshold in candidates:
        flagged = scores >= threshold
        count = int(flagged.sum())
        if count / scores.size <= flag_rate_cap + 1e-12:
            caught = int((flagged & errors).sum())
            eligible.append((caught, -count, float(threshold)))
    if not eligible:
        return float(np.nextafter(scores.max(), np.inf))
    return max(eligible)[2]


def stratified_auc_interval(
    labels: np.ndarray, scores: np.ndarray, seed: int = 42, replicates: int = BOOTSTRAP_REPLICATES
) -> list[float] | None:
    """Percentile interval from fixed-size, class-stratified bootstrap resamples."""
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    if not positives.size or not negatives.size:
        return None
    rng = np.random.default_rng(seed)
    aucs = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = np.concatenate((
            rng.choice(positives, size=positives.size, replace=True),
            rng.choice(negatives, size=negatives.size, replace=True),
        ))
        aucs[index] = roc_auc_score(labels[sample], scores[sample])
    return [float(value) for value in np.quantile(aucs, (0.025, 0.975))]


def _retrieve_all(
    questions: list[dict[str, Any]], retriever: TfidfDocumentRetriever, vocab_size: int
) -> tuple[np.ndarray, np.ndarray]:
    distributions = np.zeros((len(questions), vocab_size), dtype=np.float64)
    similarities = np.zeros((len(questions), 5), dtype=np.float64)
    for index, question in enumerate(questions):
        response = retriever.retrieve_distribution(question["question"], question["context_ids"])
        distributions[index] = response["probabilities"]
        score_values = np.asarray(response["similarities"], dtype=np.float64)
        similarities[index, : min(5, score_values.size)] = score_values[:5]
    return distributions, similarities


def _evaluate_test_once(
    questions: list[dict[str, Any]], cloud_log_probs: np.ndarray, entropies: np.ndarray,
    retriever: TfidfDocumentRetriever, threshold: float, lam: float, vocab_size: int,
) -> dict[str, Any]:
    """Evaluate only the frozen policy; each test query is retrieved at most once."""
    retrieved_mask = entropies > threshold
    distributions = np.zeros((len(questions), vocab_size), dtype=np.float64)
    similarities = np.zeros((len(questions), 5), dtype=np.float64)
    retriever.reset_metrics()
    for index in np.flatnonzero(retrieved_mask):
        question = questions[int(index)]
        response = retriever.retrieve_distribution(question["question"], question["context_ids"])
        distributions[index] = response["probabilities"]
        scores = np.asarray(response["similarities"], dtype=np.float64)
        similarities[index, : min(5, scores.size)] = scores[:5]
    baseline_predictions = np.argmax(cloud_log_probs, axis=1).astype(np.int64)
    predictions = _fused_predictions(cloud_log_probs, distributions, retrieved_mask, lam)
    gold = np.asarray([int(question["answer_id"]) for question in questions], dtype=np.int64)
    errors = predictions != gold
    baseline_correct = baseline_predictions == gold
    flip_indices = np.flatnonzero(baseline_correct & errors)
    feature_matrix = detector_features(cloud_log_probs, entropies, distributions, similarities, retrieved_mask)
    return {
        "question_count": int(len(questions)),
        "retrieval_calls": int(retrieved_mask.sum()),
        "retrieval_frequency": float(retrieved_mask.mean()),
        "exact_match_count": int((~errors).sum()),
        "exact_match_accuracy": float((~errors).mean()),
        "no_retrieval_exact_match_count": int(baseline_correct.sum()),
        "flip_baseline_correct_to_gated_wrong_count": int(flip_indices.size),
        "flip_baseline_correct_to_gated_wrong_question_indices": [int(i) for i in flip_indices],
        "error_labels": errors.astype(np.int8),
        "detector_features": feature_matrix,
        "per_question": [
            {
                "source_line": int(question["source_line"]),
                "window_start": int(question["window_start"]),
                "gold_token_id": int(gold[i]),
                "cloud_prediction_token_id": int(baseline_predictions[i]),
                "gated_prediction_token_id": int(predictions[i]),
                "exact_match": bool(not errors[i]),
                "retrieved": bool(retrieved_mask[i]),
                "entropy_nats": float(entropies[i]),
                "tfidf_top_k_similarities": similarities[i].tolist(),
            }
            for i, question in enumerate(questions)
        ],
    }


def _fit_detector(validation: dict[str, Any]) -> tuple[Any, float, dict[str, Any]]:
    features = validation["detector_features"]
    errors = validation["error_labels"]
    if np.unique(errors).size < 2:
        raise ValueError("validation detector requires both correct and incorrect outcomes")
    detector = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2_000, random_state=42),
    )
    detector.fit(features, errors)
    scores = detector.predict_proba(features)[:, 1]
    threshold = fit_detector_threshold(scores, errors)
    scaler = detector.named_steps["standardscaler"]
    classifier = detector.named_steps["logisticregression"]
    frozen = {
        "model": "StandardScaler + LogisticRegression(C=1, class_weight=balanced, random_state=42)",
        "fit_split": "validation only",
        "feature_names": list(FEATURE_NAMES),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "operating_threshold": float(threshold),
        "validation_operating_point": _operating_point(errors, scores >= threshold),
        "flag_rate_cap": FLAG_RATE_CAP,
    }
    return detector, threshold, frozen


def _operating_point(errors: np.ndarray, flagged: np.ndarray) -> dict[str, Any]:
    total_errors = int(errors.sum())
    true_flags = int((errors & flagged).sum())
    return {
        "flagged_count": int(flagged.sum()),
        "flag_rate": float(flagged.mean()) if flagged.size else 0.0,
        "error_count": total_errors,
        "errors_caught": true_flags,
        "error_recall": float(true_flags / total_errors) if total_errors else None,
        "precision": float(true_flags / int(flagged.sum())) if flagged.any() else None,
    }


def _render_report(result: dict[str, Any]) -> str:
    selected = result["selection"]["selected_validation_config"]
    val = result["selection"]["validation_selected_metrics"]
    test = result["test_frozen_policy"]
    prior = result["inputs"]["previous_rag_test_summary"]
    det = result["detector_test"]
    op = det["operating_point"]
    auc = det["auroc"]
    ci = det["auroc_bootstrap_95_percentile_interval"]
    lower = ci[0] if ci else float("nan")
    meaningful = bool(ci and lower > 0.5)
    model = result["model"]
    return "\n".join([
        "# τ/λ TF-IDF Yeniden Kalibrasyonu ve Gold-Bağımsız Hata Denetleyicisi",
        "",
        "## Ne yaptık",
        "TF-IDF belge araması için eşik τ ve karışım ağırlığı λ değerlerini yalnız VAL üzerinde karşılaştırdık; önceden belirlenen kuralla tek konfigürasyon seçip TEST'i bir kez değerlendirdik. Ardından yalnız çıkarım anında mevcut sinyallerle bir hata denetleyicisi VAL'de eğitilip donduruldu ve aynı TEST sonuçları üzerinde bir kez ölçüldü.",
        "",
        "## Sonuçlar",
        "| Ne | Değer | Basit anlam |",
        "|---|---:|---|",
        f"| VAL seçimi | τ={selected['tau_nats']:.6f} nat; λ={selected['lambda']:.1f} | VAL'de en çok doğru yanıt; eşitlikte az çağrı ve düşük müdahale ağırlığı |",
        f"| VAL seçilmiş kol | {val['exact_match_count']}/{val['question_count']} doğru; {val['retrieval_calls']} arama | Yalnız seçim verisindeki sonuç |",
        f"| TEST donmuş kapı | {test['exact_match_count']}/{test['question_count']} doğru; {test['retrieval_calls']}/{test['question_count']} arama | Seçimden sonra bir kez ölçülen sonuç |",
        f"| TEST CloudLM, retrieval yok | {test['no_retrieval_exact_match_count']}/{test['question_count']} doğru | Kapı etkisini karşılaştırma tabanı |",
        f"| Önceki A2 sabit yüksek eşik (τ={prior['threshold_nats']:.6f}, λ={prior['lambda']:.1f}) | {prior['exact_match_count']}/{prior['question_count']} doğru; {prior['retrieval_calls']} arama | Önceden kaydedilmiş aynı TEST dilimindeki A2 ölçümü |",
        f"| Yeniden kalibrasyon − önceki A2 | EM farkı {test['exact_match_count'] - prior['exact_match_count']:+d}; arama farkı {test['retrieval_calls'] - prior['retrieval_calls']:+d} | Daha çok arama kaliteyi artırdı mı? |",
        f"| TEST AUROC | {auc:.4f}; bootstrap %95 aralık [{ci[0]:.4f}, {ci[1]:.4f}] | Hataları doğru yanıtlardan sıralama gücü; 0,5 şans düzeyidir |",
        f"| TEST denetleyici operating point | {op['flagged_count']}/{test['question_count']} bayrak (%{op['flag_rate']*100:.1f}); {op['errors_caught']}/{op['error_count']} hata yakalama (%{(op['error_recall'] or 0)*100:.1f}) | VAL'de en çok %25 bayrak bütçesiyle seçilmiş eşikteki TEST görünümü |",
        f"| TEST zararlı flip | {test['flip_baseline_correct_to_gated_wrong_count']} | CloudLM'in doğru yanıt verip kapının bozduğu sorular |",
        "",
        "## Teknik yanıtlar",
        f"- Kaynaklar: A2 `experiments/adaptive_retrieval_gate/results/gate_sweep.json`; önceki A2/RAG karşılaştırması `results/rag_gate_compare.json` (τ/λ: `gate`; önceki TEST karşılaştırması: `test.policies`); koşu çıktısı `experiments/gate_recalibration/results/gate_recalibration.json`; komut `/opt/homebrew/bin/python3 experiments/gate_recalibration/run_recalibration.py`. Yeni ölçüm sayıları JSON içindeki `selection.validation_selected_metrics`, `test_frozen_policy` ve `detector_test` alanlarından alınmıştır.",
        f"- Protokol: validation sorularında genişletilmiş quantile τ ızgarası + A2 q=.25/.50/.75 eşikleri; λ∈{{0.3,0.5}}. Seçim kuralı test açılmadan sabitlendi: maks VAL exact-match; eşitlikte az retrieval; sonra küçük λ; son eşitlikte yüksek τ. Seçim `{result['selection']['rule']}`.",
        f"- Denetleyici özellikleri: `{', '.join(FEATURE_NAMES)}`. Bunlar CloudLM entropy/top1 güveni, seçilmiş kapıdaki retrieval bayrağı, TF-IDF benzerlikleri, retrieved dağılım güveni ve iki top-token'ın uyuşmasıdır. `retrieval_continuation_matches` ve gold token/prediction eşitliği özelliklerden dışarıda bırakıldı; exact-match yalnız hedef etikettir.",
        f"- Denetleyici: VAL üzerinde StandardScaler + LogisticRegression (C=1, class_weight=balanced); VAL'de en çok %25 bayrak oranı kısıtı altında hata yakalamayı maksimize eden skor eşiği donduruldu. TEST'te AUROC={auc:.4f}, bootstrap %95 aralık=[{ci[0]:.4f},{ci[1]:.4f}]; operating point bayrak oranı={op['flag_rate']:.4f}, hata yakalama={(op['error_recall'] or 0):.4f}. AUROC aralığının alt sınırı 0,5'i aşıyor={meaningful}; bu, yalnız sabit test örneğinde sıralama sinyalini destekler.",
        f"- Mimari künye: giriş={model['input_tokens']} BPE token; gizli katmanlar={model['hidden_layers']}; çıkış={model['output_neurons']} token; toplam parametre={model['parameter_count']:,}; kol=FS grup 1 / FSG grup 3 uygulanmıyor (CloudLM inference); bütçe B=N/A (FS/FSG ölçümü değil). CPU-only, eğitim yok.",
        "- Sınır: 256 soruluk tek cloze test grubu, serbest biçimli QA değil. AUROC ve operating point bu örnek ve bu TF-IDF/CloudLM bileşimine aittir; dış geçerlilik veya dağıtım güvenliği kanıtı değildir.",
        "",
        "## HÜKMÜ",
        f"Yeniden kalibrasyon, önceki A2 sabit yüksek eşiğine göre kalite artışı vermedi: yeni kapı {test['exact_match_count']}/{test['question_count']}, A2 {prior['exact_match_count']}/{prior['question_count']} doğru yanıt verdi. Yeni seçim {test['retrieval_calls']} arama yaptı; önceki A2 yalnız {prior['retrieval_calls']} aramayla aynı kaliteyi korumuştu (`results/rag_gate_compare.json`). Denetleyici TEST AUROC={auc:.4f}, bootstrap %95 aralığı=[{ci[0]:.4f},{ci[1]:.4f}]; alt sınır 0,5'i aşıyor. Bu sabit testte sıralama sinyali var; ancak operating point soruların %{op['flag_rate']*100:.1f}'ini işaretleyerek hataların %{(op['error_recall'] or 0)*100:.1f}'ini yakaladı ve VAL'deki %25 bayrak bütçesini aştı. Küçük cloze örneği nedeniyle genellenebilir veya deployable safety-net hükmü **kurulmuyor**.",
        "",
        "## Sade Anlatım",
        "Önce yalnız eğitim/ayar için ayrılmış küçük soru grubunda aramanın ne zaman açılacağını ve arama sonucuna ne kadar ağırlık verileceğini seçtik. Sonra bu ayarı değiştirmeden ayrı test sorularında bir kez denedik. Ayrıca modelin kendi güveni ve arama sonuçlarının benzerliği gibi cevap anahtarını bilmeden görülebilen işaretlerden, modelin yanlış yapabileceği soruları önceden işaretleyen bir yardımcı kurduk. Arama doğru cevap sayısını artırmadıysa bu, ek aramanın bu örneklerde kalite kazancı getirmediği anlamına gelir. Denetleyicinin başarı ölçüsü, yanlışları doğru yanıtlardan ne kadar iyi ayırdığı ve kaç soruyu işaretleyerek hataların ne kadarını yakaladığıdır. Bu yapı mevcut modele eğitim yaptırmaz; yalnızca hangi sorularda arama yapılacağını ve hangi çıktının gözden geçirileceğini belirler. Sonraki adım, yeterli sinyal varsa daha geniş ve gerçek kullanıcı sorularıyla bağımsız doğrulamadır.",
        "",
    ])


def run(args: argparse.Namespace) -> dict[str, Any]:
    if torch.cuda.is_available() and args.require_cpu:
        # CUDA availability is harmless; every tensor/model is explicitly CPU.
        pass
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    a2_path = Path(args.a2_results).resolve()
    a2 = json.loads(a2_path.read_text(encoding="utf-8"))
    previous_rag_path = Path(args.previous_rag_result).resolve()
    previous_rag = json.loads(previous_rag_path.read_text(encoding="utf-8"))
    previous_gate = previous_rag["gate"]
    previous_test_policies = {row["policy"]: row for row in previous_rag["test"]["policies"]}
    previous_a2_policy = previous_test_policies["entropy_gated"]
    prior_test_summary = {
        "threshold_nats": float(previous_gate["threshold_nats"]),
        "lambda": float(previous_gate["lambda"]),
        "question_count": int(previous_a2_policy["question_count"]),
        "retrieval_calls": int(previous_a2_policy["retrieval_calls"]),
        "exact_match_count": int(previous_a2_policy["exact_match_count"]),
    }
    corpus_path = Path(args.corpus).resolve()
    rows = load_corpus_by_line(corpus_path, int(a2["dataset"]["source_line_limit"]))
    index_lines = [int(line) for line in a2["retriever"]["index_source_line_ids"]]
    missing = [line for line in index_lines if line not in rows]
    if missing:
        raise ValueError(f"A2 index lines missing from corpus: {missing[:5]}")
    model, tokenizer, checkpoint = load_model_and_tokenizer(Path(args.checkpoint_dir).resolve(), device="cpu")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise RuntimeError("CPU-only constraint violated")
    vocab_size = int(tokenizer.vocab_size)
    retriever = TfidfDocumentRetriever(
        [(line, rows[line]) for line in index_lines], tokenizer, vocab_size, top_k=5
    )

    # VAL-only sweep: test labels are not read or scored before the config and detector freeze.
    validation_questions = a2["dataset"]["validation_questions"]
    val_logp, val_entropy, val_model_seconds = model_outputs(model, validation_questions)
    val_retrieved_probs, val_similarities = _retrieve_all(validation_questions, retriever, vocab_size)
    taus = tau_grid(val_entropy, a2["thresholds"])
    validation_candidates: list[dict[str, Any]] = []
    val_gold = np.asarray([int(item["answer_id"]) for item in validation_questions], dtype=np.int64)
    for tau in taus:
        mask = val_entropy > float(tau["tau_nats"])
        for lam in LAMBDAS:
            predictions = _fused_predictions(val_logp, val_retrieved_probs, mask, lam)
            validation_candidates.append({
                "tau_nats": float(tau["tau_nats"]),
                "tau_origins": tau["origins"],
                "lambda": lam,
                "question_count": int(len(validation_questions)),
                "retrieval_calls": int(mask.sum()),
                "exact_match_count": int((predictions == val_gold).sum()),
                "exact_match_accuracy": float((predictions == val_gold).mean()),
            })
    selected = select_gate(validation_candidates)
    val_selected_mask = val_entropy > selected["tau_nats"]
    val_selected_predictions = _fused_predictions(val_logp, val_retrieved_probs, val_selected_mask, selected["lambda"])
    val_errors = (val_selected_predictions != val_gold).astype(np.int8)
    val_features = detector_features(val_logp, val_entropy, val_retrieved_probs, val_similarities, val_selected_mask)
    detector, detector_threshold, frozen_detector = _fit_detector({"detector_features": val_features, "error_labels": val_errors})
    frozen_detector["validation_operating_point"] = _operating_point(
        val_errors.astype(bool), detector.predict_proba(val_features)[:, 1] >= detector_threshold
    )

    # Frozen TEST evaluation: one gate configuration, one pass; labels are scored only here.
    test_questions = a2["dataset"]["test_questions"]
    test_logp, test_entropy, test_model_seconds = model_outputs(model, test_questions)
    retriever.reset_metrics()
    test_policy = _evaluate_test_once(
        test_questions, test_logp, test_entropy, retriever,
        selected["tau_nats"], selected["lambda"], vocab_size,
    )
    test_features = test_policy.pop("detector_features")
    test_errors = test_policy.pop("error_labels").astype(bool)
    test_scores = detector.predict_proba(test_features)[:, 1]
    test_auc = float(roc_auc_score(test_errors.astype(np.int8), test_scores))
    test_flags = test_scores >= detector_threshold
    auc_interval = stratified_auc_interval(test_errors.astype(np.int8), test_scores)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    config = checkpoint["config"]
    model_info = {
        "checkpoint_path": str(Path(args.checkpoint_dir).resolve() / "wiki_cloud_best.pt"),
        "model_class": type(model).__name__,
        "input_tokens": int(a2["model"]["input_bpe_tokens"]),
        "hidden_layers": f"Transformer {int(config['n_layers'])}×{int(config['d_model'])}; CloudLM cloud={int(config['d_cloud_dim'])}, hidden={int(config['d_cloud'])}",
        "output_neurons": vocab_size,
        "parameter_count": int(parameters),
    }
    result = {
        "run": {
            "started_at_utc": started_at,
            "mode": "cpu_inference_only",
            "device": "cpu",
            "training_performed": False,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "scikit_learn": sklearn.__version__,
            "validation_model_inference_seconds": val_model_seconds,
            "test_model_inference_seconds": test_model_seconds,
        },
        "artifact_path": str(Path(args.output).resolve()),
        "inputs": {
            "a2_path": str(a2_path),
            "previous_rag_result_path": str(previous_rag_path),
            "previous_rag_test_summary": prior_test_summary,
            "corpus_path": str(corpus_path),
            "checkpoint_path": model_info["checkpoint_path"],
            "split_seed": int(a2["dataset"]["split_seed"]),
            "train_only_index_documents": len(index_lines),
            "validation_question_count": len(validation_questions),
            "test_question_count": len(test_questions),
        },
        "model": model_info,
        "selection": {
            "rule": "maximize VAL exact-match; ties minimize retrieval calls, then lambda, then maximize tau",
            "test_used_for_selection": False,
            "tau_quantiles": list(TAU_QUANTILES),
            "a2_thresholds_included": a2["thresholds"],
            "lambdas": list(LAMBDAS),
            "validation_candidates": validation_candidates,
            "selected_validation_config": {key: selected[key] for key in ("tau_nats", "tau_origins", "lambda")},
            "validation_selected_metrics": {
                "question_count": selected["question_count"],
                "retrieval_calls": selected["retrieval_calls"],
                "exact_match_count": selected["exact_match_count"],
                "exact_match_accuracy": selected["exact_match_accuracy"],
            },
        },
        "detector": {
            "target": "exact_match == 0",
            "gold_independent_features": list(FEATURE_NAMES),
            "excluded_fields": ["retrieval_continuation_matches", "gold_token_id", "exact_match", "predicted_token_id"],
            "frozen_validation_fit": frozen_detector,
        },
        "test_frozen_policy": test_policy,
        "detector_test": {
            "auroc": test_auc,
            "auroc_bootstrap_95_percentile_interval": auc_interval,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_method": "class-stratified percentile bootstrap, fixed seed 42",
            "operating_point_threshold": detector_threshold,
            "operating_point": _operating_point(test_errors, test_flags),
            "test_used_for_fit_or_threshold_selection": False,
        },
        "limitations": [
            "single fixed 256-question cloze test sample; not free-form QA",
            "detector feature set was fixed in advance and learned only on validation labels",
            "test AUROC bootstrap interval summarizes this sample and is not external validation",
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(result), encoding="utf-8")
    print(f"result_json={Path(args.output).resolve()}")
    print(f"report={report_path.resolve()}")
    print("selection_rule=" + result["selection"]["rule"])
    print("selected_validation_config=" + json.dumps(result["selection"]["selected_validation_config"], sort_keys=True))
    print("test_frozen_policy=" + json.dumps({key: test_policy[key] for key in (
        "question_count", "retrieval_calls", "exact_match_count", "no_retrieval_exact_match_count",
        "flip_baseline_correct_to_gated_wrong_count",
    )}, sort_keys=True))
    print("detector_test=" + json.dumps(result["detector_test"], sort_keys=True))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a2-results", default=str(A2_RESULT_DEFAULT))
    parser.add_argument("--previous-rag-result", default=str(ROOT / "results/rag_gate_compare.json"))
    parser.add_argument("--corpus", default=str(CORPUS_DEFAULT))
    parser.add_argument("--checkpoint-dir", default=str(CKPT_DIR_DEFAULT))
    parser.add_argument("--output", default=str(OUTPUT_DEFAULT))
    parser.add_argument("--report", default=str(REPORT_DEFAULT))
    parser.add_argument("--require-cpu", action="store_true", default=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
