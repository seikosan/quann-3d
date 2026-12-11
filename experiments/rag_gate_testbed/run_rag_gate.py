"""CPU-only TF-IDF document retrieval test for the A2 entropy gate.

The source questions are A2's held-out 10-BPE-token cloze items. Retrieved
training-split documents contribute a next-token distribution; the fixed
CloudLM prediction is mixed with that distribution when retrieval is enabled.
This is a document-retrieval fusion test, not free-form generative QA.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hybridgate.common import CKPT_DIR_DEFAULT, CORPUS_DEFAULT, load_model_and_tokenizer

A2_RESULT_DEFAULT = ROOT / "experiments" / "adaptive_retrieval_gate" / "results" / "gate_sweep.json"
OUTPUT_DEFAULT = ROOT / "results" / "rag_gate_compare.json"
REPORT_DEFAULT = ROOT / "experiments" / "rag_gate_testbed" / "REPORT.md"
TOP_K = 5
BATCH_SIZE = 64


def load_corpus_by_line(path: Path, line_limit: int = 200_000) -> dict[int, str]:
    """Read A2-compatible corpus rows, keyed by original 1-based line number."""
    rows: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line_number > line_limit:
                break
            text = line.strip()
            if 20 <= len(text) <= 300:
                rows[line_number] = text
    return rows


class RetrievalBackend(Protocol):
    calls: int
    wall_seconds: float
    retrieved_document_tokens: int

    def reset_metrics(self) -> None: ...

    def retrieve_distribution(self, query: str, context_ids: Sequence[int]) -> dict[str, Any]: ...


class TfidfDocumentRetriever:
    """Deterministic sparse TF-IDF retrieval with a BPE continuation adapter."""

    def __init__(self, documents: Sequence[tuple[int, str]], tokenizer: Any, vocab_size: int, top_k: int = TOP_K) -> None:
        if not documents:
            raise ValueError("TF-IDF index cannot be empty")
        self.documents = list(documents)
        self.tokenizer = tokenizer
        self.vocab_size = int(vocab_size)
        self.top_k = int(top_k)
        index_started = time.perf_counter()
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.matrix = self.vectorizer.fit_transform([text for _, text in self.documents])
        self.encoded_documents = [
            [int(token) for token in tokenizer.encode(text) if 0 <= int(token) < self.vocab_size]
            for _, text in self.documents
        ]
        self.index_build_seconds = time.perf_counter() - index_started
        self.calls = 0
        self.wall_seconds = 0.0
        self.retrieved_document_tokens = 0

    def reset_metrics(self) -> None:
        self.calls = 0
        self.wall_seconds = 0.0
        self.retrieved_document_tokens = 0

    def retrieve_distribution(self, query: str, context_ids: Sequence[int]) -> dict[str, Any]:
        """Return a token distribution grounded in top-k retrieved documents."""
        started = time.perf_counter()
        query_vector = self.vectorizer.transform([query])
        scores = np.asarray((self.matrix @ query_vector.T).toarray()).ravel()
        if scores.size == 0:
            raise RuntimeError("TF-IDF index returned no document scores")
        order = np.lexsort((np.arange(scores.size), -scores))[: min(self.top_k, scores.size)]
        chosen = [(int(index), float(scores[index])) for index in order]
        suffix = [int(token) for token in context_ids[-3:]]
        evidence = np.zeros(self.vocab_size, dtype=np.float64)
        continuation_matches = 0
        retrieved_tokens = 0

        for doc_index, similarity in chosen:
            token_ids = self.encoded_documents[doc_index]
            retrieved_tokens += len(token_ids)
            weight = similarity if similarity > 0.0 else 1.0
            if len(suffix) >= 1:
                for pos in range(max(0, len(token_ids) - len(suffix))):
                    end = pos + len(suffix)
                    if token_ids[pos:end] == suffix and end < len(token_ids):
                        evidence[token_ids[end]] += weight
                        continuation_matches += 1

        evidence_source = "matched_context_continuations"
        if continuation_matches == 0:
            evidence_source = "retrieved_document_token_frequency"
            for doc_index, similarity in chosen:
                token_ids = self.encoded_documents[doc_index]
                if token_ids:
                    counts = np.bincount(token_ids, minlength=self.vocab_size)
                    evidence += (similarity if similarity > 0.0 else 1.0) * counts

        evidence += 1e-12
        probs = evidence / evidence.sum()
        elapsed = time.perf_counter() - started
        self.calls += 1
        self.wall_seconds += elapsed
        self.retrieved_document_tokens += retrieved_tokens
        return {
            "probabilities": probs,
            "source_lines": [self.documents[index][0] for index, _ in chosen],
            "similarities": [similarity for _, similarity in chosen],
            "evidence_source": evidence_source,
            "continuation_matches": continuation_matches,
            "retrieved_document_tokens": retrieved_tokens,
        }


def model_outputs(model: torch.nn.Module, questions: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, float]:
    log_probs: list[np.ndarray] = []
    entropies: list[np.ndarray] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(questions), BATCH_SIZE):
            batch = questions[start : start + BATCH_SIZE]
            tokens = torch.tensor([item["context_ids"] for item in batch], dtype=torch.long, device="cpu")
            output = model(tokens)
            logits = output[0] if isinstance(output, tuple) else output
            if logits.ndim != 2:
                raise ValueError(f"Expected (batch, vocab) logits; received {tuple(logits.shape)}")
            logp = torch.log_softmax(logits, dim=-1)
            log_probs.append(logp.cpu().numpy())
            entropies.append((-(logp.exp() * logp).sum(dim=-1)).cpu().numpy())
    return np.concatenate(log_probs), np.concatenate(entropies), time.perf_counter() - started


def evaluate_policy(
    name: str,
    questions: list[dict[str, Any]],
    cloud_log_probs: np.ndarray,
    entropies: np.ndarray,
    retriever: RetrievalBackend,
    threshold_nats: float,
    lam: float,
    shared_model_seconds: float,
    shared_setup_seconds: float = 0.0,
) -> dict[str, Any]:
    if name == "always_retrieve":
        retrieval_mask = np.ones(len(questions), dtype=bool)
    elif name == "entropy_gated":
        retrieval_mask = entropies > threshold_nats
    elif name == "no_retrieval":
        retrieval_mask = np.zeros(len(questions), dtype=bool)
    else:
        raise ValueError(f"Unsupported policy: {name}")

    retriever.reset_metrics()
    predictions: list[int] = []
    details: list[dict[str, Any]] = []
    for index, question in enumerate(questions):
        current_logp = cloud_log_probs[index]
        retrieved: dict[str, Any] | None = None
        if retrieval_mask[index]:
            retrieved = retriever.retrieve_distribution(question["question"], question["context_ids"])
            index_logp = np.log(np.clip(retrieved["probabilities"], 1e-300, 1.0))
            current_logp = np.logaddexp(
                current_logp + np.log1p(-lam),
                index_logp + np.log(lam),
            )
        prediction = int(np.argmax(current_logp))
        gold = int(question["answer_id"])
        predictions.append(prediction)
        details.append({
            "source_line": int(question["source_line"]),
            "window_start": int(question["window_start"]),
            "gold_token_id": gold,
            "predicted_token_id": prediction,
            "exact_match": prediction == gold,
            "entropy_nats": float(entropies[index]),
            "retrieved": bool(retrieval_mask[index]),
            "retrieved_source_lines": retrieved["source_lines"] if retrieved else [],
            "retrieved_similarity_scores": retrieved["similarities"] if retrieved else [],
            "retrieval_evidence_source": retrieved["evidence_source"] if retrieved else None,
            "retrieval_continuation_matches": retrieved["continuation_matches"] if retrieved else 0,
            "retrieved_document_tokens": retrieved["retrieved_document_tokens"] if retrieved else 0,
        })

    gold_ids = np.asarray([item["answer_id"] for item in questions], dtype=np.int64)
    pred_ids = np.asarray(predictions, dtype=np.int64)
    correct = pred_ids == gold_ids
    count = len(questions)
    calls = int(retrieval_mask.sum())
    lm_input_tokens = sum(len(item["context_ids"]) for item in questions)
    lm_generated_tokens = count
    retrieval_query_tokens = sum(len(questions[i]["context_ids"]) for i in range(count) if retrieval_mask[i])
    total_pipeline_seconds = shared_model_seconds + retriever.wall_seconds
    return {
        "policy": name,
        "threshold_nats": threshold_nats if name == "entropy_gated" else None,
        "retrieval_rule": "retrieve every question" if name == "always_retrieve" else "retrieve iff CloudLM full-vocabulary next-token entropy > A2 tau" if name == "entropy_gated" else "no retrieval; diagnostic baseline",
        "question_count": count,
        "retrieval_calls": calls,
        "retrieval_frequency": calls / count if count else 0.0,
        "exact_match_count": int(correct.sum()),
        "exact_match_accuracy": float(correct.mean()) if count else 0.0,
        "model_forward_examples": count,
        "shared_model_inference_wall_seconds": shared_model_seconds,
        "retrieval_wall_seconds": retriever.wall_seconds,
        "estimated_serial_pipeline_seconds": total_pipeline_seconds,
        "estimated_total_cpu_seconds_including_setup": shared_setup_seconds + total_pipeline_seconds,
        "shared_setup_seconds": shared_setup_seconds,
        "estimated_mean_pipeline_seconds_per_question": total_pipeline_seconds / count if count else 0.0,
        "lm_input_tokens": lm_input_tokens,
        "lm_generated_tokens": lm_generated_tokens,
        "retrieval_query_tokens": retrieval_query_tokens,
        "retrieved_document_tokens": retriever.retrieved_document_tokens,
        "token_operations_proxy": lm_input_tokens + lm_generated_tokens + retriever.retrieved_document_tokens,
        "monetary_cost_usd": None,
        "per_question": details,
    }


def evaluate_split(
    split_name: str,
    questions: list[dict[str, Any]],
    model: torch.nn.Module,
    retriever: RetrievalBackend,
    threshold_nats: float,
    lam: float,
    shared_setup_seconds: float = 0.0,
) -> dict[str, Any]:
    cloud_log_probs, entropies, model_seconds = model_outputs(model, questions)
    policies = [
        evaluate_policy(name, questions, cloud_log_probs, entropies, retriever, threshold_nats, lam, model_seconds, shared_setup_seconds)
        for name in ("no_retrieval", "always_retrieve", "entropy_gated")
    ]
    policy_map = {policy["policy"]: policy for policy in policies}
    baseline = policy_map["no_retrieval"]
    gated = policy_map["entropy_gated"]
    baseline_correct = [row["exact_match"] for row in baseline["per_question"]]
    gated_correct = [row["exact_match"] for row in gated["per_question"]]
    known_indices = [index for index, value in enumerate(baseline_correct) if value]
    preserved = sum(gated_correct[index] for index in known_indices)
    break_even = (
        gated["exact_match_accuracy"] >= baseline["exact_match_accuracy"]
        and bool(known_indices)
        and preserved == len(known_indices)
    )
    return {
        "split": split_name,
        "question_count": len(questions),
        "policies": policies,
        "break_even_vs_no_retrieval": {
            "criterion": "gated exact-match is not below no-retrieval AND every no-retrieval-correct answer remains correct",
            "baseline_correct_count": len(known_indices),
            "baseline_correct_preserved": preserved,
            "all_baseline_correct_answers_preserved": bool(known_indices) and preserved == len(known_indices),
            "gated_accuracy_not_below_baseline": gated["exact_match_accuracy"] >= baseline["exact_match_accuracy"],
            "passed": bool(break_even),
            "retrieval_call_reduction_vs_always": 1.0 - gated["retrieval_frequency"],
        },
    }


def render_report(result: dict[str, Any]) -> str:
    test = {item["policy"]: item for item in result["test"]["policies"]}
    be = result["test"]["break_even_vs_no_retrieval"]
    rows = []
    for name, label in (("always_retrieve", "Her soruda retrieval"), ("entropy_gated", "Entropi kapılı")):
        item = test[name]
        rows.append(
            f"| {label} | {item['retrieval_calls']}/{item['question_count']} ({item['retrieval_frequency']:.3f}) | "
            f"{item['estimated_serial_pipeline_seconds']:.6f} s | "
            f"{item['exact_match_count']}/{item['question_count']} ({item['exact_match_accuracy']:.3f}) | "
            f"{item['token_operations_proxy']} token işlemi proxy; toplam {item['estimated_total_cpu_seconds_including_setup']:.6f} CPU s; USD ölçülmedi |"
        )
    model = result["model"]
    return "\n".join([
        "# Mini TF-IDF RAG ve A2 entropi kapısı",
        f"Koşu UTC: {result['run']['started_at_utc']}. CPU inference-only; eğitim yapılmadı.",
        f"Sayısal ölçümlerin kaynağı: `{result['artifact_path']}`; çalıştırma komutu: `PATH=/opt/homebrew/opt/python@3.14/bin:$PATH python3 experiments/rag_gate_testbed/run_rag_gate.py`.",
        "",
        "## Ne yaptık",
        "A2'nin aynı held-out cloze sorularında, eğitim bölümünden alınmış yerel cümleleri TF-IDF ile arayan küçük bir retrieval kolunu CloudLM'in sıradaki BPE tahminiyle birleştirdik. Her-soruda retrieval ve A2'nin sabit yüksek entropi eşiğiyle retrieval'i, aynı sorular/model/indeks üzerinde ölçtük.",
        "",
        "## Sonuçlar",
        "| Kol | Retrieval sıklığı | Süre (model + retrieval, s) | Kalite (exact match) | Maliyet |",
        "|---|---:|---:|---:|---|",
        *rows,
        "",
        f"Saf CloudLM referansı: {test['no_retrieval']['exact_match_count']}/{test['no_retrieval']['question_count']} ({test['no_retrieval']['exact_match_accuracy']:.3f}) exact match. Sıkı başa-baş ölçütü: {be['baseline_correct_preserved']}/{be['baseline_correct_count']} baseline-doğru yanıt korundu; toplam doğruluk baseline'dan düşük değil = {be['gated_accuracy_not_below_baseline']}; geçti = {be['passed']}. Kapılı kol her-soruda retrieval'e göre çağrı azaltımı = {be['retrieval_call_reduction_vs_always']:.3f}.",
        f"Ortak hazırlık/indeks kurulum süresi: {result['setup']['wall_seconds']:.6f} s; iki politika için de aynıdır ve bağımsız sistem kurulum maliyeti olarak ilgili kol toplamına eklenmiştir (kollar arasında toplanmaz).",
        "",
        "Kalite ölçütü exact match seçildi: her soru tek bir beklenen BPE tokenına sahiptir; bu nedenle deterministik ve LLM-judge gerektirmeyen ölçüttür. Maliyet sütununda hesaplama proxy'si gösterilir. Yerel para/enerji fiyatı yok, USD maliyeti ölçülmedi.",
        "",
        "## Teknik yanıtlar",
        f"- Soru kaynağı: `{result['dataset']['a2_result_path']}`; validation/test soru metinleri ve gold tokenlar A2 JSON'undan aynen alındı. Test soruları belge dizinine konmadı.",
        f"- Corpus/retriever: `{result['dataset']['corpus_path']}`; 80/10/10 seed={result['dataset']['split_seed']} bölmesinin yalnız train tarafında bulunan A2 ile aynı {result['retriever']['document_count']} satır indeksi; sklearn TF-IDF unigram+bigrams, top-k={result['retriever']['top_k']}. Retrieval çıktısındaki token frekansı, eşleşen 3-token devamları varsa onların ağırlıklı sayımıdır; aksi halde getirilen doküman token frekansıdır.",
        f"- Kapı: `H=-Σp ln p` nat, tam vocab next-token CloudLM dağılımı; A2'nin VAL seçimi `tau={result['gate']['threshold_nats']:.15f}` nat, retrieval iff `H > tau`; harmanlama λ={result['gate']['lambda']}. Eşik yeni göreve göre ayarlanmadı.",
        f"- Aynı model: `{model['checkpoint_path']}`; `{model['model_class']}`, CPU; vocab={model['vocab_size']}, parametre={model['parameter_count']:,}. Mimari künye: giriş={model['input_tokens']} BPE token; gizli katmanlar={model['hidden_layers']}; çıkış={model['output_neurons']} token; toplam parametre={model['parameter_count']:,}; kol: FS grup 1 / FSG grup 3 uygulanmıyor (bu CloudLM kıyası QUANN FS/FSG eğitimi değil); B: N/A (FS/FSG ölçüm bütçesi yok).",
        f"- Maliyet: süre, politika başına ortak hazırlık/indeks kurulum süresi + aynı CPU model ileri geçiş zamanı + ölçülen TF-IDF retrieval zamanıdır; token işlemi proxy'si JSON'da ayrıştırıldı. Gerçek USD/enerji maliyeti ölçülmedi.",
        "- Sınır: A2 altkümesi doğal dilli soru-cevap değil; her kayıt 10 BPE tokenlık cloze bağlamı ve sonraki token gold değeridir. Bu nedenle sonuç, serbest biçimli üretken belge-RAG kalitesini kanıtlamaz. TF-IDF dokümanları arama için kullanılır; retrieved-doc continuation prior, CloudLM next-token dağılımına karıştırılır.",
        "",
        "### HÜKMÜ",
        f"Sıkı başa-baş sonucu: {be['passed']}. Bu hüküm yalnız A2'nin cloze görevine ve bu CPU/TF-IDF indeksine aittir; bir doğal dil RAG başarısı veya genellenebilir eşik kanıtı değildir. A2 eşiğini değiştirmeden taşıdık; retrieval altyapısı değiştiği için olumlu ya da olumsuz sonuç yalnız bu kombinasyonu değerlendirir.",
        "",
        "## Sade Anlatım",
        "Aynı küçük soru grubunu iki biçimde denedik: birinde her defasında yerel yazılara baktık, diğerinde model kararsız görünürse baktık. Depo dışı servise bağlanmadan doküman aramasını sınayabilmek için bu basit arama yolunu seçtik. Beklentimiz, daha az aramayla aynı cevapları korumaktı. Her iki yöntemin doğru bulduğu cevapları, kaç arama yaptığını ve bilgisayarda geçen süreyi ölçtük; doğru cevap sayısı bu soru grubundaki başarıyı, arama sayısı ise ne sıklıkta ek bilgiye başvurulduğunu gösteriyor. Yerel arama bu yolu sisteme ekledi, ancak serbest biçimli yanıt üretimini sınamadık. Gerçek para harcamasını ölçmedik. Sonraki adım, gerçek soru-belge çiftleriyle ayrı bir ölçüm yapmaktır.",
        "",
    ])


def run(args: argparse.Namespace) -> dict[str, Any]:
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    setup_started = time.perf_counter()
    a2_path = Path(args.a2_results).resolve()
    a2 = json.loads(a2_path.read_text(encoding="utf-8"))
    threshold = float(a2["thresholds"]["high"]["tau_nats"])
    lam = float(a2["gate"]["lambda"])
    corpus_path = Path(args.corpus).resolve()
    documents_by_line = load_corpus_by_line(corpus_path, int(a2["dataset"]["source_line_limit"]))
    index_lines = [int(line) for line in a2["retriever"]["index_source_line_ids"]]
    missing = [line for line in index_lines if line not in documents_by_line]
    if missing:
        raise ValueError(f"A2 index rows missing from source corpus: {missing[:5]}")
    model, tokenizer, checkpoint = load_model_and_tokenizer(Path(args.checkpoint_dir).resolve(), device="cpu")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise RuntimeError("CPU-only requirement violated")
    vocab_size = int(tokenizer.vocab_size)
    retriever = TfidfDocumentRetriever(
        [(line, documents_by_line[line]) for line in index_lines], tokenizer, vocab_size, top_k=args.top_k
    )
    shared_setup_seconds = time.perf_counter() - setup_started
    split_results: dict[str, Any] = {}
    for split_name in ("validation", "test"):
        questions = a2["dataset"][f"{split_name}_questions"]
        split_results[split_name] = evaluate_split(
            split_name, questions, model, retriever, threshold, lam, shared_setup_seconds
        )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    config = checkpoint["config"]
    hidden_layers = f"Transformer {int(config['n_layers'])}×{int(config['d_model'])}; CloudLM cloud={int(config['d_cloud_dim'])}, hidden={int(config['d_cloud'])}"
    result = {
        "run": {
            "started_at_utc": started_at,
            "mode": "inference_only",
            "device": "cpu",
            "training_performed": False,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "artifact_path": str(Path(args.output).resolve()),
        "setup": {
            "wall_seconds": shared_setup_seconds,
            "tfidf_index_build_seconds": retriever.index_build_seconds,
            "included_steps": "A2 metadata and source corpus loading, CPU model/checkpoint loading, TF-IDF index fitting and document tokenization",
        },
        "model": {
            "checkpoint_path": str(Path(args.checkpoint_dir).resolve() / "wiki_cloud_best.pt"),
            "bpe_path": str(Path(args.checkpoint_dir).resolve() / "wiki_bpe.json"),
            "model_class": type(model).__name__,
            "input_tokens": int(a2["model"]["input_bpe_tokens"]),
            "hidden_layers": hidden_layers,
            "output_neurons": vocab_size,
            "vocab_size": vocab_size,
            "parameter_count": int(parameter_count),
        },
        "dataset": {
            "a2_result_path": str(a2_path),
            "corpus_path": str(corpus_path),
            "split_seed": int(a2["dataset"]["split_seed"]),
            "split_policy": a2["dataset"]["split_policy"],
            "question_definition": a2["dataset"]["question_definition"],
            "validation_question_count": len(a2["dataset"]["validation_questions"]),
            "test_question_count": len(a2["dataset"]["test_questions"]),
        },
        "retriever": {
            "type": "sklearn TfidfVectorizer cosine similarity over local corpus documents",
            "document_count": len(index_lines),
            "index_source_line_ids": index_lines,
            "index_split": "train only; exactly A2's sampled index source lines",
            "top_k": int(args.top_k),
            "vectorizer": {"ngram_range": [1, 2], "sublinear_tf": True, "norm": "l2", "dtype": "float32"},
            "document_query_distribution": "similarity-weighted retrieved-document next-token counts; exact 3-token continuation counts take precedence when found",
        },
        "gate": {
            "signal": "CloudLM full 20000-token next-token distribution entropy",
            "entropy_unit": "nat",
            "threshold_nats": threshold,
            "threshold_origin": "A2 high threshold selected on A2 validation; carried without retuning",
            "rule": "retrieve iff H > tau; fuse log probabilities as (1-lambda)*p_cloud + lambda*p_retrieved_document",
            "lambda": lam,
        },
        "cost_definition": {
            "pipeline_seconds": "shared model inference wall seconds + measured retrieval wall seconds per policy",
            "total_cpu_seconds": "shared setup wall seconds + pipeline seconds; setup is reported once per independently deployed arm, not summed across arms",
            "token_operations_proxy": "LM input tokens + one predicted token per question + BPE tokens in retrieved documents",
            "monetary_cost_usd": None,
            "monetary_cost_note": "not measured; no local CPU or energy price was specified",
        },
        "validation": split_results["validation"],
        "test": split_results["test"],
        "limitations": [
            "A2 QA items are cloze next-BPE-token questions, not natural-language question-answer pairs.",
            "TF-IDF retrieval is real local-document retrieval, but answer generation is one-token probability fusion rather than free-form RAG generation.",
            "The fixed A2 entropy threshold was not retuned for the changed TF-IDF retriever.",
            "No monetary or energy cost was measured; token operations and CPU wall time are proxies.",
            "Evaluation is a single fixed validation/test sample and does not establish external validity.",
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(result), encoding="utf-8")
    print(f"result_json={Path(args.output).resolve()}")
    print(f"report={report_path.resolve()}")
    for split in ("validation", "test"):
        output = result[split]
        print(f"{split}_questions={output['question_count']} break_even={json.dumps(output['break_even_vs_no_retrieval'], sort_keys=True)}")
        for policy in output["policies"]:
            print("policy=" + json.dumps({key: policy[key] for key in (
                "policy", "retrieval_calls", "retrieval_frequency", "exact_match_count",
                "exact_match_accuracy", "retrieval_wall_seconds", "estimated_serial_pipeline_seconds",
                "estimated_total_cpu_seconds_including_setup", "token_operations_proxy", "monetary_cost_usd",
            )}, sort_keys=True))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a2-results", default=str(A2_RESULT_DEFAULT))
    parser.add_argument("--corpus", default=str(CORPUS_DEFAULT))
    parser.add_argument("--checkpoint-dir", default=str(CKPT_DIR_DEFAULT))
    parser.add_argument("--output", default=str(OUTPUT_DEFAULT))
    parser.add_argument("--report", default=str(REPORT_DEFAULT))
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
