"""Measure CPU inference and retrieval costs for A2 gate policies.

The safety-net policy uses test gold labels to simulate detection of a missed
answer. It is an oracle upper bound, not a deployable error detector.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.adaptive_retrieval_gate.run_gate_sweep import (  # noqa: E402
    BATCH_SIZE,
    LAMBDA,
    SEQ_LEN,
    encode_record,
    load_indexed_texts,
    split_records,
)
from hybridgate.common import CKPT_DIR_DEFAULT, CORPUS_DEFAULT, load_model_and_tokenizer  # noqa: E402
from hybridgate.gate import FIXED_CTX_K, build_retriever, cloud_entropy_nats  # noqa: E402

A2_RESULT = ROOT / "experiments/adaptive_retrieval_gate/results/gate_sweep.json"
DEFAULT_OUTPUT = ROOT / "experiments/adaptive_retrieval_gate/results/energy_accounting.json"
ASSUMED_POWER_W = 15.0


def forward_once(
    model: torch.nn.Module, questions: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray]:
    """Run one CPU-only LM pass over the fixed question list."""
    all_log_probs: list[np.ndarray] = []
    all_entropies: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(questions), BATCH_SIZE):
            batch = questions[start : start + BATCH_SIZE]
            tokens = torch.tensor([item["context_ids"] for item in batch], dtype=torch.long, device="cpu")
            if tokens.shape[1] != SEQ_LEN:
                raise ValueError("Question context length does not match the A2 sequence length")
            output = model(tokens)
            logits = output[0] if isinstance(output, tuple) else output
            all_log_probs.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
            all_entropies.append(cloud_entropy_nats(logits).cpu().numpy())
    return np.concatenate(all_log_probs), np.concatenate(all_entropies)


def policy_mask(
    policy: str,
    entropies: np.ndarray,
    tau: float,
    cloud_predictions: np.ndarray,
    gold: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Return retrieval mask and second-pass count for a named policy."""
    gate_mask = entropies > tau
    if policy == "always_retrieve":
        return np.ones(len(gold), dtype=bool), 0
    if policy == "gated":
        return gate_mask, 0
    if policy == "safety_net_oracle":
        fallback_mask = (~gate_mask) & (cloud_predictions != gold)
        return gate_mask | fallback_mask, int(fallback_mask.sum())
    raise ValueError(f"Unknown policy: {policy}")


def evaluate_arm(
    name: str,
    questions: list[dict[str, Any]],
    log_probs: np.ndarray,
    entropies: np.ndarray,
    retriever: Any,
    tau: float,
    lam: float,
    ctx_k: int,
    power_w: float,
) -> dict[str, Any]:
    """Score one policy and record wall time, token proxy, and energy proxy."""
    gold = np.asarray([item["answer_id"] for item in questions], dtype=np.int64)
    cloud_predictions = log_probs.argmax(axis=1)
    retrieval_mask, second_pass_calls = policy_mask(
        name, entropies, tau, cloud_predictions, gold
    )
    started = time.perf_counter()
    predictions = cloud_predictions.copy()
    for i, item in enumerate(questions):
        if not retrieval_mask[i]:
            continue
        index_probs = retriever.score(item["context_ids"][-ctx_k:])
        index_log_probs = np.log(np.clip(index_probs, 1e-300, 1.0))
        mixed = np.logaddexp(
            log_probs[i] + np.log1p(-lam),
            index_log_probs + np.log(lam),
        )
        predictions[i] = int(np.argmax(mixed))
    policy_seconds = time.perf_counter() - started
    correct = predictions == gold
    count = len(questions)
    retrieval_calls = int(retrieval_mask.sum())
    input_tokens = count * SEQ_LEN
    generated_tokens = count
    retrieval_key_tokens = retrieval_calls * ctx_k
    total_token_proxy = input_tokens + generated_tokens + retrieval_key_tokens
    energy_joules = policy_seconds * power_w
    return {
        "policy": name,
        "retrieval_calls": retrieval_calls,
        "second_pass_retrieval_calls": second_pass_calls,
        "retrieval_fraction": retrieval_calls / count,
        "correct": int(correct.sum()),
        "question_count": count,
        "accuracy": float(correct.mean()),
        "accuracy_on_cloud_correct_questions": float(correct[cloud_predictions == gold].mean()),
        "cloud_correct_question_count": int((cloud_predictions == gold).sum()),
        "lm_input_tokens": input_tokens,
        "lm_generated_tokens": generated_tokens,
        "retrieval_query_tokens": retrieval_key_tokens,
        "total_token_operations_proxy": total_token_proxy,
        "model_forward_passes": count,
        "retrieval_and_policy_wall_seconds": policy_seconds,
        "total_inference_wall_seconds": policy_seconds,
        "assumed_power_w": power_w,
        "estimated_energy_joules": energy_joules,
        "estimated_energy_wh": energy_joules / 3600.0,
        "currency_cost_usd": None,
        "correctness_by_question": correct.tolist(),
    }


def build_report(result: dict[str, Any]) -> str:
    arms = {item["policy"]: item for item in result["test"]["arms"]}
    always = arms["always_retrieve"]
    lines = [
        "# A3 — Enerji/maliyet muhasebesi",
        "",
        f"Tarih: {result['run']['started_at_utc']}",
        "Kapsam: aynı A2 TEST soruları ve CloudLM checkpoint'i; yalnız CPU çıkarımı, eğitim yok, MPS kullanılmadı.",
        "",
        "## Ne yaptık",
        "A2'nin kapısız retrieval, yüksek entropi eşiği ve hata yakalama safety-net kollarını aynı test kümesinde koşturduk. Model ve sorular sabit tutuldu; her kolun inference süresi, retrieval sayısı, token işlemi proxy'si ve varsayımsal enerji proxy'si kaydedildi.",
        "",
        "## Sonuçlar",
        "| Kol | Retrieval çağrısı | Toplam token proxy | Inference süresi (s) | Enerji proxy (J, tahmini) | Doğruluk |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("always_retrieve", "gated", "safety_net_oracle"):
        arm = arms[name]
        lines.append(
            f"| {arm['label_tr']} | {arm['retrieval_calls']}/{arm['question_count']} | {arm['total_token_operations_proxy']} | {arm['total_inference_wall_seconds']:.6f} | {arm['estimated_energy_joules']:.6f} | {arm['correct']}/{arm['question_count']} ({arm['accuracy']:.3f}) |"
        )
    lines.extend(
        [
            "",
            f"Aynı kalite ölçütü (kapısız retrieval ile soru-bazında aynı doğru/yanlış maskesi) karşılanmadıysa retrieval tasarrufu için 'aynı kalitede' iddiası kurulmaz. Kapı kolu: aynı maske = {arms['gated']['same_correctness_mask_as_always_retrieve']}; safety-net kolu: aynı maske = {arms['safety_net_oracle']['same_correctness_mask_as_always_retrieve']}.",
            f"Kapı kolunun retrieval sayısı kapısız kola göre {arms['gated']['retrieval_reduction_percent_vs_always']:.2f}% az; fakat kalite maskesi eşit değil, dolayısıyla bu aynı-kalite kazancı değildir.",
            f"Safety-net oracle kolunun retrieval sayısı kapısız kola göre {arms['safety_net_oracle']['retrieval_reduction_percent_vs_always']:.2f}% az; bu kol gold yanıtla yanlış negatifleri tespit ettiğinden üretimde uygulanabilir tasarruf iddiası değildir.",
            "",
            "## Teknik yanıtlar",
            f"- LM/checkpoint: `{result['model']['checkpoint_path']}`; PyTorch CPU; BPE `{result['model']['bpe_path']}`.",
            f"- Mimari künye: giriş {result['model']['input_tokens']} BPE token; gizli katmanlar Transformer {result['model']['transformer_layers']}×{result['model']['d_model']} + cloud hidden {result['model']['cloud_hidden']}; çıkış {result['model']['vocab_size']} token; toplam parametre {result['model']['parameter_count']:,}; FS group 1 / FSG group 3: N/A (CloudLM, QUANN kolu değil); bütçe B: N/A.",
            f"- Gate: H(p) > τ; τ={result['gate']['threshold_nats']:.15f} nat (A2 VAL high eşik); retrieval karışım katsayısı λ={result['gate']['lambda']}.",
            f"- Enerji: {result['energy_proxy']['assumed_power_w']:.1f} W × ölçülen inference wall time. Bu yalnızca {result['energy_proxy']['assumed_power_w']:.1f} W varsayımına dayalı hesap proxy'sidir; wattmetre/cihaz güç ölçümü değildir. USD maliyeti ölçülmedi.",
            f"- Soru kümesi: {result['dataset']['test_question_count']} A2 TEST cloze sorusu; token işlemi proxy = LM girdi tokenı + tek çıktı tokenı + retrieval anahtar tokenları. Aynı ölçülmüş LM forward süresi üç kola ortak uygulandı; yükleme, indeks kurma ve bir adet ısınma geçişi süreye katılmadı.",
            "- Safety-net sınırlaması: fallback, gate'in atladığı soruda gold yanıtla CloudLM tahminini karşılaştırır. Bu etiket-oracle üst sınırıdır; gerçek kullanımdaki bağımsız hata algılayıcı ölçülmedi ve bu koşulda tasarruf deployment iddiası kurulamaz.",
            "",
            "### HÜKMÜ",
            result["verdict"],
            "",
            "## Sade Anlatım",
            "Aynı metin parçalarını ve aynı modeli kullanıp, her soruda arama yapmayı, yalnız model kararsız görünürse arama yapmayı ve kaçırılan yanlış cevapları ikinci aramayla yakalamayı karşılaştırdık. Beklentimiz, daha az aramanın doğru cevapları korurken işlem yükünü azaltmasıydı. Süre doğrudan bilgisayarda ölçüldü; enerji sayısı gerçek elektrik ölçümü değil, süreyi varsayılan 15 watt ile çarparak elde edilen kaba bir tahmindir. Bu küçük denemede kapı daha az arama yapsa bile doğru-yanlış cevapların aynı kaldığı gösterilmedi; safety-net ise hatayı altın cevapla bildiği için gerçek üründe hazır bir çözüm sayılmaz. Böylece arama sayısı azalmasının tek başına kaliteyi koruduğunu varsaymıyoruz. Sonraki adım, gold cevaba bakmadan yanlış cevabı bulabilen gerçek bir denetleyiciyi ayrıca ölçmektir.",
            "",
        ]
    )
    return "\n".join(lines)


def run(
    a2_path: Path = A2_RESULT,
    output_path: Path = DEFAULT_OUTPUT,
    checkpoint_dir: Path = CKPT_DIR_DEFAULT,
    corpus_path: Path = CORPUS_DEFAULT,
    assumed_power_w: float = ASSUMED_POWER_W,
) -> dict[str, Any]:
    if assumed_power_w <= 0:
        raise ValueError("assumed_power_w must be positive")
    a2 = json.loads(a2_path.read_text(encoding="utf-8"))
    selected = a2["break_even"].get("selected_threshold")
    if not selected:
        raise RuntimeError("A2 did not select a validation threshold")
    tau = float(a2["thresholds"][selected]["tau_nats"])
    questions = a2["dataset"]["test_questions"]
    if len(questions) != a2["dataset"]["test_question_count"]:
        raise ValueError("A2 question count does not match its stored test set")

    records = load_indexed_texts(corpus_path)
    train_records, _, _ = split_records(records, seed=int(a2["dataset"]["split_seed"]))
    index_records = random.Random(int(a2["dataset"]["index_sample_seed"])).sample(
        train_records,
        min(int(a2["retriever"]["index_sentence_count"]), len(train_records)),
    )
    model, tokenizer, checkpoint = load_model_and_tokenizer(checkpoint_dir, device="cpu")
    model.to(torch.device("cpu"))
    if Path(a2["model"]["checkpoint_path"]).resolve() != (
        checkpoint_dir / "wiki_cloud_best.pt"
    ).resolve():
        raise ValueError("Loaded checkpoint path differs from A2")
    if Path(a2["model"]["bpe_path"]).resolve() != (
        checkpoint_dir / "wiki_bpe.json"
    ).resolve():
        raise ValueError("Loaded BPE path differs from A2")
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("CPU-only evaluation invariant failed")
    if tokenizer.vocab_size != int(a2["model"]["vocab_size"]):
        raise ValueError("Loaded BPE vocabulary differs from A2")
    index_rows = [encode_record(record, tokenizer) for record in index_records]
    retriever = build_retriever(index_rows, m=tokenizer.vocab_size)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != int(a2["model"]["parameter_count"]):
        raise ValueError("Loaded checkpoint parameter count differs from A2")
    # Warm up CPU kernels once; exclude this full-set pass from measurements.
    forward_once(model, questions)
    # The LM outputs are shared across policies: only retrieval policy differs.
    model_started = time.perf_counter()
    log_probs, entropies = forward_once(model, questions)
    model_seconds = time.perf_counter() - model_started

    gold = np.asarray([item["answer_id"] for item in questions], dtype=np.int64)
    arms: list[dict[str, Any]] = []
    labels = {
        "always_retrieve": "Kapısız (her soruda retrieval)",
        "gated": "Kapılı (A2 high eşiği)",
        "safety_net_oracle": "Safety-net (oracle ikinci pass)",
    }
    for name in ("always_retrieve", "gated", "safety_net_oracle"):
        arm = evaluate_arm(
            name, questions, log_probs, entropies, retriever, tau, LAMBDA,
            FIXED_CTX_K, assumed_power_w,
        )
        # Add the same measured LM pass to each policy's own retrieval cost.
        arm["model_forward_wall_seconds"] = model_seconds
        arm["retrieval_and_policy_wall_seconds"] = arm["total_inference_wall_seconds"]
        arm["total_inference_wall_seconds"] += model_seconds
        arm["estimated_energy_joules"] = arm["total_inference_wall_seconds"] * assumed_power_w
        arm["estimated_energy_wh"] = arm["estimated_energy_joules"] / 3600.0
        arm["label_tr"] = labels[name]
        arms.append(arm)

    always = next(arm for arm in arms if arm["policy"] == "always_retrieve")
    correctness_masks = {
        arm["policy"]: np.asarray(arm["correctness_by_question"], dtype=bool)
        for arm in arms
    }
    always_mask = correctness_masks["always_retrieve"]
    for arm in arms:
        mask = correctness_masks[arm["policy"]]
        arm.pop("correctness_by_question")
        arm["same_accuracy_as_always_retrieve"] = arm["correct"] == always["correct"]
        arm["same_correctness_mask_as_always_retrieve"] = bool(np.array_equal(mask, always_mask))
        arm["retrieval_reduction_percent_vs_always"] = 100.0 * (
            1.0 - arm["retrieval_calls"] / always["retrieval_calls"]
        )

    gated = next(arm for arm in arms if arm["policy"] == "gated")
    same_quality_saving = (
        gated["same_correctness_mask_as_always_retrieve"]
        and gated["retrieval_calls"] < always["retrieval_calls"]
    )
    if same_quality_saving:
        verdict = "Sonuç: keşifsel bir aynı-kalite retrieval tasarrufu ölçüldü; tek test seti ve tek checkpoint nedeniyle genellenebilir enerji kazancı kanıtlanmış değildir."
    else:
        verdict = "SONUÇSUZ: bu testte kapı için aynı kaliteyi korurken daha az retrieval yaptığı gösterilemedi. Safety-net kolu gold cevap kullanan oracle olduğundan uygulanabilir kazanç kanıtı değildir. Tek seed/tek test kümesi sonuç-genellemesi sağlamaz."

    result = {
        "run": {
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "inference_only",
            "device": "cpu",
            "training_performed": False,
            "mps_used": False,
            "warmup_passes_excluded": 1,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
        "model": {
            "checkpoint_path": str(checkpoint_dir / "wiki_cloud_best.pt"),
            "bpe_path": str(checkpoint_dir / "wiki_bpe.json"),
            "model_class": type(model).__name__,
            "input_tokens": int(a2["model"]["input_bpe_tokens"]),
            "transformer_layers": int(checkpoint["config"]["n_layers"]),
            "d_model": int(checkpoint["config"]["d_model"]),
            "cloud_hidden": int(checkpoint["config"]["d_cloud"]),
            "vocab_size": int(tokenizer.vocab_size),
            "parameter_count": int(parameter_count),
        },
        "dataset": {
            "source_a2_json": str(a2_path),
            "test_question_count": len(questions),
            "question_ids_same_as_a2": True,
            "shared_model_forward_pass_across_arms": True,
            "split_seed": int(a2["dataset"]["split_seed"]),
            "index_sentences": len(index_records),
            "retrieval_key_tokens": FIXED_CTX_K,
        },
        "gate": {
            "source_a2_json": str(a2_path),
            "selected_threshold_name": selected,
            "threshold_nats": tau,
            "threshold_rule": "retrieve iff full next-token entropy H(p) > tau",
            "lambda": LAMBDA,
        },
        "energy_proxy": {
            "assumed_power_w": assumed_power_w,
            "assumption_status": "illustrative estimate; not measured on device",
            "measurement_type": "wall_seconds * assumed_watts; no wattmeter used",
            "currency_cost_usd": None,
        },
        "test": {"arms": arms},
        "verdict": verdict,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = output_path.with_name("ENERGY_REPORT.md")
    report_path.write_text(build_report(result), encoding="utf-8")
    print(f"energy_json={output_path}")
    print(f"report={report_path}")
    for arm in arms:
        print(json.dumps({k: arm[k] for k in (
            "policy", "retrieval_calls", "second_pass_retrieval_calls",
            "total_token_operations_proxy", "model_forward_wall_seconds",
            "retrieval_and_policy_wall_seconds", "total_inference_wall_seconds",
            "estimated_energy_joules", "correct", "accuracy",
            "same_correctness_mask_as_always_retrieve",
            "retrieval_reduction_percent_vs_always",
        )}, sort_keys=True))
    return result


if __name__ == "__main__":
    run()
