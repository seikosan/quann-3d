"""Rank natural IBM fraud-test transactions by prediction uncertainty.

Run from the repository root:
    python3 fraud/src/uncertainty_triage.py

The test population is the fold-9 user group from the checkpoint's original
seeded split. It streams the CSV twice (user discovery, then scoring) so the
full 24M-row source is never materialized as a DataFrame.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import datasets
import train_quann
from qcloud_fraud import QCloudFraudClassifier
from quantize import FeatureQuantizer

DEFAULT_N_TEST = 4_700_000
DEFAULT_TEST_FRAUD_FRAC = 0.0013
EXPECTED_TEST_ROWS = 2_372_258
EXPECTED_TEST_FRAUD = 3_150
USECOLS = [
    "User", "Is Fraud?", "Amount", "Time", "Month", "Day", "Year",
    "Zip", "Use Chip", "MCC", "Merchant City", "Merchant Name",
    "Merchant State", "Errors?",
]


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    """Stable sigmoid in float64 for ranking and probability reporting."""
    z = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -709.0, 709.0)))


def uncertainty_scores(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return P(fraud), Bernoulli entropy (nats), and distance-band score.

    Both uncertainty scores are binary monotone transforms of -abs(logit),
    so their ranking should agree except for numerical ties.
    """
    z = np.asarray(logits, dtype=np.float64)
    p = probabilities_from_logits(z)
    abs_z = np.abs(z)
    band = 1.0 / (1.0 + np.exp(np.clip(abs_z, 0.0, 709.0)))
    entropy = np.where(
        z >= 0.0,
        np.logaddexp(0.0, -z) + (1.0 - p) * z,
        np.logaddexp(0.0, z) - p * z,
    )
    return p, entropy, band


def topk_metrics(labels: np.ndarray, scores: np.ndarray,
                 fractions: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20),
                 higher_is_better: bool = True) -> list[dict[str, Any]]:
    """Tie-aware expected top-K metrics; K row count is ceil(K * N)."""
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or not len(y):
        raise ValueError("labels and scores must be non-empty, same-length vectors")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    fraud_total = int(y.sum())
    if fraud_total == 0:
        raise ValueError("top-K lift is undefined without positive labels")
    base_rate = fraud_total / len(y)
    out = []
    for fraction in fractions:
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"invalid K fraction: {fraction}")
        k = min(len(y), max(1, math.ceil(fraction * len(y))))
        cutoff_index = len(s) - k if higher_is_better else k - 1
        cutoff = np.partition(s, cutoff_index)[cutoff_index]
        above = (s > cutoff) if higher_is_better else (s < cutoff)
        tied = s == cutoff
        n_above = int(above.sum())
        n_tied = int(tied.sum())
        n_needed = k - n_above
        expected_tp = float(y[above].sum())
        if n_tied:
            expected_tp += n_needed * float(y[tied].sum()) / n_tied
        precision = expected_tp / k
        out.append({
            "k_fraction": float(fraction),
            "top_n": int(k),
            "captured_fraud_expected": expected_tp,
            "capture_rate": expected_tp / fraud_total,
            "precision": precision,
            "lift": precision / base_rate,
            "cutoff_score": float(cutoff),
            "boundary_tie_rows": n_tied,
        })
    return out


def _discover_test_users(csv_path: str, chunksize: int, seed: int) -> np.ndarray:
    unique_chunks = []
    for frame in pd.read_csv(csv_path, usecols=[config.GROUP_COL], chunksize=chunksize):
        unique_chunks.append(frame[config.GROUP_COL].dropna().unique())
    users = np.unique(np.concatenate(unique_chunks))
    folds = train_quann.user_folds(len(users), n_splits=10, seed=seed)
    return users[folds == 9]


def _load_checkpoint(checkpoint: str) -> tuple[QCloudFraudClassifier, FeatureQuantizer, dict]:
    raw = torch.load(checkpoint, map_location="cpu")
    quantizer_data = raw.get("quantizer")
    if not quantizer_data:
        raise ValueError("checkpoint does not include its fitted quantizer")
    quantizer = FeatureQuantizer.from_dict(quantizer_data)
    model = QCloudFraudClassifier.load_quann(checkpoint, torch.device("cpu"))
    model.eval()
    return model, quantizer, raw


def score_natural_test(csv_path: str, checkpoint: str, chunksize: int = 250_000,
                       batch_size: int = 5_000, seed: int = config.SEED,
                       n_test: int = DEFAULT_N_TEST,
                       test_fraud_frac: float = DEFAULT_TEST_FRAUD_FRAC,
                       threads: int = 4) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rebuild fold-9 test rows and stream model logits on CPU."""
    torch.set_num_threads(max(1, threads))
    model, quantizer, raw = _load_checkpoint(checkpoint)
    test_users = _discover_test_users(csv_path, chunksize, seed)
    test_user_set = set(test_users.tolist())

    labels_parts: list[np.ndarray] = []
    logits_parts: list[np.ndarray] = []
    seen = 0
    started = time.perf_counter()
    for frame in pd.read_csv(csv_path, usecols=USECOLS, chunksize=chunksize):
        selected = frame.loc[frame[config.GROUP_COL].isin(test_user_set)]
        if selected.empty:
            continue
        y = datasets.get_label(selected)
        tokens = quantizer.transform(selected)
        chunk_logits = []
        with torch.inference_mode():
            for offset in range(0, len(tokens), batch_size):
                token_batch = torch.as_tensor(tokens[offset:offset + batch_size], dtype=torch.long)
                mask = (token_batch != 0) & (token_batch != 1)
                points = model.points_for(token_batch, mask)
                logits, _ = model.forward(token_batch, mask, points_override=points)
                chunk_logits.append(logits.squeeze(-1).cpu().numpy().astype(np.float64))
        z = np.concatenate(chunk_logits)
        if len(z) != len(y):
            raise RuntimeError("prediction/label count mismatch in CSV chunk")
        labels_parts.append(y.astype(np.int8, copy=False))
        logits_parts.append(z)
        seen += len(y)
        print(f"scored={seen:,} rows elapsed={time.perf_counter() - started:.1f}s", flush=True)

    labels = np.concatenate(labels_parts)
    logits = np.concatenate(logits_parts)
    if len(labels) != seen:
        raise RuntimeError("stream row counter mismatch")
    # Verify that this reproduces the exact training-time all-row test fold.
    expected_selected_fraud = min(int(round(n_test * test_fraud_frac)), int(labels.sum()))
    expected_selected_normal = min(n_test - expected_selected_fraud, int((labels == 0).sum()))
    if len(labels) > n_test or len(labels) != expected_selected_fraud + expected_selected_normal:
        raise RuntimeError(
            "fold-9 data does not match the checkpoint's configured test sample: "
            f"fold_rows={len(labels):,}, sample_rows={expected_selected_fraud + expected_selected_normal:,}"
        )
    details = {
        "seed": int(seed),
        "n_test_argument": int(n_test),
        "test_fraud_fraction_argument": float(test_fraud_frac),
        "test_users": int(len(test_users)),
        "rows": int(len(labels)),
        "fraud": int(labels.sum()),
        "normal": int((labels == 0).sum()),
        "base_rate": float(labels.mean()),
        "scoring_seconds": float(time.perf_counter() - started),
        "quantizer_vocab": int(quantizer.vocab_size),
        "quantizer_features": int(quantizer.n_features),
        "checkpoint_config": raw.get("config", {}),
    }
    return labels, logits, details


def random_baseline(labels: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    scores = np.empty(len(labels), dtype=np.int64)
    scores[order] = np.arange(len(labels), 0, -1, dtype=np.int64)
    return scores, {"seed": int(seed), "interpretation": "one reproducible random permutation"}


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_result(labels: np.ndarray, logits: np.ndarray, details: dict,
                 checkpoint: str, csv_path: str, random_seed: int) -> dict:
    probabilities, entropy, band = uncertainty_scores(logits)
    random_scores, random_info = random_baseline(labels, random_seed)
    fractions = (0.01, 0.05, 0.10, 0.20)
    methods = {
        "p_fraud_descending": topk_metrics(labels, probabilities, fractions),
        "logit_entropy_descending": topk_metrics(labels, entropy, fractions),
        "p_fraud_uncertainty_band_descending": topk_metrics(labels, band, fractions),
        "random_permutation": topk_metrics(labels, random_scores, fractions),
    }
    for row_index, krow in enumerate(methods["logit_entropy_descending"]):
        bandrow = methods["p_fraud_uncertainty_band_descending"][row_index]
        krow["same_as_probability_band_lift"] = bool(
            np.isclose(krow["lift"], bandrow["lift"], rtol=0.0, atol=1e-14)
        )
    model, _, raw = _load_checkpoint(checkpoint)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    active_params = sum(parameter.numel() for parameter in model.cloud_encoder.parameters()) + sum(
        parameter.numel() for parameter in model.class_head.parameters()
    )
    arch = {
        "input_neurons": int(details["quantizer_features"]),
        "hidden_layers": [
            {"name": "point_dimension", "width": int(model.D)},
            {"name": "cloud_encoder", "width": int(model.d_cloud)},
            {"name": "classification_hidden", "width": int(model.class_head[0].out_features)},
        ],
        "output_neurons": 1,
        "model_total_parameters_including_unused_embedding_path": int(total_params),
        "active_cpu_inference_parameters": int(active_params),
        "quann_points": int(len(model.token_weights)),
        "kol": "Uygulanamaz: fraud triage sıralama ölçümü; FS/FSG eğitim kolu değil",
        "budget_B": "Uygulanamaz: çıkarım ölçümü; FS/FSG arama bütçesi değil",
    }
    return {
        "title": "Uncertainty-gated triage on the natural fraud test set",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": os.path.abspath(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "data": {
            "csv": os.path.abspath(csv_path),
            "csv_bytes": int(os.path.getsize(csv_path)),
            "split": "fold 9 of the original 10-fold user split, seed 20261015; all fold-9 rows",
            **details,
        },
        "architecture": arch,
        "top_k_definition": "top_n=ceil(K*N); boundary score ties are fractionally allocated to avoid arbitrary tie-break bias",
        "random_baseline": random_info,
        "methods": methods,
        "interpretation": {
            "uncertainty_definition": "Bernoulli logit entropy H(p) and min(p, 1-p) probability band; highest uncertainty ranks first",
            "binary_rank_equivalence": "For a binary probability, both uncertainty scores are monotone transforms of -abs(logit); their lift should agree except for numeric ties.",
            "p_fraud_baseline": "Sort by predicted fraud probability, highest first.",
            "random_baseline": "One seeded random ordering; theoretical expected lift is 1.0, while the recorded realized lift can fluctuate.",
            "analyst_triage_not_autoreject": True,
        },
    }


def render_report(result: dict) -> str:
    methods = result["methods"]
    lines = [
        "# Belirsizlikle Fraud Analist Kuyruğu Sıralaması",
        "",
        "Bu rapor yalnız doğal test katındaki sıralama ölçümüdür; otomatik ret iddiası değildir.",
        "",
        "## Lift Eğrisi Tablosu",
        "",
        "| K | Sıralama | Kuyruk satırı | Yakalanan fraud | Yakalama oranı | Kuyruk precision | Lift |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "p_fraud_descending": "P(fraud), yüksekten düşüğe",
        "logit_entropy_descending": "Logit entropisi, yüksekten düşüğe",
        "p_fraud_uncertainty_band_descending": "P(fraud) belirsizlik bandı",
        "random_permutation": "Rastgele (tek sabit seed)",
    }
    for method, rows in methods.items():
        for row in rows:
            lines.append(
                f"| {row['k_fraction']:.0%} | {labels[method]} | {row['top_n']:,} | "
                f"{row['captured_fraud_expected']:.2f} | {row['capture_rate']:.4%} | "
                f"{row['precision']:.4%} | {row['lift']:.3f}x |"
            )
    lines.extend([
        "",
        "## Ölçüm Kapsamı",
        "",
        f"- Test satırı: {result['data']['rows']:,}; fraud: {result['data']['fraud']:,}; "
        f"doğal fraud oranı: {result['data']['base_rate']:.6%}.",
        f"- Checkpoint SHA-256: `{result['checkpoint_sha256']}`.",
        f"- Model künyesi: giriş {result['architecture']['input_neurons']} özellik; "
        f"gizli/ara genişlikler {', '.join(str(x['width']) for x in result['architecture']['hidden_layers'])}; "
        f"çıkış {result['architecture']['output_neurons']}; "
        f"toplam parametre {result['architecture']['model_total_parameters_including_unused_embedding_path']:,} "
        f"(aktif çıkarım parametresi {result['architecture']['active_cpu_inference_parameters']:,}); "
        f"kol {result['architecture']['kol']}; bütçe B {result['architecture']['budget_B']}.",
        "- Lift, analist kuyruğundaki fraud yüzdesinin doğal test fraud yüzdesine oranıdır. "
        "Top-K kesiminde eşit puanlı satırlar kesirli dağıtılır.",
        "- Entropi ve olasılık bandı aynı ikili belirsizlik sıralamasının dönüşümleridir; "
        "ayrı sinyaller değildir.",
        "- Karşılaştırma uyarısı: kartta anılan eski 120.2x değer, "
        "`fraud/results/explain_upper_slice_prefix_20261026.json:42` içindeki eşik-liftidir; "
        "güncel `fraud/results/explain_upper_slice.json:43` değeri 169.559x'tir. "
        "Farkın nedeni bu ölçümde doğrulanmadı. Her ikisi de eşik ölçüsüdür; burada raporlanan "
        "sabit top-K sonuçlarıyla doğrudan karşılaştırılamaz.",
        "",
        "## Hükmü",
        "",
        "Belirsizlik sıralaması P(fraud) sıralamasından her dört kuyruk boyutunda da zayıf kaldı: "
        "1% kuyruğunda 3.365x'e karşı 67.650x, 5%'te 3.562x'e karşı 16.610x, "
        "10%'da 3.692x'e karşı 8.727x ve 20%'de 3.302x'e karşı 4.592x "
        "(`fraud/results/uncertainty_triage.json:59-188`). Rastgele sıralama bu koşuda yaklaşık "
        "1x lift verdi (`:189-228`). Belirsizlik rastgeleden biraz daha iyi fraud yoğunluğu sağladı, "
        "ama analist kuyruğunda fraud bulmak için P(fraud)'a ek, yararlı bir sıralama sinyali "
        "göstermedi; otomatik ret kararı için de kanıt değildir.",
        "",
        "## Sade Anlatım",
        "",
        "İşlemleri, dolandırıcılık olabileceği en yüksek görünenlere göre ve modelin kararsız kaldıklarına "
        "göre ayrı ayrı sıraya dizdik. Beklentimiz, kararsız kalanları analiste önce göstermenin rastgele "
        "seçimden ve en şüpheli görünenleri öne almaktan daha çok dolandırıcılık buldurmasıydı. Bütün "
        "test grubunda işlemlerin yaklaşık yüzde 0,13'ü dolandırıcılıktı. Kararsızlık sırasındaki ilk "
        "yüzde 1'de oran yüzde 0,45 oldu; yani tüm gruptakinden yaklaşık 3,4 kat yüksekti. Yüzde 5, "
        "10 ve 20'lik kuyruklarda oranlar sırasıyla yüzde 0,47, 0,49 ve 0,44 oldu; tüm gruba göre "
        "yaklaşık 3,6, 3,7 ve 3,3 kat daha yüksekti. En şüpheli görünenleri öne aldığımızda aynı "
        "kuyrukların oranları yüzde 8,98, 2,21, 1,16 ve 0,61 oldu; bunlar tüm gruba göre yaklaşık "
        "67,7, 16,6, 8,7 ve 4,6 kattı. Kararsızlığa göre sıralama rastgele seçimden biraz daha iyi "
        "çıktı, ama şüpheli görünenleri öne almaktan belirgin biçimde geride kaldı. Bu nedenle kararsız "
        "işlemleri öne almak, daha güçlü şüphe uyandıran işlemleri analist kuyruğunda geriye itebilir. "
        "Model yapısı değişmedi, yalnızca sıralama ölçümü eklendi. Sonraki adım, seçilen sırayı insan "
        "analistlerin değerlendirmesiyle sınamak; bu sonuçlar otomatik ret gerekçesi değildir.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=config.BIG_CSV)
    parser.add_argument("--checkpoint", default=os.path.join(config.RESULTS_DIR, "quann_full_hybrid.pt"))
    parser.add_argument("--out", default=os.path.join(config.RESULTS_DIR, "uncertainty_triage.json"))
    parser.add_argument("--report", default=os.path.join(config.RESULTS_DIR, "uncertainty_triage.md"))
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    parser.add_argument("--test-fraud-frac", type=float, default=DEFAULT_TEST_FRAUD_FRAC)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_TEST_ROWS)
    parser.add_argument("--expected-fraud", type=int, default=EXPECTED_TEST_FRAUD)
    args = parser.parse_args(argv)

    if not os.path.isfile(args.csv):
        raise SystemExit(f"CSV not found: {args.csv}")
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    labels, logits, details = score_natural_test(
        args.csv, args.checkpoint, chunksize=args.chunksize,
        batch_size=args.batch_size, seed=args.seed, n_test=args.n_test,
        test_fraud_frac=args.test_fraud_frac, threads=args.threads,
    )
    if len(labels) != args.expected_rows or int(labels.sum()) != args.expected_fraud:
        raise SystemExit(
            f"unexpected natural test population: rows={len(labels):,}, "
            f"fraud={int(labels.sum()):,}; expected rows={args.expected_rows:,}, "
            f"fraud={args.expected_fraud:,}; no result written"
        )
    result = build_result(labels, logits, details, args.checkpoint, args.csv, args.random_seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.report).write_text(render_report(result), encoding="utf-8")
    print(f"result={args.out}")
    print(f"report={args.report}")
    for method, rows in result["methods"].items():
        print(method + ": " + ", ".join(f"{row['k_fraction']:.0%}={row['lift']:.3f}x" for row in rows))


if __name__ == "__main__":
    main()
