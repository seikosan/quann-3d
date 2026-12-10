#!/usr/bin/env python3
"""indexscale — indeks ölçekleme eğrisi: indeks corpus'u büyüdükçe test PPL
iyileşiyor mu? (kapalı indexlm kolunun açık kalan sorusu)

Mekanizma: kapalı kolun en iyi konfigürasyonu faz2-v2 (top_r=8; test PPL
655.68 — logs/metrics_indexlm_phase2.json:155). Parametreler YENİDEN
taranmaz; kapalı kolun val seçimi sabit olarak kullanılır (bkz. FIXED_*).
Tek değişken: indeks boyutu (indeks kaynağı = train split'in ilk N cümlesi;
val/test tüm boyut noktalarında AYNI kalır → eğri temiz karşılaştırılır).

Split: AGENTS §4.1 — corpus %80/%10/%10, seed=42. İndeks YALNIZ train'den
kurulur; val/test indekse ASLA girmez. Test değerlendirmesi seçimden sonra
TEK sefer yapılır (hiperparametre taraması yok → val seçimi gerekmez;
`--eval-val` yalnız referans val PPL'i için).

BPE: KULLANILMAZ. Kapalı kol protokolü kelime-seviyesi tokenizer'dır
(_archive/indexlm/common.py:52-54; BPE yalnız kapalı kolun faz3/4'ündeki
öğrenilmiş gömme testindeydi ve o hat test PPL'i 655.68'i geçemedi).
Dolayısıyla AGENTS §4.2 BPE kopyalama kuralı bu kol için gündeme gelmez.

Çıktılar (append-only / kök-göreli):
    logs/run_indexscale_<tag>.log        adım başlıklı koşu log'u
    logs/metrics_indexscale_<tag>.json   test PPL + protokol parametreleri
    indexscale/results/samples_<tag>.txt ham üretim örnekleri
    genmetrics/results/scaling_<tag>.json genmetrics MODÜLÜYLE ölçülmüş
    örnek metrikleri (kopyalama yok — import).

Koşum:
    python3 -u indexscale/run_scale.py --index-size 50000 --tag 50k
    python3 -u indexscale/run_scale.py --index-size 2000 --tag smoke \
        --max-eval-sentences 500        # duman (protokol dışı kısaltma)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from indexscale.common import (  # noqa: E402
    DATA_PATH,
    SEED,
    build_vocab,
    encode,
    load_sentences,
    log_line,
    split_80_10_10,
    step_header,
    tokenize,
)
from indexscale.jump import (  # noqa: E402
    JumpModel,
    build_follower_matrix,
    build_index,
    cluster_words,
    evaluate_teacher_force,
    generate_samples,
    row_denominators,
    word_embeddings,
)

# genmetrics MODÜLÜ import edilir (kopyalanmaz) — ölçüm tanımı tek kaynak.
GENMETRICS_DIR = REPO / "genmetrics"
if str(GENMETRICS_DIR) not in sys.path:
    sys.path.insert(0, str(GENMETRICS_DIR))
from metrics import (  # noqa: E402
    compression_ratio,
    distinct_n_per_gen,
    generation_metrics,
    parse_sample_file,
)

# ---- Sabit parametreler: kapalı kol val seçimi (yeniden taranmaz) ----
# Kaynak: logs/metrics_indexlm_phase2.json fixed_params + selected(v2,top_r=8)
# ve logs/metrics_indexlm_phase1_val.json (T, f_alpha, uni_mix val seçimi).
FIXED_DIM = 128
FIXED_N_CLUSTERS = 512
FIXED_CTX_K = 3
FIXED_TOP_R = 8          # kapalı kol seçimi: faz2 v2 top_r=8
FIXED_TOP_M = 100        # faz2 v2: bölge-üyesi havuzundan aday sayısı
FIXED_TEMPERATURE = 0.1
FIXED_FOLLOWER_ALPHA = 0.0001
FIXED_UNI_MIX = 0.2
FIXED_CTX_DECAY = 0.1
FIXED_UNIGRAM_ALPHA = 1.0
FIXED_MIN_FREQ = 2
FIXED_SAMPLE_TEMP = 0.8

LOG_DIR = REPO / "logs"
SAMPLES_DIR = REPO / "indexscale" / "results"
GENMETRICS_OUT_DIR = REPO / "genmetrics" / "results"

TOTAL_STEPS = 6
_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def select_index_source(train: Sequence[str], n: int) -> List[str]:
    """İndeks boyutu N: train split'in İLK N cümlesi (deterministik).

    Train zaten seed=42 ile karıştırıldığından ön ek rastgele bir alt
    kümedir; val/test tüm boyut noktalarında aynı kalır. n > len(train)
    ise tüm train kullanılır (tavan: 1.5M corpus'ta §4.1 %80 = 1,2M).
    """
    if n <= 0:
        raise ValueError(f"index_size pozitif olmalı: {n}")
    return list(train[:n])


def encode_split(index_texts: Sequence[str], val: Sequence[str],
                 test: Sequence[str], min_freq: int
                 ) -> Tuple[dict, List[str], List[List[int]], List[List[int]], List[List[int]]]:
    """Vocab'ı indeks cümlelerinden kurar; üç split'i de id dizisine çevirir.

    Returns:
        (vocab, itos, index_ids, val_ids, test_ids)
    """
    vocab, itos = build_vocab(index_texts, min_freq=min_freq)
    index_ids = [encode(s, vocab) for s in index_texts]
    val_ids = [encode(s, vocab) for s in val]
    test_ids = [encode(s, vocab) for s in test]
    return vocab, itos, index_ids, val_ids, test_ids


def score_samples_file(samples_path: Path) -> Dict[str, object]:
    """Sample dosyasını genmetrics MODÜLÜYLE ölçer (import; kopya değil).

    Returns:
        Mode başına: n, ortalama distinct_1/2, repetition_rate_4, ttr,
        EN UZUN ardışık tekrar zinciri (max_repeat_run), zlib sıkıştırma
        oranı (birleştirilmiş metin).
    """
    lines = parse_sample_file(samples_path)
    per_mode: Dict[str, Dict[str, float]] = {}
    for mode in ("GREEDY", "SAMPLE"):
        sel = [ln for ln in lines if ln.mode == mode]
        if not sel:
            continue
        gens = [ln.tokens for ln in sel]
        gm = [generation_metrics(g) for g in gens]
        per_mode[mode] = {
            "n": float(len(sel)),
            "distinct_1": distinct_n_per_gen(gens, 1),
            "distinct_2": distinct_n_per_gen(gens, 2),
            "repetition_rate_4": float(np.mean([m["repetition_rate_4"] for m in gm])),
            "ttr": float(np.mean([m["ttr"] for m in gm])),
            "max_repeat_run": float(max(m["max_repeat_run"] for m in gm)),
            "compression_ratio": compression_ratio(" ".join(ln.text for ln in sel)),
        }
    return {"n_lines": float(len(lines)), "per_mode": per_mode}


def run_pipeline(
    index_size: int,
    tag: str,
    corpus: Path = DATA_PATH,
    eval_val: bool = False,
    max_eval_sentences: Optional[int] = None,
    gen_n: int = 8,
    gen_tokens: int = 30,
    sample_temperature: float = FIXED_SAMPLE_TEMP,
) -> Dict[str, object]:
    """Tek boyut noktasının uçtan uca koşusu; metrics payload'ını döndürür.

    Args:
        index_size: İndeks boyutu (train split'in ilk N cümlesi).
        tag: Çıktı dosya eki (logs/run_indexscale_<tag>.log vb.).
        corpus: Cümle dosyası (repo-kökü görelisi varsayılan DATA_PATH).
        eval_val: True ise val PPL'i de hesaplanır (referans; seçim yok).
        max_eval_sentences: Yalnız duman testi — değerlendirmeyi kısaltır.
    """
    if not _TAG_RE.match(tag):
        raise ValueError(f"geçersiz tag: {tag!r}")
    log_path = LOG_DIR / f"run_indexscale_{tag}.log"
    metrics_path = LOG_DIR / f"metrics_indexscale_{tag}.json"
    samples_path = SAMPLES_DIR / f"samples_{tag}.txt"
    genmetrics_path = GENMETRICS_OUT_DIR / f"scaling_{tag}.json"
    step_seconds: Dict[str, float] = {}
    t_start = time.time()

    def header(step: int | str, msg: str) -> None:
        # `step` alt-adım etiketi de olabilir (ör. "5b") — bkz. common.step_header.
        step_header(log_path, step, TOTAL_STEPS, msg)

    # ---- 1/6 corpus + split ----
    t0 = time.time()
    header(1, f"corpus yükle + 80/10/10 split (seed={SEED}) corpus={corpus.name} "
              f"index_size={index_size}")
    texts = load_sentences(corpus)
    train, val, test = split_80_10_10(texts, seed=SEED)
    index_texts = select_index_source(train, index_size)
    step_seconds["split"] = round(time.time() - t0, 2)
    log_line(log_path, f"corpus={len(texts)} split train={len(train)} "
                       f"val={len(val)} test={len(test)} index={len(index_texts)}")
    print(f"[indexscale:{tag}] split train={len(train)} val={len(val)} "
          f"test={len(test)} index={len(index_texts)}")

    # ---- 2/6 vocab + encode ----
    t0 = time.time()
    header(2, f"vocab (min_freq={FIXED_MIN_FREQ}) + encode")
    vocab, itos, index_ids, val_ids, test_ids = encode_split(
        index_texts, val, test, min_freq=FIXED_MIN_FREQ)
    m = len(vocab) + 1
    step_seconds["encode"] = round(time.time() - t0, 2)
    log_line(log_path, f"vocab={len(vocab)} m={m}")
    print(f"[indexscale:{tag}] vocab={len(vocab)} m={m}")

    # ---- 3/6 indeks ----
    t0 = time.time()
    header(3, "indeks kur: (kelime, takipçi) çiftleri + takipçi matrisi")
    words, followers = build_index(index_ids)
    follower_mat = build_follower_matrix(words, followers, m)
    unigram_counts = np.bincount(
        np.asarray(followers, dtype=np.int64), minlength=m).astype(np.float64)
    total_pairs = float(words.shape[0])
    unigram_p = ((unigram_counts + FIXED_UNIGRAM_ALPHA)
                 / (total_pairs + FIXED_UNIGRAM_ALPHA * m)).astype(np.float32)
    step_seconds["index"] = round(time.time() - t0, 2)
    log_line(log_path, f"index pairs={words.shape[0]}")
    print(f"[indexscale:{tag}] indeks çiftleri={words.shape[0]} "
          f"({step_seconds['index']}s)")

    # ---- 4/6 k-means hiyerarşisi ----
    t0 = time.time()
    header(4, f"k-means bölgeleri (n_clusters={FIXED_N_CLUSTERS}, dim={FIXED_DIM})")
    emb = word_embeddings(m, FIXED_DIM)
    _labels, centroids, members = cluster_words(emb, FIXED_N_CLUSTERS)
    step_seconds["kmeans"] = round(time.time() - t0, 2)
    log_line(log_path, f"kmeans {step_seconds['kmeans']}s regions={len(members)}")
    print(f"[indexscale:{tag}] k-means bitti ({step_seconds['kmeans']}s)")

    model = JumpModel(
        emb=emb, centroids=centroids, members=members,
        follower_mat=follower_mat,
        row_denom=row_denominators(follower_mat, FIXED_FOLLOWER_ALPHA, m),
        alpha=FIXED_FOLLOWER_ALPHA, unigram_p=unigram_p,
        ctx_k=FIXED_CTX_K, top_m=FIXED_TOP_M,
        n_clusters_use=min(FIXED_TOP_R, len(members)),
        temperature=FIXED_TEMPERATURE, ctx_decay=FIXED_CTX_DECAY,
        uni_mix=FIXED_UNI_MIX,
    )

    # ---- 5/6 test değerlendirme (TEK; parametre taraması YOK) ----
    t0 = time.time()
    header(5, "TEST teacher-force PPL (tek evaluation; "
              + (f"ilk {max_eval_sentences} cümle [DUMAN]"
                 if max_eval_sentences is not None else "tam test split") + ")")
    test_ppl, test_tok, test_eval_s = evaluate_teacher_force(
        model, test_ids, log_every=10000, log_path=log_path,
        max_sentences=max_eval_sentences)
    step_seconds["test_eval"] = round(time.time() - t0, 2)
    log_line(log_path, f"TEST PPL={test_ppl:.4f} tokens={test_tok} "
                       f"eval_seconds={test_eval_s:.1f}")
    print(f"[indexscale:{tag}] TEST PPL={test_ppl:.4f} tokens={test_tok} "
          f"({test_eval_s:.1f}s)")

    val_ppl: Optional[float] = None
    val_tok: Optional[int] = None
    if eval_val:
        t0 = time.time()
        # Denetim düzeltmesi (KÜÇÜK): TEST ve VAL ikisi de header(5, ...)
        # basıyordu → logda iki ayrı "5/6" adımı. VAL'e alt-adım numarası:
        # "5b/6" (ana adım 5 = değerlendirme; VAL referans geçişi).
        header("5b", "VAL teacher-force PPL (referans; seçim yapılmaz)")
        val_ppl, val_tok, val_eval_s = evaluate_teacher_force(
            model, val_ids, log_every=10000, log_path=log_path,
            max_sentences=max_eval_sentences)
        step_seconds["val_eval"] = round(time.time() - t0, 2)
        log_line(log_path, f"VAL PPL={val_ppl:.4f} tokens={val_tok} "
                           f"eval_seconds={val_eval_s:.1f}")
        print(f"[indexscale:{tag}] VAL PPL={val_ppl:.4f} tokens={val_tok}")

    # ---- 6/6 örnek üretim + genmetrics ----
    t0 = time.time()
    header(6, f"örnek üretim (val, {gen_n} bağlam × GREEDY+SAMPLE × "
              f"{gen_tokens} token) + genmetrics ölçümü")
    val_texts = [s for s in val if len(tokenize(s)) > 0]
    lines = generate_samples(
        model, val_texts, vocab, itos, n_samples=gen_n,
        n_tokens=gen_tokens, sample_temperature=sample_temperature)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    header_line = (f"# indexscale samples — tag={tag} index_size={index_size} "
                   f"seed={SEED} ctx_k={FIXED_CTX_K} top_r={FIXED_TOP_R} "
                   f"top_m={FIXED_TOP_M} sample_T={sample_temperature} "
                   f"{gen_tokens} token\n")
    samples_path.write_text(header_line + "\n".join(lines) + "\n",
                            encoding="utf-8")
    gen_payload: Dict[str, object] = {
        "tag": tag,
        "index_size": index_size,
        "samples_path": str(samples_path),
        **score_samples_file(samples_path),
    }
    genmetrics_path.parent.mkdir(parents=True, exist_ok=True)
    genmetrics_path.write_text(
        json.dumps(gen_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    step_seconds["samples"] = round(time.time() - t0, 2)
    log_line(log_path, f"samples -> {samples_path}")
    log_line(log_path, f"genmetrics -> {genmetrics_path}")
    print(f"[indexscale:{tag}] örnekler -> {samples_path}")

    total = round(time.time() - t_start, 2)
    payload: Dict[str, object] = {
        "study": "indexscale",
        "tag": tag,
        "index_size_requested": index_size,
        "index_sentences_actual": len(index_texts),
        "seed": SEED,
        "corpus": str(corpus),
        "corpus_sentences": len(texts),
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "index_source": "train split'in ilk N cümlesi (seed=42 shuffle sonrası ön ek)",
        "bpe_used": False,
        "params_fixed_from_closed_column": {
            "source": "logs/metrics_indexlm_phase2.json (fixed_params + selected v2/top_r=8)",
            "dim": FIXED_DIM, "n_clusters": FIXED_N_CLUSTERS,
            "ctx_k": FIXED_CTX_K, "top_r": FIXED_TOP_R, "top_m": FIXED_TOP_M,
            "temperature": FIXED_TEMPERATURE,
            "follower_alpha": FIXED_FOLLOWER_ALPHA,
            "uni_mix": FIXED_UNI_MIX, "ctx_decay": FIXED_CTX_DECAY,
            "unigram_alpha": FIXED_UNIGRAM_ALPHA,
            "min_freq": FIXED_MIN_FREQ,
            "sample_temperature": sample_temperature,
        },
        "params_selected_on_val": False,
        "vocab_size": len(vocab),
        "symbol_space": m,
        "index_pairs": int(words.shape[0]),
        "max_eval_sentences": max_eval_sentences,
        "test_ppl": test_ppl,
        "test_tokens": test_tok,
        "test_eval_seconds": round(test_eval_s, 2),
        "val_ppl": val_ppl,
        "val_tokens": val_tok,
        "step_seconds": step_seconds,
        "total_seconds": total,
        "samples_path": str(samples_path),
        "genmetrics_path": str(genmetrics_path),
        "genmetrics": gen_payload,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    log_line(log_path, f"done in {total}s; test_ppl={test_ppl:.4f} "
                       f"(index_size={index_size})")
    print(f"[indexscale:{tag}] metrics -> {metrics_path} (toplam {total}s)")
    return payload


def main() -> None:
    """CLI: --index-size ve --tag zorunlu; tam koşu shell script'inden."""
    ap = argparse.ArgumentParser(
        description="indexscale — indeks ölçekleme eğrisi tek boyut noktası")
    ap.add_argument("--index-size", type=int, required=True,
                    help="İndeks boyutu: train split'in ilk N cümlesi "
                         "(§4.1 tavanı: 1,200,000)")
    ap.add_argument("--tag", type=str, required=True,
                    help="Çıktı dosya eki (ör. 50k, 200k, 1200k, smoke)")
    ap.add_argument("--corpus", type=Path, default=DATA_PATH)
    ap.add_argument("--eval-val", action="store_true",
                    help="Referans val PPL'i de hesapla (seçim yapılmaz)")
    ap.add_argument("--max-eval-sentences", type=int, default=None,
                    help="YALNIZ duman testi: değerlendirmeyi ilk N cümleyle "
                         "kısalt; tam koşuda kullanılmaz")
    ap.add_argument("--gen-n", type=int, default=8)
    ap.add_argument("--gen-tokens", type=int, default=30)
    ap.add_argument("--sample-temperature", type=float,
                    default=FIXED_SAMPLE_TEMP)
    args = ap.parse_args()
    run_pipeline(
        index_size=args.index_size, tag=args.tag, corpus=args.corpus,
        eval_val=args.eval_val, max_eval_sentences=args.max_eval_sentences,
        gen_n=args.gen_n, gen_tokens=args.gen_tokens,
        sample_temperature=args.sample_temperature)


if __name__ == "__main__":
    main()
