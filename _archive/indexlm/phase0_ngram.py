#!/usr/bin/env python3
"""indexlm Faz 0 — n-gram tabanı (unigram/bigram/trigram, iç içe interpolasyon).

Yöntem kararı (gerekçe): Jelinek-Mercer iç içe interpolasyon seçildi, saf
backoff değil. Sebep: backoff'ta nadir bağlamlarda model tek bir alt-dereceye
düşer ve bağlam bilgisi tamamen kaybolur; interpolasyonda her bağlam
olasılığının bir kısmı her zaman alt-derecelere aittir, PPL daha düzgün ve
alpha tek parametreyle ayarlanabilir.

Model: P(w | w_{i-n+1..i-1}) iç içe (k=1'den n-1'e yüksilerek):
    p_k(w|son k bağlam) = (c(bağlam_k, w) + alpha * p_{k-1}) / (c(bağlam_k) + alpha)
    p_0(w)              = (c(w) + alpha) / (N + alpha * (V+1))
V+1: UNK sembolü (test'te görünen, train vocab'ında olmayan kelimeler id=V
ile sayılır; sayacı sıfırdır, olasılık alt-derecelere düşer).

Sayaç anahtarları tamsayı kodlamalı (key = key*M + sembol, M=V+1): 200K
koşuda tuple-anahtarlı dict'in bellek yükünden kaçınmak için.

Veri: data/turkish_sentences.txt, AGENTS.md §4.1 bölmesi (seed=42, 80/10/10).
Test yalnız teacher-force PPL için kullanılır. CPU, saf Python.

Koşum:
    python3 indexlm/phase0_ngram.py --max-texts 20000   # duman
    python3 indexlm/phase0_ngram.py                     # tam 200K
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common import (
    DATA_PATH,
    SEED,
    build_vocab,
    load_sentences,
    log_line,
    split_80_10_10,
    tokenize,
)

REPO = Path(__file__).resolve().parent.parent
LOG_PATH = REPO / "logs" / "run_indexlm_phase0.log"
METRICS_PATH = REPO / "logs" / "metrics_indexlm_phase0.json"
VAL_LOG_PATH = REPO / "logs" / "run_indexlm_phase0_val.log"
VAL_METRICS_PATH = REPO / "logs" / "metrics_indexlm_phase0_val.json"

# alpha ızgarası: yalnız VAL split üzerinde taranır (AGENTS §4.1 — test
# hyperparametre seçimi için ASLA kullanılmaz).
ALPHA_GRID = [10.0, 25.0, 50.0, 100.0]


def count_ngrams(ids: List[List[int]], n: int, m: int) -> Dict[int, int]:
    """Corpus'tan n-li grup sayacı üretir; anahtarlar tamsayı kodlu.

    Kodlama: key = ((s0*M + s1)*M + ... + s_{n-1}), M = vocab+1 (UNK dahil).
    Kayan pencere ile her adımda en eski sembol atılır (key %= M^(n-1)).

    Args:
        ids: Encode edilmiş cümleler (id listeleri).
        n: N-gram derecesi (n>=1).
        m: Sembol uzayı boyutu (vocab_size + 1).
    """
    counts: Dict[int, int] = defaultdict(int)
    mod = m ** (n - 1)
    for seq in ids:
        key = 0
        for i, s in enumerate(seq):
            if i >= n:
                key %= mod
            key = key * m + s
            if i >= n - 1:
                counts[key] += 1
    return dict(counts)


def build_models(
    train_ids: List[List[int]], n: int, m: int
) -> Tuple[Dict[int, Dict[int, int]], int]:
    """1..n dereceleri için sayaç tabloları + toplam token sayısı.

    Returns:
        (models, total): models[derece][anahtar] = sayı; total = token sayısı.
    """
    models: Dict[int, Dict[int, int]] = {}
    for k in range(1, n + 1):
        models[k] = count_ngrams(train_ids, k, m)
    total = sum(models[1].values())
    return models, total


def recursive_p(
    w: int,
    ctx: Tuple[int, ...],
    models: Dict[int, Dict[int, int]],
    n: int,
    m: int,
    alpha: float,
    total_tokens: int,
) -> float:
    """p(w | ctx) Jelinek-Mercer iç içe interpolasyonu (döngüsel, memo'suz).

    ctx sondan başa doğru kısaltılır; k=1..min(n-1, len(ctx)) adımlarında
    p yükseltilir. ctx boşsa veya n<=1 ise taban unigram döner.
    """
    if not ctx or n <= 1:
        return (models[1].get(w, 0) + alpha) / (total_tokens + alpha * m)
    smax = min(n - 1, len(ctx))
    # skey[j]: ctx'in SON j sembolünün ileri sıralı tamsayı anahtarı
    # (count_ngrams ile aynı kodlama: key = s0*m^(j-1) + ... + s_{j-1})
    skey = [0] * (smax + 1)
    pw = 1
    for j in range(1, smax + 1):
        skey[j] = ctx[-j] * pw + skey[j - 1]
        pw *= m
    p = (models[1].get(w, 0) + alpha) / (total_tokens + alpha * m)
    for k in range(1, smax + 1):
        num = models[k + 1].get(skey[k] * m + w, 0)
        den = models[k].get(skey[k], 0)
        p = (num + alpha * p) / (den + alpha)
    return p


def log_likelihood(
    test_ids: List[List[int]],
    models: Dict[int, Dict[int, int]],
    n: int,
    m: int,
    alpha: float,
    total_tokens: int,
) -> Tuple[float, int]:
    """Teacher-force toplam log-olassılık + skorlanan token sayısı."""
    total_ll = 0.0
    total_tok = 0
    for seq in test_ids:
        for i, w in enumerate(seq):
            ctx = tuple(seq[max(0, i - n + 1):i])
            p = recursive_p(w, ctx, models, n, m, alpha, total_tokens)
            total_ll += math.log(max(p, 1e-12))
            total_tok += 1
    return total_ll, total_tok


def select_alpha(
    val_ids: List[List[int]],
    models: Dict[int, Dict[int, int]],
    n: int,
    m: int,
    total_tokens: int,
    grid: List[float] = ALPHA_GRID,
) -> Tuple[float, Dict[float, float]]:
    """alpha ızgarasını YALNIZ val split üzerinde tarar; en iyiyi döner.

    Returns:
        (en_iyi_alpha, {alpha: val_PPL}) — her aday val PPL'i ile loglanır
        ('SELECT[...]' başlıklı satırlar VAL_LOG_PATH'e yazılır). Test
        split'e bu fonksiyondan asla dokunulmaz (AGENTS §4.1).
    """
    best_alpha, best_ppl = grid[0], float("inf")
    scan: Dict[float, float] = {}
    for alpha in grid:
        ll, tok = log_likelihood(val_ids, models, n, m, alpha, total_tokens)
        ppl = math.exp(-ll / tok)
        scan[alpha] = ppl
        log_line(VAL_LOG_PATH,
                 f"SELECT[phase0 alpha={alpha:g}] val PPL(n={n})={ppl:.4f} "
                 f"tokens={tok}")
        print(f"[phase0] SELECT alpha={alpha:g} val PPL={ppl:.4f}")
        if ppl < best_ppl:
            best_alpha, best_ppl = alpha, ppl
    log_line(VAL_LOG_PATH,
             f"SELECT[phase0 best] alpha={best_alpha:g} "
             f"val_PPL(n={n})={best_ppl:.4f}")
    return best_alpha, scan


def main() -> None:
    """Faz 0 akışı: yükle → böl → say → (val'de alpha seç) → test → JSON."""
    ap = argparse.ArgumentParser(description="indexlm Faz 0 n-gram tabanı")
    ap.add_argument("--max-texts", type=int, default=None,
                    help="Corpus'u bu sayıyla sınırla (duman testi)")
    ap.add_argument("--n", type=int, default=3, help="Maks n-gram derecesi")
    ap.add_argument("--alpha", type=float, default=50.0,
                    help="alpha; --no-select verilirse bu sabit kullanılır, "
                         "aksi halde VAL ızgarasından seçilir (select_alpha)")
    ap.add_argument("--min-freq", type=int, default=2,
                    help="Vocab'e girmek için minimum frekans")
    ap.add_argument("--no-select", action="store_true",
                    help="Val taramasını atla, --alpha'yı sabit kullan")
    args = ap.parse_args()

    t0 = time.time()
    log_line(LOG_PATH, f"=== phase0_ngram start n={args.n} alpha={args.alpha} "
                       f"select={not args.no_select} "
                       f"max_texts={args.max_texts} min_freq={args.min_freq} ===")
    print(f"[phase0] corpus: {DATA_PATH}")
    texts = load_sentences(DATA_PATH, max_texts=args.max_texts)
    train, val, test = split_80_10_10(texts, seed=SEED)
    print(f"[phase0] split: train={len(train)} val={len(val)} test={len(test)}")
    log_line(LOG_PATH, f"split train={len(train)} val={len(val)} test={len(test)}")

    vocab, _ = build_vocab(train, min_freq=args.min_freq)
    vocab_size = len(vocab)
    m = vocab_size + 1  # UNK dahil sembol uzayı
    print(f"[phase0] vocab={vocab_size} (min_freq={args.min_freq}, m={m})")
    log_line(LOG_PATH, f"vocab={vocab_size} m={m}")

    unk = vocab_size
    enc = lambda s: [vocab.get(t, unk) for t in tokenize(s)]  # noqa: E731
    train_ids = [enc(s) for s in train]
    val_ids = [enc(s) for s in val]
    test_ids = [enc(s) for s in test]

    models, total_tokens = build_models(train_ids, args.n, m)
    t_build = time.time() - t0
    print(f"[phase0] sayaçlar kuruldu ({t_build:.1f} s, toplam token={total_tokens})")
    log_line(LOG_PATH, f"counters built in {t_build:.1f}s total_tokens={total_tokens}")

    val_scan: Dict[str, float] = {}
    if args.no_select:
        alpha = args.alpha
        log_line(LOG_PATH, f"alpha={alpha:g} (sabit, --no-select)")
    else:
        log_line(VAL_LOG_PATH, f"=== phase0 val-selection start "
                               f"n={args.n} grid={ALPHA_GRID} ===")
        alpha, scan = select_alpha(val_ids, models, args.n, m, total_tokens)
        val_scan = {f"val_ppl_alpha_{a:g}": p for a, p in scan.items()}
        print(f"[phase0] seçilen alpha={alpha:g} (val)")
        log_line(LOG_PATH, f"val-selection: alpha={alpha:g} "
                           f"(ızgara {ALPHA_GRID}, bkz. "
                           f"{VAL_LOG_PATH.name})")

    results: Dict[str, float] = {}
    uniform_ppl = float(m)  # uniform PPL = sembol uzayı = exp(ln m)
    for n_eval in range(1, args.n + 1):
        ll, tok = log_likelihood(test_ids, models, n_eval, m, alpha,
                                 total_tokens)
        ppl = math.exp(-ll / tok)
        results[f"ppl_n{n_eval}"] = ppl
        print(f"[phase0] n={n_eval} test PPL={ppl:.4f} (tokens={tok})")
        log_line(LOG_PATH, f"alpha={alpha:g} n={n_eval} test PPL={ppl:.4f} tokens={tok}")

    payload = {
        "phase": 0,
        "model": "indexlm n-gram Jelinek-Mercer interpolation",
        "seed": SEED,
        "n": args.n,
        "alpha": alpha,
        "alpha_selected_on_val": not args.no_select,
        "val_alpha_scan": val_scan,
        "min_freq": args.min_freq,
        "max_texts": args.max_texts,
        "vocab_size": vocab_size,
        "symbol_space": m,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "uniform_ppl": uniform_ppl,
        "total_train_tokens": total_tokens,
        **results,
        "build_seconds": round(t_build, 2),
        "total_seconds": round(time.time() - t0, 2),
        "data_path": str(DATA_PATH),
    }
    out_metrics = VAL_METRICS_PATH
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"[phase0] metrics -> {out_metrics}")
    log_line(LOG_PATH, f"done in {payload['total_seconds']}s; "
                       f"alpha={alpha:g} uniform={uniform_ppl:.1f} "
                       + " ".join(f"{k}={v:.4f}" for k, v in results.items()))


if __name__ == "__main__":
    main()
