#!/usr/bin/env python3
"""indexlm Faz 4 — gömme + hiperparametre BİRLİKTE val-seçimi (confounder kapatma).

Açık confounder (Faz 3 raporu): T=0.1 / uni_mix=0.2 / f_alpha=0.0001
rastgele-projeksiyon geometrisine göre Faz 1 val'inde ayarlanmıştı
(`phase3_jump.py` FIXED_* sabitleri). Kalabalık öğrenilmiş uzayda
(mean_cos 0.2035 — `logs/run_indexlm_phase3.log:42`) softmax(-d²/T)
çekirdeği farklı davranıyor olabilir; Faz 3'ün 1568.25'ü "hiperparametre
yeni geometriye uymuyor" açıklamasını eliyordu.

Bu faz: AYNI ızgara İKİ gömme hattında da taranır.
  A) learned — Faz 3 gömme hattı birebir (BPE 8000 parça, d=64, pool=4,
     next-word LM, seed=42, YALNIZ train split; `phase3_jump` import edilir).
  B) random — Faz 2 gömme hattı (`phase1_jump.word_embeddings`, 128-d,
     seed=42). ÇAPRAZ KONTROL: rastgele gömme kendi geometrisinde en iyi
     hâliyle bile bu ızgarada Faz 3/öğrenilmiş bölümle aynı standarta
     mı düşüyor? Tek koşuda yanıtlanır.

Izgara (DAR — 17 aday ≤18 bütçe; kullanıcı spesifikasyonu):
  top_r ∈ {2,4,8} × T ∈ {0.05,0.1,0.3,1.0,3.0}
  × uni_mix ∈ {0.2,0.4} × f_alpha ∈ {0.0001,0.001}
  ctx_decay=0.1 sabit (README gerekçesi: Faz 1 val seçiminde sabitti,
  zıplama-zayıflama ölçeği gömme boyutundan bağımsız kalmalı).
Not: spesifikasyondaki 3×5×2×2=60 tam çapraz ürün ≤18 bütçesini aştığı
için kullanıcı talimatı gereği ("aşarsa ızgarayı rapor edip daralt")
düşürüldü: 17 = tam {top_r}×{T} (15) + tekli değişimler uni_mix=0.4 ve
f_alpha=0.001 (temel: top_r=2, T=0.1, uni_mix=0.2, f_alpha=0.0001 tam
blokta zaten var). Bu liste A ve B'de AYNI — adaylar gömme hattı arasında
birebir karşılaştırılabilir.

Protokol: seçim YALNIZ TAM val (331598 token); her bölümün seçimi test'ten
ÖNCE; test iki bölümde de TEK koşu. Teacher-force PPL faz0-3 ile aynı
split/tokenizer/UNK-id/formül → doğrudan karşılaştırılabilir.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from common import (
    DATA_PATH,
    SEED,
    build_vocab,
    load_sentences,
    log_line,
    split_80_10_10,
    tokenize,
)
from phase1_jump import (
    build_follower_matrix,
    build_index,
    cluster_words,
    evaluate_teacher_force,
    row_denominators,
    word_embeddings,
)
from phase2_jump import (
    V2_TOP_M,
    Phase2Model,
    generate_phase2_samples,
)
from phase3_jump import (
    BPE_VOCAB_LIMIT,
    POOL_W,
    SEQ_LEN,
    UNK_PIECE_ID,
    copy_bpe,
    compose_word_embeddings,
    encode_train_positions,
    encode_words_bpe,
    load_bpeTokenizer,
    restrict_bpe_vocab,
    train_next_word_lm,
)

REPO = Path(__file__).resolve().parent.parent
LOG_PATH = REPO / "logs" / "run_indexlm_phase4.log"
METRICS_PATH = REPO / "logs" / "metrics_indexlm_phase4.json"
SAMPLES_PATH = REPO / "indexlm" / "results" / "phase4_samples.txt"

# Ortak sabitler (faz1/2/3 ile aynı sembol uzayı + faz3 LM sabitleri)
FIXED_N_CLUSTERS = 512
FIXED_CTX_K = 3
FIXED_CTX_DECAY = 0.1
FIXED_ALPHA = 1.0
FIXED_MIN_FREQ = 2
RANDOM_DIM = 128  # faz1/2 rastgele projeksiyon boyutu

# ---- Birlikte ızgara (30 aday; A ve B aynı liste) ----
TOP_R_GRID = [2, 4, 8]
TEMP_GRID = [0.05, 0.1, 0.3, 1.0, 3.0]
UNIMIX_GRID = [0.2, 0.4]
FALPHA_GRID = [0.0001, 0.001]
BASE_PARAMS: Dict[str, float] = {
    "top_r": 2, "temperature": 0.1, "uni_mix": 0.2,
    "f_alpha": 0.0001, "ctx_decay": FIXED_CTX_DECAY,
}


def build_grid() -> List[Dict[str, float]]:
    """Birlikte ızgara: tam {top_r}×{T} + tekli değişimler (temel hariç).

    Returns:
        17 benzersiz aday (≤18 spesifikasyon bütçesi): 15 tam blok +
        uni_mix=0.4 + f_alpha=0.001 (teklikler BASE_PARAMS değerlerini
        tekrarlamaz). Sıra deterministik: tam blok önce (top_r, T sıralı),
        teklikler sonra.
    """
    grid: List[Dict[str, float]] = []
    for top_r in TOP_R_GRID:
        for temp in TEMP_GRID:
            row = dict(BASE_PARAMS)
            row["top_r"] = top_r
            row["temperature"] = temp
            grid.append(row)
    for unimix in UNIMIX_GRID:
        if unimix == BASE_PARAMS["uni_mix"]:
            continue
        row = dict(BASE_PARAMS)
        row["uni_mix"] = unimix
        grid.append(row)
    for falpha in FALPHA_GRID:
        if falpha == BASE_PARAMS["f_alpha"]:
            continue
        row = dict(BASE_PARAMS)
        row["f_alpha"] = falpha
        grid.append(row)
    assert len(grid) == 17, f"ızgara boyutu beklenmedik: {len(grid)}"
    return grid


def build_learned_embeddings(
    train: List[str], itos: List[str], lr: float, epochs: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Faz 3 gömme hattı birebir (aynı seed=42, aynı LM eğitimi).

    Returns:
        (emb (m,64) L2-normalize, meta dict — json'a gömülür)
    """
    bpe_path, bpe_sha = copy_bpe()
    log_line(LOG_PATH, f"[learned] bpe copy -> {bpe_path} sha256:{bpe_sha}")
    tokenizer = load_bpeTokenizer(bpe_path)
    kept, total_pieces = restrict_bpe_vocab(tokenizer, train, BPE_VOCAB_LIMIT)
    log_line(LOG_PATH, f"[learned] bpe kept={len(kept)} "
                       f"train_pieces={int(total_pieces)} "
                       f"(bpe_limit={BPE_VOCAB_LIMIT}, faz3 ile aynı)")
    ctx, tgt = encode_train_positions(tokenizer, kept, train)
    weights, losses, lm_seconds = train_next_word_lm(
        ctx, tgt, vocab_rows=max(tokenizer.get_vocab().values()) + 1,
        epochs=epochs, lr=lr, log_path=LOG_PATH)
    pieces = encode_words_bpe(tokenizer, kept, itos)
    emb = compose_word_embeddings(
        weights, itos + ["<unk-word>"], pieces + [[]], UNK_PIECE_ID)
    meta: Dict[str, object] = {
        "source": "bpe_next_word_lm (phase3 hat birebir)",
        "bpe_sha256_16": bpe_sha,
        "bpe_vocab_kept": len(kept),
        "train_pieces": int(total_pieces),
        "lm_positions": int(ctx.shape[0]),
        "lm_seconds": round(lm_seconds, 2),
        "epochs": epochs, "lr": lr, "train_losses": losses,
    }
    return emb, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="indexlm Faz 4 birlikte seçim")
    ap.add_argument("--max-texts", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--gen-n", type=int, default=8)
    ap.add_argument("--skip-random", action="store_true",
                    help="yalnız learned bölümü (hata ayıklama)")
    args = ap.parse_args()

    t0 = time.time()
    log_line(LOG_PATH, f"=== phase4_joint start max_texts={args.max_texts} "
                       f"epochs={args.epochs} lr={args.lr} ===")
    texts = load_sentences(DATA_PATH, max_texts=args.max_texts)
    train, val, test = split_80_10_10(texts, seed=SEED)
    vocab, itos = build_vocab(train, min_freq=FIXED_MIN_FREQ)
    m = len(vocab) + 1
    unk = len(vocab)
    enc = lambda s: [vocab.get(t, unk) for t in tokenize(s)]  # noqa: E731
    train_ids = [enc(s) for s in train]
    val_ids = [enc(s) for s in val]
    test_ids = [enc(s) for s in test]
    val_texts = [s for s in val if len(tokenize(s)) > 0]
    log_line(LOG_PATH, f"split train={len(train)} val={len(val)} test={len(test)} "
                       f"vocab={len(vocab)} m={m}")
    print(f"[phase4] split: train={len(train)} val={len(val)} test={len(test)}, m={m}")

    grid = build_grid()
    log_line(LOG_PATH, f"grid={len(grid)} adayi (tam {len(TOP_R_GRID) * len(TEMP_GRID)}"
                       f" + uni_mix {len(UNIMIX_GRID)} + f_alpha {len(FALPHA_GRID)})")

    def shared_parts(emb: np.ndarray, n_clusters: int) -> Tuple:
        """Gömme-bağımlı paylaşımlar: k-means + takipçi + unigram.

        NOT (Faz 4 hata düzeltmesi): rden BURADA HESAPLANMAZ — payda,
        adayın kendi f_alpha'sı ile make_model içinde kurulur. İlk
        koşuda FIXED_ALPHA=1.0 ile paylaşılırken taban bileşeni
        (w*alpha/row_denom, phase2_jump.py:254-257) ~10^4 kat ezilmiş
        ve iki bölümün PPL'i de çöpe gitmişti (bkz. logs/run_indexlm_phase4.log,
        ikinci '=== phase4_joint start' başlığı).
        """
        words_arr, followers = build_index(train_ids)
        fmat = build_follower_matrix(words_arr, followers, m)
        uc = np.bincount(np.asarray(followers, dtype=np.int64),
                         minlength=m).astype(np.float64)
        uni = ((uc + FIXED_ALPHA)
               / (float(words_arr.shape[0]) + FIXED_ALPHA * m)).astype(np.float32)
        labels, centroids, members = cluster_words(emb, n_clusters)
        return words_arr, fmat, uni, centroids, members

    def make_model(params: Dict[str, float], emb: np.ndarray,
                   parts: Tuple) -> Phase2Model:
        words_arr, fmat, uni, centroids, members = parts
        # f_alpha: model içi taban ağırlığı VE payda AYNI alpha ile
        # (faz2_jump.py:428-429 / phase3_jump.py:367-368 konvanansı)
        rden = row_denominators(fmat, params["f_alpha"], m)
        return Phase2Model(
            emb=emb, centroids=centroids, members=members, follower_mat=fmat,
            row_denom=rden, alpha=params["f_alpha"], unigram_p=uni,
            ctx_k=FIXED_CTX_K, temperature=params["temperature"],
            ctx_decay=params["ctx_decay"], uni_mix=params["uni_mix"],
            per_position=False, use_idf=False, sent_thr=None,
            n_clusters_use=int(params["top_r"]), top_m=V2_TOP_M)

    results: Dict[str, object] = {}

    # ---- Bölüm A: öğrenilmiş gömme (faz3 hattı birebir) ----
    tA = time.time()
    emb_learned, learned_meta = build_learned_embeddings(train, itos,
                                                         args.lr, args.epochs)
    print(f"[phase4] learned gömme hazır ({time.time() - tA:.1f} s)")
    partsA = shared_parts(emb_learned, FIXED_N_CLUSTERS)
    log_line(LOG_PATH, f"[learned] embeddings+kmeans hazır "
                       f"({time.time() - tA:.1f} s toplam)")

    scanA: List[Dict[str, object]] = []
    bestA: Dict[str, object] | None = None
    for gi, params in enumerate(grid):
        model = make_model(params, emb_learned, partsA)
        ppl, tok_n, es = evaluate_teacher_force(
            model, val_ids, log_every=10**9, log_path=LOG_PATH)
        row = dict(params)
        row.update({"val_ppl": ppl, "val_tokens": tok_n,
                    "eval_seconds": round(es, 1)})
        scanA.append(row)
        log_line(LOG_PATH, f"SELECT[phase4 learned #{gi + 1}/{len(grid)}] "
                           f"top_r={params['top_r']} T={params['temperature']} "
                           f"uni_mix={params['uni_mix']} f_alpha={params['f_alpha']} "
                           f"val PPL={ppl:.4f} tokens={tok_n}")
        print(f"[phase4-A] #{gi + 1}/17 top_r={params['top_r']} "
              f"T={params['temperature']} um={params['uni_mix']} "
              f"fa={params['f_alpha']} val={ppl:.4f}")
        if bestA is None or ppl < float(str(bestA["val_ppl"])):
            bestA = row
    assert bestA is not None
    log_line(LOG_PATH, f"SELECT[phase4 learned best] val_PPL="
                       f"{float(str(bestA['val_ppl'])):.4f} top_r={bestA['top_r']} "
                       f"T={bestA['temperature']} uni_mix={bestA['uni_mix']} "
                       f"f_alpha={bestA['f_alpha']}")
    print(f"[phase4-A] EN İYİ: {bestA}")

    modelA = make_model(bestA, emb_learned, partsA)
    pplA, tokA, evalA_s = evaluate_teacher_force(
        modelA, test_ids, log_path=LOG_PATH)
    print(f"[phase4-A] TEST PPL={pplA:.4f} (tokens={tokA}, {evalA_s:.1f} s)")
    log_line(LOG_PATH, f"TEST[learned] PPL={pplA:.4f} tokens={tokA} "
                       f"eval_seconds={evalA_s:.1f}")

    # ---- Bölüm B: rastgele projeksiyon gömme (çapraz kontrol) ----
    scanB: List[Dict[str, object]] = []
    bestB: Dict[str, object] | None = None
    pplB = tokB = evalB_s = None
    modelB = None
    if not args.skip_random:
        tB = time.time()
        emb_random = word_embeddings(m, RANDOM_DIM)
        partsB = shared_parts(emb_random, FIXED_N_CLUSTERS)
        log_line(LOG_PATH, f"[random] embeddings+kmeans hazır "
                           f"({time.time() - tB:.1f} s)")
        for gi, params in enumerate(grid):
            model = make_model(params, emb_random, partsB)
            ppl, tok_n, es = evaluate_teacher_force(
                model, val_ids, log_every=10**9, log_path=LOG_PATH)
            row = dict(params)
            row.update({"val_ppl": ppl, "val_tokens": tok_n,
                        "eval_seconds": round(es, 1)})
            scanB.append(row)
            log_line(LOG_PATH, f"SELECT[phase4 random #{gi + 1}/{len(grid)}] "
                               f"top_r={params['top_r']} T={params['temperature']} "
                               f"uni_mix={params['uni_mix']} f_alpha={params['f_alpha']} "
                               f"val PPL={ppl:.4f} tokens={tok_n}")
            print(f"[phase4-B] #{gi + 1}/17 top_r={params['top_r']} "
                  f"T={params['temperature']} um={params['uni_mix']} "
                  f"fa={params['f_alpha']} val={ppl:.4f}")
            if bestB is None or ppl < float(str(bestB["val_ppl"])):
                bestB = row
        assert bestB is not None
        log_line(LOG_PATH, f"SELECT[phase4 random best] val_PPL="
                           f"{float(str(bestB['val_ppl'])):.4f} top_r={bestB['top_r']} "
                           f"T={bestB['temperature']} uni_mix={bestB['uni_mix']} "
                           f"f_alpha={bestB['f_alpha']}")
        print(f"[phase4-B] EN İYİ: {bestB}")
        modelB = make_model(bestB, emb_random, partsB)
        pplB, tokB, evalB_s = evaluate_teacher_force(
            modelB, test_ids, log_path=LOG_PATH)
        print(f"[phase4-B] TEST PPL={pplB:.4f} (tokens={tokB}, {evalB_s:.1f} s)")
        log_line(LOG_PATH, f"TEST[random] PPL={pplB:.4f} tokens={tokB} "
                           f"eval_seconds={evalB_s:.1f}")

    # ---- Örnekler: seçilen LEARNED aday, faz2/faz3 ile aynı 8 bağlam ----
    samples = generate_phase2_samples(
        modelA, val_texts, vocab, itos, n_samples=args.gen_n)
    SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# phase4 samples — birlikte-seçilen LEARNED gömme "
              f"(top_r={bestA['top_r']} T={bestA['temperature']} "
              f"uni_mix={bestA['uni_mix']} f_alpha={bestA['f_alpha']}) "
              f"seed={SEED} 30 token, greedy + T=0.8 sample\n")
    SAMPLES_PATH.write_text(header + "\n".join(samples) + "\n",
                            encoding="utf-8")
    print(f"[phase4] örnekler -> {SAMPLES_PATH}")

    payload = {
        "phase": 4,
        "model": "birlikte val-seçimi (gömme × hiperparametre), "
                 "öğrenilmiş + rastgele çapraz kontrol",
        "seed": SEED,
        "grid_size": len(grid),
        "grid": grid,
        "base_params": BASE_PARAMS,
        "ctx_decay": FIXED_CTX_DECAY,
        "fixed_params": {
            "n_clusters": FIXED_N_CLUSTERS, "ctx_k": FIXED_CTX_K,
            "top_m_v2": V2_TOP_M, "random_dim": RANDOM_DIM,
        },
        "learned": {
            "embedding": learned_meta,
            "selected": bestA,
            "val_scan": scanA,
            "test_ppl": pplA,
            "test_tokens": tokA,
            "eval_seconds": round(evalA_s, 2),
        },
        "random": {
            "selected": bestB,
            "val_scan": scanB,
            "test_ppl": pplB,
            "test_tokens": tokB,
            "eval_seconds": round(evalB_s, 2) if evalB_s is not None else None,
            "skipped": bool(args.skip_random),
        },
        "params_selected_on_val": True,
        "min_freq": FIXED_MIN_FREQ,
        "max_texts": args.max_texts,
        "vocab_size": len(vocab),
        "symbol_space": m,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "total_seconds": round(time.time() - t0, 2),
        "samples_path": str(SAMPLES_PATH),
        "data_path": str(DATA_PATH),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"[phase4] metrics -> {METRICS_PATH}")
    log_line(LOG_PATH, f"done in {payload['total_seconds']}s; "
                       f"test learned={pplA:.4f} random={pplB}")


if __name__ == "__main__":
    main()
