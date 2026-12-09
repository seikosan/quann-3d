#!/usr/bin/env python3
"""indexlm Faz 3 — öğrenilmiş gömme ile kök-neden testi.

Hipotez (tester, kanıtsız işaretlemişti): Faz 1/2'deki rastgele-projeksiyon
gömmeleri anlam taşımıyor; bu yüzden zıplama örnekleri gramer taklidi yapıp
anlam kopuyor ve zıplama zenginleştirmeleri PPL'anlam kazanmıyordu
(Faz 2: v2/top_r=8 test PPL 655.68 ≈ faz1 655.82; greedy <unk> döngüsü).

Bu faz hipotezi TEST eder: gömme kaynağını değiştir, diğer her şey AYNI.

Gömme kaynağı (seçilen aday — gerekçe rapor + bu docstring'de):
  Repo BPE'si (checkpoints/wiki_checkpoints_200k/wiki_bpe.json, 20K vocab,
  AGENTS §4.2 ortak referans; koşu başında indexlm/checkpoints/'e kopyalanır)
  + TRAIN split'te (%80, seed=42) eğitilen minik next-word LM:
    tems = son POOL_W token'ın gömme ortalaması (padding maskeli) →
    logits = tems @ E^T + bias (d=64, seq başına pozisyon başına örnek).
  Kelime gömmesi = kelimenin BPE parça gömmelerinin ortalaması, L2 normalize
  (faz1 konvanansı: normalize → softmax(-d²/T) semantiği korunur).
  Kelime parçası kalmıyorsa (hiç parça eşleşmedi) → <unk> parça gömmesi.

  Gerekçe (skip-gram alternatife karşı): BPE ortak referans zaten repoda
  mevcut ve morfolojik parçaları paylaşır (aynı kök/türetmiş kelimeler
  parça düzeyinde yakın gömme alır); ayrı skip-gram eğitmek ikinci bir
  kaynak + hiperparamre yığını demek. LM eğitimi YALNIZ train split ile;
  BPE sabit kaynak (tokenizer), split leakage yok (aynı corpus'tan ama
  AGENTS §4.2'nin kabul ettiği paylaşımlı referans).

Zıplama mekanizması faz2-v2 ile birebir aynı (Phase2Model, per_position=
Kapalı, top_m=V2_TOP_M=100, bölge-katmanı); top_r ∈ {2,4,8} TAM val'de
taranır (SELECT[...] satırları logs/run_indexlm_phase3.log), test seçimbasi
SONRA bir kez. Teacher-force protokolü faz0/1/2 ile aynı: aynı split, aynı
word tokenizer, aynı UNK id=m-1, aynı PPL formülü.

Sembol uzayı NOTU: kelime vocab faz0/1/2 ile aynı (min_freq=2, m=94897);
DEĞİŞEN tek şey gömme matrisinin içeriği. PPL doğrudan karşılaştırılabilir.

CPU ONLY — torch device=cpu (MPS kuyruğu meşgul). Deterministik:
torch.manual_seed(42) + sabit thread sayısı (THREADS); aynı ortamda
tekrarlanabilir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
)
from phase2_jump import (
    V2_TOP_M,
    Phase2Model,
    generate_phase2_samples,
)

REPO = Path(__file__).resolve().parent.parent
BPE_SRC = REPO / "checkpoints" / "wiki_checkpoints_200k" / "wiki_bpe.json"
BPE_COPY_DIR = REPO / "indexlm" / "checkpoints"
LOG_PATH = REPO / "logs" / "run_indexlm_phase3.log"
METRICS_PATH = REPO / "logs" / "metrics_indexlm_phase3.json"
SAMPLES_PATH = REPO / "indexlm" / "results" / "phase3_samples.txt"

# Gömme LM sabitleri (görev spesifikasyonu)
EMB_DIM = 64
POOL_W = 4          # next-word hedefi için gömme pool penceresi
SEQ_LEN = 10        # cümle başına örnek havuzu boyutu sınırı (dokümante)
BPE_VOCAB_LIMIT = 8000
PAD_ID = 0
EOS_ID = 1
UNK_PIECE_ID = 2
THREADS = 4         # torch CPU thread sabiti (tekrarlanabilirlik)

# Sabit ortak parametreler — Faz 1 val seçimi (metrics_indexlm_phase1_val.json)
FIXED_N_CLUSTERS = 512
FIXED_CTX_K = 3
FIXED_TEMPERATURE = 0.1
FIXED_FOLLOWER_ALPHA = 0.0001
FIXED_UNI_MIX = 0.2
FIXED_CTX_DECAY = 0.1
FIXED_ALPHA = 1.0
FIXED_MIN_FREQ = 2

# top_r ızgarası — TAM val'de taranır
GRID_TOP_R = [2, 4, 8]


def copy_bpe(dst_dir: Path = BPE_COPY_DIR) -> Tuple[Path, str]:
    """AGENTS §4.2: ortak BPE'yi koşunun kendi dizinine kopyala.

    Returns:
        (kopya yolu, sha256 ön eki)
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / BPE_SRC.name
    if not dst.exists():
        shutil.copyfile(BPE_SRC, dst)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
    return dst, digest


def load_bpeTokenizer(bpe_path: Path):
    """HF tokenizers Tokenizer nesnesi (encode_batch için)."""
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(bpe_path))


def restrict_bpe_vocab(
    tokenizer, train_texts: List[str], limit: int = BPE_VOCAB_LIMIT
) -> Tuple[set, int]:
    """Train frekansına göre BPE vocab'i 'limit'e indir.

    Özel tokenlar (<pad>=0, <eos>=1, <unk>=2) HER ZAMAN korunur; kalan
    slotlar train split'te en sık geçen parçalarla dolar. İndeks uzayı
    değişmez: kopyalanmamış parça id'leri embedding matrisinde hiç
    kullanılmaz (kelime gömmesi yalnız korunmuş parçalardan kurulur).

    Returns:
        (korunan id kümesi, train'de sayılan toplam parça)
    """
    vocab_tok = tokenizer.get_vocab()
    id_of = {t: i for t, i in vocab_tok.items()}
    counts: Dict[int, int] = {}
    batch_size = 2000
    for start in range(0, len(train_texts), batch_size):
        chunk = train_texts[start:start + batch_size]
        encs = tokenizer.encode_batch(chunk, add_special_tokens=False)
        for enc in encs:
            for pid in enc.ids:
                counts[pid] = counts.get(pid, 0) + 1
    kept = {PAD_ID, EOS_ID, UNK_PIECE_ID}
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    for pid, _ in ranked:
        if len(kept) >= limit:
            break
        kept.add(pid)
    total = sum(counts.values())
    return kept, total


def encode_train_positions(
    tokenizer, kept: set, train_texts: List[str],
    seq_len: int = SEQ_LEN, pool_w: int = POOL_W,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train cümlelerinden (bağlam-pencere, hedef) pozisyon dizileri üret.

    Her cümle BPE'ye çevrilir, korunmayan parça id'si <unk>'ya map edilir,
    cümle seq_len parçaya kırpılır. t≥1 pozisyonları için bağlam = t'yi
    takip eden POOL_W parça (sol padding, PAD_ID), hedef = parça t.

    Returns:
        (ctx (N, pool_w) int32, tgt (N,) int32)
    """
    ctx_list: List[List[int]] = []
    tgt_list: List[int] = []
    batch_size = 2000
    for start in range(0, len(train_texts), batch_size):
        chunk = train_texts[start:start + batch_size]
        encs = tokenizer.encode_batch(chunk, add_special_tokens=False)
        for enc in encs:
            ids = [p if p in kept else UNK_PIECE_ID for p in enc.ids][:seq_len]
            for t in range(1, len(ids)):
                lo = max(0, t - pool_w)
                ctx = [PAD_ID] * (pool_w - (t - lo)) + ids[lo:t]
                ctx_list.append(ctx)
                tgt_list.append(ids[t])
    return (np.asarray(ctx_list, dtype=np.int32),
            np.asarray(tgt_list, dtype=np.int32))


def train_next_word_lm(
    ctx: np.ndarray, tgt: np.ndarray, vocab_rows: int,
    epochs: int, lr: float, batch_size: int = 8192, seed: int = SEED,
    log_path: Optional[Path] = None,
) -> Tuple[np.ndarray, List[float], float]:
    """Minik next-word LM (torch, CPU): pool(gömme) → softmax, tied E.

    Args:
        log_path: epoch satırlarının yazılacağı log. Varsa fase3'ün
            LOG_PATH'i kullanılır; çağıran faz (ör. faz4) kendi log'unu
            geçmelidir — aksi hâlde başka bir fazın log'una satır sızar
            (Faz 4'te gözlemlendi: 10 satır run_indexlm_phase3.log'a yazıldı).

    Returns:
        (öğrenilmiş ağırlık (vocab_rows, EMB_DIM) float32,
         epoch başına ortalama kayıp, toplam saniye)
    """
    dest = log_path if log_path is not None else LOG_PATH
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    n = ctx.shape[0]
    ctx_t = torch.from_numpy(ctx.astype(np.int64))
    tgt_t = torch.from_numpy(tgt.astype(np.int64))
    emb = nn.Embedding(vocab_rows, EMB_DIM)
    nn.init.normal_(emb.weight, mean=0.0, std=0.3)
    bias = nn.Parameter(torch.zeros(vocab_rows))
    opt = torch.optim.Adam(list(emb.parameters()) + [bias], lr=lr)
    t0 = time.time()
    losses: List[float] = []
    gen = np.random.default_rng(seed)
    for epoch in range(epochs):
        order = gen.permutation(n)
        run_loss, run_cnt = 0.0, 0
        for start in range(0, n, batch_size):
            idx = torch.from_numpy(order[start:start + batch_size])
            b_ctx, b_tgt = ctx_t[idx], tgt_t[idx]
            mask = (b_ctx != PAD_ID).unsqueeze(-1).float()
            pooled = (emb(b_ctx) * mask).sum(dim=1) \
                / mask.sum(dim=1).clamp(min=1.0)
            logits = pooled @ emb.weight.T + bias
            loss = F.cross_entropy(logits, b_tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item() * b_tgt.shape[0]
            run_cnt += b_tgt.shape[0]
        epoch_loss = run_loss / max(run_cnt, 1)
        losses.append(epoch_loss)
        print(f"[phase3] epoch {epoch + 1}/{epochs} loss={epoch_loss:.4f}")
        log_line(dest, f"lm epoch {epoch + 1}/{epochs} "
                           f"loss={epoch_loss:.4f} positions={n}")
    elapsed = time.time() - t0
    weights = emb.weight.detach().numpy().astype(np.float32)
    return weights, losses, elapsed


def compose_word_embeddings(
    weights: np.ndarray, words: List[str],
    piece_ids: List[List[int]], unk_row: int,
) -> np.ndarray:
    """Kelime başına BPE-parça gömme ortalaması + L2 normalize (saf numpy).

    Hiç parçası eşleşmeyen kelime (piece_ids boş) → <unk> parça satırı.
    Deterministik: girdiler aynıysa çıktı birebir aynı.

    Args:
        weights: (vocab_rows, EMB_DIM) öğrenilmiş parça ağırlıkları.
        words: kelime listesi (uzunluk W; satır 0..W-2 kelime, son satır UNK).
        piece_ids: her kelime için korunmuş parça id listeleri.
        unk_row: UNK kelime satırının kurulumunda kullanılacak parça id'si.

    Returns:
        (len(words), EMB_DIM) float32, L2 normalize (sıfır norm → birim).
    """
    n_words = len(words)
    dim = weights.shape[1]
    # Boş parça listesi (UNK kelime satırı) → tek <unk> parçası sayılır
    lengths = np.asarray([len(p) if p else 1 for p in piece_ids],
                         dtype=np.int64)
    flat: List[int] = []
    for wi, pieces in enumerate(piece_ids):
        flat.extend(pieces if pieces else [unk_row])
    flat_arr = np.asarray(flat, dtype=np.int64)
    sums = np.zeros((n_words, dim), dtype=np.float64)
    np.add.at(sums, np.repeat(np.arange(n_words, dtype=np.int64), lengths),
              weights[flat_arr].astype(np.float64))
    counts = lengths.astype(np.float64)[:, None]
    out = (sums / counts).astype(np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return out / norms


def encode_words_bpe(tokenizer, kept: set, words: List[str]) -> List[List[int]]:
    """Her kelimeyi BPE parçalarına çevir; korunmayanları düşür.

    Boş liste = kelime hiçbir korunmuş parçaya çözülemiyor → compose
    <unk> satırına düşecek.
    """
    encs = tokenizer.encode_batch(words, add_special_tokens=False)
    return [[p for p in enc.ids if p in kept] for enc in encs]


def main() -> None:
    """Faz 3 akışı: BPE kopyala → LM eğit (train-only) → gömme kur →
    faz2-v2 zıplama → val'de top_r seç → test (bir kez) → örnekler."""
    ap = argparse.ArgumentParser(description="indexlm Faz 3 öğrenilmiş gömme")
    ap.add_argument("--max-texts", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bpe-limit", type=int, default=BPE_VOCAB_LIMIT)
    ap.add_argument("--n-clusters", type=int, default=FIXED_N_CLUSTERS)
    ap.add_argument("--gen-n", type=int, default=8)
    ap.add_argument("--no-select", action="store_true",
                    help="val taramasını atla; top_r=4 sabit")
    args = ap.parse_args()

    t0 = time.time()
    log_line(LOG_PATH, f"=== phase3_jump start max_texts={args.max_texts} "
                       f"epochs={args.epochs} lr={args.lr} "
                       f"bpe_limit={args.bpe_limit} ===")
    texts = load_sentences(DATA_PATH, max_texts=args.max_texts)
    train, val, test = split_80_10_10(texts, seed=SEED)
    print(f"[phase3] split: train={len(train)} val={len(val)} test={len(test)}")

    vocab, itos = build_vocab(train, min_freq=FIXED_MIN_FREQ)
    m = len(vocab) + 1
    unk = len(vocab)
    enc = lambda s: [vocab.get(t, unk) for t in tokenize(s)]  # noqa: E731
    train_ids = [enc(s) for s in train]
    val_ids = [enc(s) for s in val]
    test_ids = [enc(s) for s in test]
    val_texts = [s for s in val if len(tokenize(s)) > 0]
    print(f"[phase3] vocab={len(vocab)} m={m}")

    # BPE: kopyala (AGENTS §4.2) → kısıtlı vocab → train pozisyonları
    bpe_path, bpe_sha = copy_bpe()
    log_line(LOG_PATH, f"bpe copy -> {bpe_path} sha256:{bpe_sha}")
    tokenizer = load_bpeTokenizer(bpe_path)
    kept, total_pieces = restrict_bpe_vocab(tokenizer, train, args.bpe_limit)
    print(f"[phase3] BPE kısıtlı vocab: {len(kept)} (train parça: {total_pieces})")
    log_line(LOG_PATH, f"bpe kept={len(kept)} train_pieces={total_pieces}")

    t_emb = time.time()
    ctx, tgt = encode_train_positions(tokenizer, kept, train)
    log_line(LOG_PATH, f"lm positions={ctx.shape[0]} encode_seconds="
                       f"{time.time() - t_emb:.1f}")
    weights, losses, lm_seconds = train_next_word_lm(
        ctx, tgt, vocab_rows=max(tokenizer.get_vocab().values()) + 1,
        epochs=args.epochs, lr=args.lr)
    print(f"[phase3] LM eğitimi bitti ({lm_seconds:.1f} s, "
          f"son loss={losses[-1]:.4f})")

    # Kelime gömmeleri: m satır (son satır UNK kelime)
    piece_ids = encode_words_bpe(tokenizer, kept, itos)
    emb_full = compose_word_embeddings(
        weights, itos + ["<unk-word>"], piece_ids + [[]], UNK_PIECE_ID)
    emb = emb_full  # (m, 64); faz1 konvanansı: L2 normalize
    emb_seconds = time.time() - t_emb
    print(f"[phase3] kelime gömmeleri hazır {emb.shape} ({emb_seconds:.1f} s)")
    log_line(LOG_PATH, f"embeddings ready shape={emb.shape} "
                       f"total_emb_seconds={emb_seconds:.1f}")

    # İndeks + takipçi matrisi + unigram (faz1/2 ile birebir)
    words_arr, followers = build_index(train_ids)
    follower_mat = build_follower_matrix(words_arr, followers, m)
    unigram_counts = np.bincount(
        np.asarray(followers, dtype=np.int64), minlength=m
    ).astype(np.float64)
    unigram_p = ((unigram_counts + FIXED_ALPHA)
                 / (float(words_arr.shape[0]) + FIXED_ALPHA * m)).astype(np.float32)
    log_line(LOG_PATH, f"index pairs={words_arr.shape[0]}")

    t_km = time.time()
    labels, centroids, members = cluster_words(emb, args.n_clusters)
    print(f"[phase3] k-means bitti ({time.time() - t_km:.1f} s)")
    log_line(LOG_PATH, f"kmeans {time.time() - t_km:.1f}s regions={len(members)}")

    shared = dict(
        emb=emb, centroids=centroids, members=members,
        follower_mat=follower_mat,
        row_denom=row_denominators(follower_mat, FIXED_FOLLOWER_ALPHA, m),
        alpha=FIXED_FOLLOWER_ALPHA, unigram_p=unigram_p,
        ctx_k=FIXED_CTX_K, temperature=FIXED_TEMPERATURE,
        ctx_decay=FIXED_CTX_DECAY, uni_mix=FIXED_UNI_MIX,
        per_position=False, use_idf=False, sent_thr=None,
    )

    def v2_model(top_r: int) -> Phase2Model:
        return Phase2Model(**shared, n_clusters_use=top_r, top_m=V2_TOP_M)

    # ---- Seçim: YALNIZ val (AGENTS §4.1) ----
    scan: List[Dict[str, object]] = []
    if args.no_select:
        chosen_top_r = 4
        log_line(LOG_PATH, "no-select: top_r=4 sabit")
    else:
        best: Optional[Dict[str, object]] = None
        for top_r in GRID_TOP_R:
            model = v2_model(top_r)
            ppl, tok_n, _ = evaluate_teacher_force(
                model, val_ids, log_every=10**9, log_path=LOG_PATH)
            row = {"top_r": top_r, "val_ppl": ppl, "val_tokens": tok_n}
            scan.append(row)
            log_line(LOG_PATH, f"SELECT[phase3 top_r={top_r}] "
                               f"val PPL={ppl:.4f} tokens={tok_n}")
            print(f"[phase3] SELECT top_r={top_r} val PPL={ppl:.4f}")
            if best is None or ppl < float(str(best["val_ppl"])):
                best = row
        assert best is not None
        chosen_top_r = int(str(best["top_r"]))
        log_line(LOG_PATH, f"SELECT[phase3 best] top_r={chosen_top_r} "
                           f"val_PPL={float(str(best['val_ppl'])):.4f}")
        print(f"[phase3] seçilen: top_r={chosen_top_r} "
              f"(val PPL={float(str(best['val_ppl'])):.4f})")

    model = v2_model(chosen_top_r)

    # ---- Test: seçimbasi SONRA, bir kez ----
    ppl, tok_n, eval_s = evaluate_teacher_force(
        model, test_ids, log_path=LOG_PATH)
    print(f"[phase3] TEST PPL={ppl:.4f} (tokens={tok_n}, {eval_s:.1f} s)")
    log_line(LOG_PATH, f"TEST PPL={ppl:.4f} tokens={tok_n} eval_seconds={eval_s:.1f}")

    # ---- Örnekler: faz2 ile AYNI 8 bağlam (val_texts[:8]) ----
    samples = generate_phase2_samples(
        model, val_texts, vocab, itos, n_samples=args.gen_n)
    SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# phase3 samples — öğrenilmiş BPE-LM gömme, seed={SEED} "
              f"ctx_k={FIXED_CTX_K} 30 token, greedy + T=0.8 sample\n")
    SAMPLES_PATH.write_text(header + "\n".join(samples) + "\n",
                            encoding="utf-8")
    print(f"[phase3] örnekler -> {SAMPLES_PATH}")

    payload = {
        "phase": 3,
        "model": "indexlm jump v2 (phase2) + öğrenilmiş BPE next-word-LM gömme",
        "seed": SEED,
        "embedding": {
            "source": "bpe_next_word_lm",
            "bpe_path": str(BPE_SRC),
            "bpe_copy": str(bpe_path),
            "bpe_sha256_16": bpe_sha,
            "bpe_vocab_total": len(tokenizer.get_vocab()),
            "bpe_vocab_kept": len(kept),
            "emb_dim": EMB_DIM,
            "pool_w": POOL_W,
            "seq_len": SEQ_LEN,
            "lm_positions": int(ctx.shape[0]),
            "epochs": args.epochs,
            "lr": args.lr,
            "train_losses": losses,
            "lm_seconds": round(lm_seconds, 2),
            "compose_seconds_total": round(emb_seconds, 2),
            "train_split_only": True,
        },
        "params_selected_on_val": not args.no_select,
        "selected_top_r": chosen_top_r,
        "val_scan": scan,
        "fixed_params": {
            "n_clusters": args.n_clusters, "ctx_k": FIXED_CTX_K,
            "top_m_v2": V2_TOP_M, "temperature": FIXED_TEMPERATURE,
            "follower_alpha": FIXED_FOLLOWER_ALPHA,
            "uni_mix": FIXED_UNI_MIX, "ctx_decay": FIXED_CTX_DECAY,
        },
        "min_freq": FIXED_MIN_FREQ,
        "max_texts": args.max_texts,
        "vocab_size": len(vocab),
        "symbol_space": m,
        "index_pairs": int(words_arr.shape[0]),
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "test_ppl": ppl,
        "test_tokens": tok_n,
        "eval_seconds": round(eval_s, 2),
        "total_seconds": round(time.time() - t0, 2),
        "samples_path": str(SAMPLES_PATH),
        "data_path": str(DATA_PATH),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"[phase3] metrics -> {METRICS_PATH}")
    log_line(LOG_PATH, f"done in {payload['total_seconds']}s; test_ppl={ppl:.4f}")


if __name__ == "__main__":
    main()
