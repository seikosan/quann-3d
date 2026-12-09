#!/usr/bin/env python3
"""indexlm Faz 1 — zıplama modeli (indeks kelime çiftleri + komşu oylaması).

Yöntem kararı (gerekçe): Görevdeki "cümleler arası zıplama" tarifinin minimal
ve ölçülebilir hali uygulandı: HER indeks kelimesi için (kelime, kelimeyi
izleyen kelime) çifti tutulur; çıkarımda bağlam kelimelerinin gömme-uzayındaki
komşuları, kendi takipçilerine mesafe azalan ağırlıkla (softmax(-d²/T)) oy
verir. Cümle-seviyesi zıplama yerine kelime-seviyesi seçildi çünkü cümle
gömmesi (bag-of-words projeksiyon) kelime kimliğini siler ve "takipçi"
ilişkisi cümle düzeyinde kaybolur; kelime çifti indeksi bu ilişkiyi birebir
korur. Hiyerarşi (k-means bölgeleri) komşu aramasını O(V) yerine
O(centroid + bölge-üyesi) hızına indirir.

Gömme kararı: kelime bazlı deterministik rastgele projeksiyon — her kelime
id'si seed=42 sabit RNG'den çekilen D boyutlu vektöre eşlenir, sonra L2
normalize edilir. Gerekçe: BPE/eğitilmiş gömme gerekmez; normalize projeksiyon
kelimeleri yaklaşık ortogonal tutar (benzerlik ≈ kelime eşleşmesi), koşu
tamamen deterministiktir. TF-IDF'e karşı seçildi çünkü TF-IDF frekans
ölçeği komşulukta kelime tekrarını şişirir; burada amaç "aynı kelimeyi gör"
+SOSYAL bağlamdır, frekans şişmesi istenmez.

Bağlam gömmesi: son ctx_k kelimenin gömmelerinin REDDİYE ağırlıklı ortalaması
(son kelime=1, bir önceki=ctx_decay, ...). Gerekçe: rastgele projeksiyonda
farklı kelime gömmeleri arası mesafe anlam taşımaz; güvenilir tek komşu
bağlam kelimesinin kendisidir, decay son kelimeyi baskın kılar.

Oy: p(f | bağlam) = Σ_j w_j · G[w_j, f], w_j = softmax(-d²_j / T),
G Laplace-homoslu takipçi dağılımı: G[i,j] = (C[i,j]+alpha)/(rowsum_i+alpha·m)
— sayımsal kısım seyrek C ile, alpha katkısı uniform floor skaleriyle hesaplanır
(tüm sembol uzayı > 0 → teacher-force PPL tanımlı).

Değerlendirme: test split teacher-force PPL (Faz 0 ile aynı protokol: aynı
split, aynı tokenizer, UNK id=V). Üretim: val split'ten 5 bağlam × 20 token.

CPU ONLY — torch kullanılmaz (MPS'te ayrı eğitim koşuyor).

Koşum:
    python3 phase1_jump.py --max-texts 20000 --n-clusters 64   # duman
    python3 phase1_jump.py                                     # tam 200K
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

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
LOG_PATH = REPO / "logs" / "run_indexlm_phase1.log"
METRICS_PATH = REPO / "logs" / "metrics_indexlm_phase1.json"
VAL_LOG_PATH = REPO / "logs" / "run_indexlm_phase1_val.log"
VAL_METRICS_PATH = REPO / "logs" / "metrics_indexlm_phase1_val.json"
SAMPLES_PATH = REPO / "indexlm" / "results" / "phase1_samples.txt"

# Hiperparametre ızgarası: YALNIZ val split üzerinde taranır (AGENTS §4.1 —
# test asla tuning için kullanılmaz). ctx_decay=0.1 sabit (bu turda taranmadı).
GRID_TEMPERATURES = [0.05, 0.1, 0.3]
GRID_UNI_MIX = [0.2, 0.4]
GRID_FOLLOWER_ALPHA = [0.0001, 0.0003, 0.001]


def word_embeddings(n_rows: int, dim: int, seed: int = SEED) -> np.ndarray:
    """Deterministik kelime gömmeleri: n_rows × D, seed'li RNG, L2 normalize.

    n_rows = toplam sembol sayısı (V + 1, UNK dahil); son satır UNK'tir
    (id = n_rows-1). Normalize edildiği için benzerlik ≈ kelime eşleşmesi.
    """
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return emb / norms


def build_index(train_ids: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Train split'ten (kelime, takipçi) çiftleri indeksler.

    Returns:
        (words, followers): int32 dizileri; cümle sonu takipçi taşımaz.
    """
    words: List[int] = []
    followers: List[int] = []
    for seq in train_ids:
        for a, b in zip(seq[:-1], seq[1:]):
            words.append(a)
            followers.append(b)
    return (np.asarray(words, dtype=np.int32),
            np.asarray(followers, dtype=np.int32))


def build_follower_matrix(
    words: np.ndarray, followers: np.ndarray, m: int
) -> sparse.csr_matrix:
    """Ham takipçi SAYIM matrisi C (csr), shape (m, m), seyrek.

    Homoslama (alpha) matrisin İÇİNDE yapılmaz: `mat + alpha` seyrek
    matrisi yoğunlaştırırdı (m~70K'da m² hücre → bellek patlaması). Bunun
    yerine JumpModel.score() alpha katkısını uniformly-floor skaleri olarak
    ekler — matematiksel olarak Laplace-homos satır normuna birebir denktir:
        G[i,j] = (C[i,j] + alpha) / (rowsum_i + alpha*m)
        Σ_i w_i G[i,:] = (w/denom) @ C + (Σ_i w_i·alpha/denom_i)·1
    """
    rows = words.astype(np.int64)
    cols = followers.astype(np.int64)
    data = np.ones(rows.shape[0], dtype=np.float64)
    mat = sparse.coo_matrix((data, (rows, cols)), shape=(m, m))
    mat.sum_duplicates()  # yinelenen (i,j) çiftlerini toplar
    return mat.tocsr()


def row_denominators(mat: sparse.csr_matrix, alpha: float, m: int) -> np.ndarray:
    """Her kelime satırı için homoslu payda: rowsum_i + alpha*m.

    rowsum_i DEĞERLERİN toplamıdır (nnz sayısı değil): yinelenen (kelime,
    takipçi) çiftleri sum_duplicates ile toplanmış olsa da satır verisi
    >1 olabilir; indptr farkı almak yanlış payda üretir.
    """
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    return row_sums + alpha * m


def cluster_words(
    emb: np.ndarray, n_clusters: int, seed: int = SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kelime gömmelerini k-means ile bölgelere ayır (hiyerarşi katmanı).

    Returns:
        (assignments, centroids, members): her kelimenin bölgesi, merkezler,
        bölge başına üye kelime id listeleri (array of arrays yerine düz
        array + offset'ler yerine python listesi — V~70K için ihmal edilebilir).
    """
    from sklearn.cluster import KMeans

    k = min(n_clusters, emb.shape[0])
    km = KMeans(n_clusters=k, random_state=seed, n_init=3)
    labels = km.fit_predict(emb)
    members: List[np.ndarray] = [
        np.where(labels == c)[0].astype(np.int32) for c in range(k)
    ]
    return labels, km.cluster_centers_.astype(np.float32), members


class JumpModel:
    """Zıplama modeli: komşu-oylaması ile sonraki kelime dağılımı."""

    def __init__(
        self,
        emb: np.ndarray,
        centroids: np.ndarray,
        members: List[np.ndarray],
        follower_mat: sparse.csr_matrix,
        row_denom: np.ndarray,
        alpha: float,
        unigram_p: np.ndarray,
        ctx_k: int = 3,
        top_m: int = 20,
        n_clusters_use: int = 4,
        temperature: float = 0.5,
        ctx_decay: float = 0.5,
        uni_mix: float = 0.0,
    ) -> None:
        self.emb = emb
        self.centroids = centroids
        self.members = members
        self.follower_mat = follower_mat  # ham sayım C (csr)
        self.row_denom = row_denom        # rowsum_i + alpha*m
        self.alpha = alpha
        self.unigram_p = unigram_p
        self.ctx_k = ctx_k
        self.top_m = top_m
        self.n_clusters_use = n_clusters_use
        self.temperature = temperature
        self.ctx_decay = ctx_decay
        self.uni_mix = uni_mix

    def score(self, ctx_ids: List[int]) -> np.ndarray:
        """Bağlam için (m,) boyutunda sonraki-kelime dağılımı döner.

        Adımlar: bağlam ortalama gömmesi → en yakın n_clusters_use bölge →
        bölge üyeleri içinde en yakın top_m kelime → softmax(-d²/T) ağırlık →
        ham takipçi sayımlarından ağırlıklı oy + alpha floor skaleri.

        Dağılım satır-başına Laplace-homos F ile aynıdır:
        p(f) = Σ_j (w_j/denom_j)·C[j,f] + Σ_j (w_j·alpha/denom_j).
        """
        if not ctx_ids:
            return self.unigram_p
        # Bağlam gömmesi: REDDİYE (recency) ağırlıklı ortalama — son kelime
        # ağırlık 1, bir önceki ctx_decay, iki önceki ctx_decay² ...
        # Gerekçe: rastgele-projeksiyon uzayında FARKLI kelimeler arası
        # mesafe anlam taşımaz (yoğunlaşma); yapısal olarak güvenilir tek
        # komşu bağlam kelimesinin kendisidir. Düz ortalama (decay=1.0) bu
        # sinyali seyreltir; decay<1 son kelimeyi baskın kılar.
        weights = self.ctx_decay ** np.arange(len(ctx_ids) - 1, -1, -1)
        weights = weights / weights.sum()
        ctx_emb = (self.emb[ctx_ids] * weights[:, None]).sum(axis=0)
        # Bölge mesafeleri
        d_c = ((self.centroids - ctx_emb) ** 2).sum(axis=1)
        n_use = min(self.n_clusters_use, self.centroids.shape[0])
        top_clusters = np.argpartition(d_c, n_use - 1)[:n_use]
        cand = np.concatenate([self.members[c] for c in top_clusters])
        d2 = ((self.emb[cand] - ctx_emb) ** 2).sum(axis=1)
        top_m = min(self.top_m, cand.shape[0])
        nbr = np.argpartition(d2, top_m - 1)[:top_m]
        nbr_words = cand[nbr]
        nbr_d2 = d2[nbr]
        # softmax(-d²/T)
        logits = -nbr_d2 / self.temperature
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        # Laplace-homos oy: sayımsal kısım + düz uniform alpha katkısı
        denom = np.maximum(self.row_denom[nbr_words], 1e-12)
        w_scaled = w / denom
        votes = np.asarray(w_scaled @ self.follower_mat[nbr_words]).ravel()
        floor = float((w * self.alpha / denom).sum())
        p = votes + floor
        # Açık unigram karışımı: Laplace floor'u uniform yayılır; FREKANS
        # bilgiselli taban için sayımsal unigram ile karıştır (val'da seçildi).
        if self.uni_mix > 0.0:
            p = (1.0 - self.uni_mix) * p + self.uni_mix * self.unigram_p
        return p

    def log_prob(self, ctx_ids: List[int], w: int) -> float:
        """p(w | ctx) — teacher-force değerlendirme için."""
        p = self.score(ctx_ids)
        return math.log(max(float(p[w]), 1e-12))

    def sample_next(self, ctx_ids: List[int], rng: np.random.Generator,
                    temperature: float) -> int:
        """Dağılımdan sıcaklıkla örneklemeli sonraki kelime id'si."""
        p = self.score(ctx_ids)
        if temperature <= 0.0:
            return int(np.argmax(p))
        logits = np.log(np.maximum(p, 1e-12)) / temperature
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        return int(rng.choice(len(p), p=w))


def evaluate_teacher_force(
    model: JumpModel,
    split_ids: List[List[int]],
    log_every: int = 5000,
    log_path: Optional[Path] = None,
) -> Tuple[float, int, float]:
    """Teacher-force PPL (Faz 0 protokolüyle kıyaslanabilir).

    Args:
        model: Skorlanacak model.
        split_ids: Değerlendirilecek cümleler (val SEÇİMİ veya test).
        log_every: İlerleme log' aralığı (cümle).
        log_path: İlerleme log'u (None → LOG_PATH varsayılan).

    Returns:
        (ppl, toplam_token, saniye)
    """
    if log_path is None:
        log_path = LOG_PATH
    t0 = time.time()
    total_ll = 0.0
    total_tok = 0
    for si, seq in enumerate(split_ids):
        for i, w in enumerate(seq):
            ctx = seq[max(0, i - model.ctx_k):i]
            total_ll += model.log_prob(ctx, w)
            total_tok += 1
        if (si + 1) % log_every == 0:
            log_line(log_path, f"eval {si + 1}/{len(split_ids)} cümle, "
                               f"tokens={total_tok}")
    elapsed = time.time() - t0
    ppl = math.exp(-total_ll / max(total_tok, 1))
    return ppl, total_tok, elapsed


def generate_samples(
    model: JumpModel,
    val_texts: List[str],
    vocab: Dict[str, int],
    itos: List[str],
    n_samples: int = 5,
    n_tokens: int = 20,
    temperature: float = 1.0,
    seed: int = SEED,
) -> List[str]:
    """Val split'ten n_samples bağlamla n_tokens token üret (deterministik).

    Bağlam: cümlenin ilk ctx_k kelimesi. Üretilenler <unk> olarak işaretlenen
    UNK dahil edilebilir; satır biçimi: 'BAĞLAM ||| <üretilen kelimeler>'.
    """
    rng = np.random.default_rng(seed)
    unk_id = len(itos)
    lines: List[str] = []
    for text in val_texts[:n_samples]:
        toks = tokenize(text)
        ctx = [vocab[t] for t in toks[: model.ctx_k] if t in vocab]
        gen: List[str] = []
        cur = list(ctx)
        for _ in range(n_tokens):
            nid = model.sample_next(cur, rng, temperature)
            gen.append(itos[nid] if nid != unk_id else "<unk>")
            cur = (cur + [nid])[-model.ctx_k:]
        lines.append("BAĞLAM: " + " ".join(itos[c] for c in ctx)
                     + " ||| ÜRETİM: " + " ".join(gen))
    return lines


def select_params(
    val_ids: List[List[int]],
    emb: np.ndarray,
    centroids: np.ndarray,
    members: List[np.ndarray],
    follower_mat: sparse.csr_matrix,
    unigram_p: np.ndarray,
    m: int,
    ctx_k: int,
    top_m: int,
    n_clusters_use: int,
    ctx_decay: float,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Izgarayi YALNIZ val split üzerinde tarar; en iyiyi seçer.

    Her adayın val PPL'i 'SELECT[...]' başlığıyla VAL_LOG_PATH'e yazılır
    (append-only). Test split'e bu fonksiyondan asla dokunulmaz (AGENTS §4.1).

    Returns:
        (secilen parametreler, tüm aday sonuçları)
    """
    results: List[Dict[str, float]] = []
    best: Optional[Dict[str, float]] = None
    for T in GRID_TEMPERATURES:
        for uni_mix in GRID_UNI_MIX:
            for f_alpha in GRID_FOLLOWER_ALPHA:
                denom = row_denominators(follower_mat, f_alpha, m)
                model = JumpModel(
                    emb=emb, centroids=centroids, members=members,
                    follower_mat=follower_mat, row_denom=denom,
                    alpha=f_alpha, unigram_p=unigram_p,
                    ctx_k=ctx_k, top_m=top_m,
                    n_clusters_use=n_clusters_use, temperature=T,
                    ctx_decay=ctx_decay, uni_mix=uni_mix,
                )
                ppl, tok, _ = evaluate_teacher_force(
                    model, val_ids, log_every=10**9, log_path=VAL_LOG_PATH)
                row = {"temperature": T, "uni_mix": uni_mix,
                       "follower_alpha": f_alpha, "val_ppl": ppl}
                results.append(row)
                log_line(VAL_LOG_PATH,
                         f"SELECT[phase1 T={T} uni_mix={uni_mix} "
                         f"follower_alpha={f_alpha}] val PPL={ppl:.4f} "
                         f"tokens={tok}")
                print(f"[phase1] SELECT T={T} uni_mix={uni_mix} "
                      f"f_alpha={f_alpha} val PPL={ppl:.4f}")
                if best is None or ppl < best["val_ppl"]:
                    best = row
    assert best is not None
    log_line(VAL_LOG_PATH,
             f"SELECT[phase1 best] T={best['temperature']} "
             f"uni_mix={best['uni_mix']} follower_alpha={best['follower_alpha']} "
             f"val_PPL={best['val_ppl']:.4f}")
    return best, results


def main() -> None:
    """Faz 1 akışı: indeks → k-means → (val'de seç) → test PPL → örnekler."""
    ap = argparse.ArgumentParser(description="indexlm Faz 1 zıplama modeli")
    ap.add_argument("--max-texts", type=int, default=None)
    ap.add_argument("--dim", type=int, default=128, help="Gömme boyutu")
    ap.add_argument("--n-clusters", type=int, default=512,
                    help="k-means bölge sayısı (hiyerarşi)")
    ap.add_argument("--n-clusters-use", type=int, default=4,
                    help="Aramaya giren bölge sayısı")
    ap.add_argument("--ctx-k", type=int, default=3, help="Bağlam kelime sayısı")
    ap.add_argument("--top-m", type=int, default=20, help="Komşu kelime sayısı")
    ap.add_argument("--temperature", type=float, default=0.1,
                    help="Oy ağırlığı softmax sıcaklığı; --no-select dışı "
                         "koşuda VAL ızgarasından seçilir (select_params)")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="Unigram homoslama ağırlığı")
    ap.add_argument("--min-freq", type=int, default=2,
                    help="Vocab'e girmek için minimum frekans")
    ap.add_argument("--follower-alpha", type=float, default=0.0003,
                    help="Takipçi matrisi homoslaması; --no-select dışı "
                         "koşuda VAL ızgarasından seçilir (select_params)")
    ap.add_argument("--ctx-decay", type=float, default=0.1,
                    help="Bağlam ağırlık çarpanı (son kelime=1, bir önceki=decay)")
    ap.add_argument("--uni-mix", type=float, default=0.4,
                    help="Oy dağılımıyla unigram karışım oranı; --no-select "
                         "dışında VAL ızgarasından seçilir (select_params)")
    ap.add_argument("--sample-temperature", type=float, default=1.0)
    ap.add_argument("--no-select", action="store_true",
                    help="Val taramasını atla, argümanları sabit kullan")
    args = ap.parse_args()

    t0 = time.time()
    log_line(LOG_PATH, f"=== phase1_jump start dim={args.dim} "
                       f"n_clusters={args.n_clusters} ctx_k={args.ctx_k} "
                       f"top_m={args.top_m} select={not args.no_select} "
                       f"max_texts={args.max_texts} ===")
    texts = load_sentences(DATA_PATH, max_texts=args.max_texts)
    train, val, test = split_80_10_10(texts, seed=SEED)
    print(f"[phase1] split: train={len(train)} val={len(val)} test={len(test)}")

    vocab, itos = build_vocab(train, min_freq=args.min_freq)
    m = len(vocab) + 1
    unk = len(vocab)
    print(f"[phase1] vocab={len(vocab)} m={m}")

    enc = lambda s: [vocab.get(t, unk) for t in tokenize(s)]  # noqa: E731
    train_ids = [enc(s) for s in train]
    val_ids = [enc(s) for s in val]
    test_ids = [enc(s) for s in test]
    val_texts = [s for s in val if len(tokenize(s)) > 0]

    # İndeks + takipçi matrisi (ham sayım; homos follower-alpha ile score'da)
    words, followers = build_index(train_ids)
    print(f"[phase1] indeks çiftleri: {words.shape[0]}")
    follower_mat = build_follower_matrix(words, followers, m)
    unigram_counts = np.bincount(
        np.asarray(followers, dtype=np.int64), minlength=m
    ).astype(np.float64)
    total_pairs = float(words.shape[0])
    unigram_p = ((unigram_counts + args.alpha)
                 / (total_pairs + args.alpha * m)).astype(np.float32)
    log_line(LOG_PATH, f"index pairs={words.shape[0]}")

    # k-means hiyerarşisi
    emb = word_embeddings(m, args.dim)
    t_km = time.time()
    labels, centroids, members = cluster_words(emb, args.n_clusters)
    print(f"[phase1] k-means bitti ({time.time() - t_km:.1f} s, "
          f"{len(members)} bölge)")
    log_line(LOG_PATH, f"kmeans {time.time() - t_km:.1f}s regions={len(members)}")

    # Parametre seçimi: YALNIZ val split (AGENTS §4.1); test sonraya kalır.
    if args.no_select:
        chosen = {"temperature": args.temperature, "uni_mix": args.uni_mix,
                  "follower_alpha": args.follower_alpha,
                  "val_ppl": float("nan")}
        log_line(LOG_PATH, f"sabit parametreler (--no-select): "
                           f"T={chosen['temperature']} uni_mix={chosen['uni_mix']} "
                           f"f_alpha={chosen['follower_alpha']}")
    else:
        log_line(VAL_LOG_PATH, f"=== phase1 val-selection start "
                               f"T={GRID_TEMPERATURES} uni_mix={GRID_UNI_MIX} "
                               f"f_alpha={GRID_FOLLOWER_ALPHA} ===")
        chosen, _ = select_params(
            val_ids, emb, centroids, members, follower_mat, unigram_p, m,
            ctx_k=args.ctx_k, top_m=args.top_m,
            n_clusters_use=args.n_clusters_use, ctx_decay=args.ctx_decay,
        )
        print(f"[phase1] seçilen: T={chosen['temperature']} "
              f"uni_mix={chosen['uni_mix']} "
              f"f_alpha={chosen['follower_alpha']} "
              f"(val PPL={chosen['val_ppl']:.4f})")
        log_line(LOG_PATH, f"val-selection: T={chosen['temperature']} "
                           f"uni_mix={chosen['uni_mix']} "
                           f"f_alpha={chosen['follower_alpha']} "
                           f"val_ppl={chosen['val_ppl']:.4f} "
                           f"(bkz. {VAL_LOG_PATH.name})")

    model = JumpModel(
        emb=emb, centroids=centroids, members=members,
        follower_mat=follower_mat,
        row_denom=row_denominators(follower_mat, chosen["follower_alpha"], m),
        alpha=chosen["follower_alpha"], unigram_p=unigram_p,
        ctx_k=args.ctx_k, top_m=args.top_m,
        n_clusters_use=args.n_clusters_use,
        temperature=chosen["temperature"],
        ctx_decay=args.ctx_decay, uni_mix=chosen["uni_mix"],
    )

    # Test PPL (seçim bittikten SONRA, bir kez)
    ppl, tok, eval_s = evaluate_teacher_force(model, test_ids)
    print(f"[phase1] TEST PPL={ppl:.4f} (tokens={tok}, {eval_s:.1f} s)")
    log_line(LOG_PATH, f"TEST PPL={ppl:.4f} tokens={tok} eval_seconds={eval_s:.1f}")

    # Örnek üretim (val)
    samples = generate_samples(
        model, val_texts, vocab, itos,
        temperature=args.sample_temperature,
    )
    SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# phase1 samples — seed={SEED} sample_T={args.sample_temperature} "
              f"ctx_k={args.ctx_k} top_m={args.top_m} T={chosen['temperature']}\n")
    SAMPLES_PATH.write_text(header + "\n".join(samples) + "\n", encoding="utf-8")
    print(f"[phase1] örnekler -> {SAMPLES_PATH}")

    payload = {
        "phase": 1,
        "model": "indexlm jump: word-follower index + neighbor voting",
        "seed": SEED,
        "dim": args.dim,
        "n_clusters": args.n_clusters,
        "n_clusters_use": args.n_clusters_use,
        "ctx_k": args.ctx_k,
        "top_m": args.top_m,
        "temperature": chosen["temperature"],
        "alpha": args.alpha,
        "follower_alpha": chosen["follower_alpha"],
        "ctx_decay": args.ctx_decay,
        "uni_mix": chosen["uni_mix"],
        "params_selected_on_val": not args.no_select,
        "val_ppl_selected": chosen["val_ppl"],
        "min_freq": args.min_freq,
        "max_texts": args.max_texts,
        "vocab_size": len(vocab),
        "symbol_space": m,
        "index_pairs": int(words.shape[0]),
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "test_ppl": ppl,
        "test_tokens": tok,
        "eval_seconds": round(eval_s, 2),
        "total_seconds": round(time.time() - t0, 2),
        "samples_path": str(SAMPLES_PATH),
        "data_path": str(DATA_PATH),
    }
    VAL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_METRICS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"[phase1] metrics -> {VAL_METRICS_PATH}")
    log_line(LOG_PATH, f"done in {payload['total_seconds']}s; test_ppl={ppl:.4f}")


if __name__ == "__main__":
    main()
