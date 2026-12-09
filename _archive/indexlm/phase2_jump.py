#!/usr/bin/env python3
"""indexlm Faz 2 — zengin zıplama kuralı: V1 + V2 + V3 varyantları.

Amaç: Faz 1'in (phase1_jump.py) komşu-oylaması bağlamı zayıf kullanıyordu
(örnek üretim gramer taklidi yapıp anlam kopuyordu). Üç zenginleştirme:

V1 — bağlam-ağırlıklı oy: faz1'in TEK ortalama bağlam gömmesi yerine HER
bağlam kelimesi ayrı ayrı komşu arar ve oy verir; konum ağırlığı üstel azalır
(son kelime=1, bir önceki=0.5^(1/yarı-ömrü)); isteğe bağlı IDF-benzeri
nadirlik ağırlığı: indekste sık geçen komşuların oyu seyretilir
(df = takipçi matrisi satır toplamı; idf = log1p(toplam/df)).

V2 — hiyerarşik bölge-zıplaması: k-means bölgeleri (512) KONUM katmanı:
bağlam → en yakın top_r bölge → oy yalnız bu bölgelerin kelimelerinden
(top_m_v2=100 aday). Amaç: aday kelimeler tematik tutarlı olsun.

V3 — cümle-eşikli kapı: bir indeks kelimesi, kendi cümlelerinin gömme-uzayı
ortalamalarından hiçbiri bağlam gömmesiyle eşik üstü (cosine) benzerse oy
vermez. Cümle gömmesi = cümledeki kelime gömmelerinin ortalaması (L2 norm).
Not: kapı indeks kelimesinin cümlelerine uygulanır (takipçinin değil) —
cümle = konu birimi; kelimenin kendi konu dağılımı bağlamdan uzaksa oyu
tematik olarak güvenilmezdir. Bu yorum docstring'de sabitlendi.

Seçim protokolü (AGENTS §4.1): tüm varyant/parametre adayları YALNIZ val
split'te evaluate edilir (SELECT[...] satırları logs/run_indexlm_phase2.log),
test yalnız seçimbasi SONRA bir kez koşılır. Sabit ortak parametreler Faz 1
val seçiminden yeniden kullanıldı: T=0.1, follower_alpha=0.0001, uni_mix=0.2,
ctx_decay=0.1 (kaynak: logs/metrics_indexlm_phase1_val.json).

CPU only (torch yok); seed=42; deterministik.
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
from phase1_jump import (
    build_follower_matrix,
    build_index,
    cluster_words,
    evaluate_teacher_force,
    row_denominators,
    word_embeddings,
)

REPO = Path(__file__).resolve().parent.parent
LOG_PATH = REPO / "logs" / "run_indexlm_phase2.log"
METRICS_PATH = REPO / "logs" / "metrics_indexlm_phase2.json"
SAMPLES_PATH = REPO / "indexlm" / "results" / "phase2_samples.txt"

# Sabit ortak parametreler — Faz 1 val seçimi (metrics_indexlm_phase1_val.json)
FIXED_DIM = 128
FIXED_N_CLUSTERS = 512
FIXED_CTX_K = 3
FIXED_TOP_M = 20
FIXED_TEMPERATURE = 0.1
FIXED_FOLLOWER_ALPHA = 0.0001
FIXED_UNI_MIX = 0.2
FIXED_CTX_DECAY = 0.1
FIXED_ALPHA = 1.0
FIXED_MIN_FREQ = 2

# Varyant ızgaraları (dar tutuldu — hesaplama bütçesi)
V1_HALFLIVES = [0.5, 1.0, 2.0]
V1_IDF = [False, True]
V2_TOP_R = [2, 4, 8]
V2_TOP_M = 100  # bölge-üyesi havuzundan alınan aday sayısı
V3_THRS = [0.3, 0.5, 0.7]
# Birleşik varyantlarda alt-parametreler sabit (tek tek taramanın ortalaması):
COMBO_KWARGS: Dict[str, Dict[str, object]] = {
    "v1v2": {"half_life": 1.0, "use_idf": True, "top_r": 4},
    "v1v3": {"half_life": 1.0, "use_idf": True, "sent_thr": 0.5},
    "v2v3": {"top_r": 4, "sent_thr": 0.5},
    "v1v2v3": {"half_life": 1.0, "use_idf": True, "top_r": 4, "sent_thr": 0.5},
}
DEFAULT_VARIANTS = ["v1", "v2", "v3", "v1v2", "v1v3", "v2v3", "v1v2v3"]


def position_weights(half_life: float, k: int) -> np.ndarray:
    """Üstel konum ağırlıkları; ctx_ids sırasıyla (0=en eski ... k-1=son).

    w(i) = 0.5^((k-1-i)/half_life), sonra normalize. Son kelime ağırlık 1'e
    en yakın; yarı-ömrü küçüldükçe ağırlık son kelimeye daha dik düşer.
    """
    ages = np.arange(k - 1, -1, -1, dtype=np.float64)  # son kelime: age=0
    w = 0.5 ** (ages / half_life)
    return w / w.sum()


def build_idf(follower_mat: sparse.csr_matrix) -> np.ndarray:
    """IDF-benzeri nadirlik ağırlığı (m,): df = indeks kelimesi satır toplamı.

    idf(w) = log1p(toplam_çift / (1 + df_w)): indekste sık görülen kelimelerin
    oyu seyretilir; hiç indeks kelimesi olmayanlar (df=0) en yüksek ağırlığı
    alır (onların satırı zaten yalnız floor içerir).
    """
    df = np.asarray(follower_mat.sum(axis=1)).ravel()
    total = float(df.sum())
    return np.log1p(total / (1.0 + df))


def build_sentence_structures(
    train_ids: List[List[int]], emb: np.ndarray, m: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cümle gömmeleri + kelime→cümle-id CSR tabloları (V3 kapısı için).

    Cümle gömmesi = cümledeki kelime gömmelerinin ortalaması, L2 normalize.
    ws_start/ws_sents: kelime w'nin geçtiği cümle id'leri ws_sents[
    ws_start[w]:ws_start[w+1]] aralığında (artan, yinelenmesiz değil —
    cümle başına tek kez sayılır çünkü cümle bazında tektir).

    Returns:
        (sent_embs, ws_start, ws_sents)
    """
    n_sents = len(train_ids)
    lengths = np.asarray([len(s) for s in train_ids], dtype=np.int64)
    sent_of_tok = np.repeat(np.arange(n_sents, dtype=np.int64), lengths)
    word_of_tok = np.concatenate([np.asarray(s, dtype=np.int64)
                                  for s in train_ids]) if n_sents else \
        np.empty(0, dtype=np.int64)
    # Cümle gömmeleri: seyrek (cümle × kelime) 0/1 matrisi × gömme matrisi
    ones = np.ones(sent_of_tok.shape[0], dtype=np.float32)
    sent_mat = sparse.coo_matrix(
        (ones, (sent_of_tok, word_of_tok)), shape=(n_sents, m)
    ).tocsr()
    sums = np.asarray(sent_mat @ emb.astype(np.float32))
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    sent_embs = (sums / norms).astype(np.float32)
    # Kelime→cümle CSR (kelime başına cümle id listesi)
    order = np.argsort(word_of_tok, kind="stable")
    ws_sents = sent_of_tok[order]
    ws_start = np.searchsorted(
        word_of_tok[order], np.arange(m + 1, dtype=np.int64)
    )
    return sent_embs, ws_start, ws_sents


class Phase2Model:
    """Zengin zıplama modeli: V1/V2/V3 bayraklarıyla yapılandırılabilir."""

    def __init__(
        self,
        emb: np.ndarray,
        centroids: np.ndarray,
        members: List[np.ndarray],
        follower_mat: sparse.csr_matrix,
        row_denom: np.ndarray,
        alpha: float,
        unigram_p: np.ndarray,
        ctx_k: int = FIXED_CTX_K,
        top_m: int = FIXED_TOP_M,
        n_clusters_use: int = 4,
        temperature: float = FIXED_TEMPERATURE,
        ctx_decay: float = FIXED_CTX_DECAY,
        uni_mix: float = FIXED_UNI_MIX,
        per_position: bool = False,
        half_life: float = 1.0,
        use_idf: bool = False,
        idf: Optional[np.ndarray] = None,
        sent_thr: Optional[float] = None,
        sent_embs: Optional[np.ndarray] = None,
        ws_start: Optional[np.ndarray] = None,
        ws_sents: Optional[np.ndarray] = None,
    ) -> None:
        self.emb = emb
        self.centroids = centroids
        self.members = members
        self.follower_mat = follower_mat
        self.row_denom = row_denom
        self.alpha = alpha
        self.unigram_p = unigram_p
        self.ctx_k = ctx_k
        self.top_m = top_m
        self.n_clusters_use = n_clusters_use
        self.temperature = temperature
        self.ctx_decay = ctx_decay
        self.uni_mix = uni_mix
        self.per_position = per_position
        self.half_life = half_life
        self.use_idf = use_idf
        self.idf = idf
        self.sent_thr = sent_thr
        self.sent_embs = sent_embs
        self.ws_start = ws_start
        self.ws_sents = ws_sents

    def score(self, ctx_ids: List[int]) -> np.ndarray:
        """Bağlam için (m,) sonraki-kelime dağılımı.

        V1 (per_position) kapalıysa faz1-style reddiyeye ağırlıklı TEK bağlam
        gömmesi kullanılır; açıksa her bağlam kelimesi ayrı oy verir ve
        konum ağırlıklarıyla toplanır.
        """
        if not ctx_ids:
            return self.unigram_p
        if self.per_position:
            weights = position_weights(self.half_life, len(ctx_ids))
            out = np.zeros(self.unigram_p.shape[0], dtype=np.float64)
            for word_id, weight in zip(ctx_ids, weights):
                out += weight * self._vote_one(self.emb[word_id])
            return out
        weights = self.ctx_decay ** np.arange(len(ctx_ids) - 1, -1, -1)
        weights = weights / weights.sum()
        ctx_emb = (self.emb[ctx_ids] * weights[:, None]).sum(axis=0)
        return self._vote_one(ctx_emb)

    def _vote_one(self, ctx_emb: np.ndarray) -> np.ndarray:
        """Tek bağlam vektörü için oy: bölge → komşu → softmax → (kapı/IDF)."""
        d_c = ((self.centroids - ctx_emb) ** 2).sum(axis=1)
        n_use = min(self.n_clusters_use, self.centroids.shape[0])
        top_clusters = np.argpartition(d_c, n_use - 1)[:n_use]
        cand = np.concatenate([self.members[c] for c in top_clusters])
        d2 = ((self.emb[cand] - ctx_emb) ** 2).sum(axis=1)
        k_nbr = min(self.top_m, cand.shape[0])
        nbr = np.argpartition(d2, k_nbr - 1)[:k_nbr]
        nbr_words = cand[nbr]
        nbr_d2 = d2[nbr]
        # softmax(-d²/T)
        logits = -nbr_d2 / self.temperature
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        # V3 cümle-eşikli kapı: eşik altı kelimelerin oyu sıfırlanır
        if self.sent_thr is not None:
            gate = self._sentence_gate(nbr_words, ctx_emb)
            w[~gate] = 0.0
            if w.sum() <= 0.0:
                return self.unigram_p
        # V1b IDF-benzeri nadirlik ağırlığı
        if self.use_idf and self.idf is not None:
            w = w * self.idf[nbr_words]
            w_sum = w.sum()
            if w_sum <= 0.0:
                return self.unigram_p
            w = w / w_sum
        # Laplace-homos oy + uniform floor + unigram karışımı (faz1 formülü)
        denom = np.maximum(self.row_denom[nbr_words], 1e-12)
        w_scaled = w / denom
        votes = np.asarray(w_scaled @ self.follower_mat[nbr_words]).ravel()
        floor = float((w * self.alpha / denom).sum())
        p = votes + floor
        if self.uni_mix > 0.0:
            p = (1.0 - self.uni_mix) * p + self.uni_mix * self.unigram_p
        return p

    def _sentence_gate(self, nbr_words: np.ndarray,
                       ctx_emb: np.ndarray) -> np.ndarray:
        """V3: her komşu kelime için cümle-benzerliği maksı ≥ eşik mi?

        Bir kelimenin hiç cümlesi yoksa (df satırı boş) kapı kapanır — o
        kelimenin thematic desteği yok demektir.
        """
        assert self.sent_embs is not None and self.ws_start is not None
        assert self.ws_sents is not None
        starts = self.ws_start[nbr_words]
        ends = self.ws_start[nbr_words + 1]
        counts = ends - starts
        ok = np.zeros(nbr_words.shape[0], dtype=bool)
        pos = counts > 0
        if not pos.any():
            return ok
        idx = np.concatenate(
            [self.ws_sents[s:e] for s, e in zip(starts[pos], ends[pos])]
        )
        sims = self.sent_embs[idx] @ ctx_emb
        seg_starts = np.concatenate(
            [[0], np.cumsum(counts[pos])[:-1]]
        ).astype(np.int64)
        seg_max = np.maximum.reduceat(sims, seg_starts)
        ok[pos] = seg_max >= self.sent_thr
        return ok

    def log_prob(self, ctx_ids: List[int], w: int) -> float:
        """p(w | ctx) — teacher-force değerlendirme için."""
        p = self.score(ctx_ids)
        return math.log(max(float(p[w]), 1e-12))

    def sample_next(self, ctx_ids: List[int], rng: np.random.Generator,
                    temperature: float) -> int:
        """Dağılımdan sıcaklıkla örneklemeli sonraki kelime (T=0 → greedy)."""
        p = self.score(ctx_ids)
        if temperature <= 0.0:
            return int(np.argmax(p))
        logits = np.log(np.maximum(p, 1e-12)) / temperature
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        return int(rng.choice(len(p), p=w))


def candidate_grid(variants: List[str]) -> List[Dict[str, object]]:
    """Seçilecek aday listesini üretir (val'de taranır; test'e dokunmaz)."""
    cands: List[Dict[str, object]] = []
    for v in variants:
        if v == "v1":
            for hl in V1_HALFLIVES:
                for use_idf in V1_IDF:
                    cands.append({"variant": "v1", "half_life": hl,
                                  "use_idf": use_idf})
        elif v == "v2":
            for r in V2_TOP_R:
                cands.append({"variant": "v2", "top_r": r})
        elif v == "v3":
            for thr in V3_THRS:
                cands.append({"variant": "v3", "sent_thr": thr})
        elif v in COMBO_KWARGS:
            cands.append({"variant": v, **COMBO_KWARGS[v]})
        else:
            raise ValueError(f"bilinmeyen varyant: {v}")
    return cands


def candidate_to_kwargs(cand: Dict[str, object]) -> Dict[str, object]:
    """Aday tanımı → Phase2Model bayrakları (ortak sabitler dışarıda)."""
    tags = str(cand["variant"])
    kw: Dict[str, object] = {
        "per_position": False, "half_life": 1.0, "use_idf": False,
        "n_clusters_use": 4, "top_m": FIXED_TOP_M, "sent_thr": None,
    }
    if "v1" in tags:
        kw.update(per_position=True,
                  half_life=float(cand.get("half_life", 1.0)),
                  use_idf=bool(cand.get("use_idf", True)))
    if "v2" in tags:
        kw.update(n_clusters_use=int(cand.get("top_r", 4)), top_m=V2_TOP_M)
    if "v3" in tags:
        kw.update(sent_thr=float(cand.get("sent_thr", 0.5)))
    return kw


def generate_phase2_samples(
    model: Phase2Model,
    val_texts: List[str],
    vocab: Dict[str, int],
    itos: List[str],
    n_samples: int = 8,
    n_tokens: int = 30,
    sample_temperature: float = 0.8,
    seed: int = SEED,
) -> List[str]:
    """8 bağlam × (greedy + T=0.8 sample) × 30 token — HAM üretim, yargı yok."""
    rng = np.random.default_rng(seed)
    unk_id = len(itos)
    lines: List[str] = []
    for text in val_texts[:n_samples]:
        toks = tokenize(text)
        ctx = [vocab[t] for t in toks[: model.ctx_k] if t in vocab]
        for mode, temp in (("GREEDY", 0.0), ("SAMPLE", sample_temperature)):
            cur = list(ctx)
            gen: List[str] = []
            for _ in range(n_tokens):
                nid = model.sample_next(cur, rng, temp)
                gen.append(itos[nid] if nid != unk_id else "<unk>")
                cur = (cur + [nid])[-model.ctx_k:]
            lines.append(f"BAĞLAM: {' '.join(itos[c] for c in ctx)} "
                         f"||| {mode}: {' '.join(gen)}")
    return lines


def main() -> None:
    """Faz 2 akışı: kur → val'de varyant seç → test (bir kez) → örnekler."""
    ap = argparse.ArgumentParser(description="indexlm Faz 2 zengin zıplama")
    ap.add_argument("--max-texts", type=int, default=None)
    ap.add_argument("--variant", type=str, default=",".join(DEFAULT_VARIANTS),
                    help="virgülle ayrılmış varyant listesi (v1,v2,v3,v1v2,...)")
    ap.add_argument("--gen-n", type=int, default=8, help="örnek bağlam sayısı")
    ap.add_argument("--n-clusters", type=int, default=FIXED_N_CLUSTERS)
    ap.add_argument("--no-select", action="store_true",
                    help="val taramasını atla; faz1-taban sabit parametreler")
    args = ap.parse_args()
    variants = [v.strip() for v in args.variant.split(",") if v.strip()]

    t0 = time.time()
    log_line(LOG_PATH, f"=== phase2_jump start variants={variants} "
                       f"max_texts={args.max_texts} gen_n={args.gen_n} ===")
    texts = load_sentences(DATA_PATH, max_texts=args.max_texts)
    train, val, test = split_80_10_10(texts, seed=SEED)
    print(f"[phase2] split: train={len(train)} val={len(val)} test={len(test)}")

    vocab, itos = build_vocab(train, min_freq=FIXED_MIN_FREQ)
    m = len(vocab) + 1
    unk = len(vocab)
    enc = lambda s: [vocab.get(t, unk) for t in tokenize(s)]  # noqa: E731
    train_ids = [enc(s) for s in train]
    val_ids = [enc(s) for s in val]
    test_ids = [enc(s) for s in test]
    val_texts = [s for s in val if len(tokenize(s)) > 0]
    print(f"[phase2] vocab={len(vocab)} m={m}")

    words, followers = build_index(train_ids)
    follower_mat = build_follower_matrix(words, followers, m)
    unigram_counts = np.bincount(
        np.asarray(followers, dtype=np.int64), minlength=m
    ).astype(np.float64)
    unigram_p = ((unigram_counts + FIXED_ALPHA)
                 / (float(words.shape[0]) + FIXED_ALPHA * m)).astype(np.float32)
    log_line(LOG_PATH, f"index pairs={words.shape[0]}")

    emb = word_embeddings(m, FIXED_DIM)
    t_km = time.time()
    labels, centroids, members = cluster_words(emb, args.n_clusters)
    print(f"[phase2] k-means bitti ({time.time() - t_km:.1f} s)")
    idf = build_idf(follower_mat)
    sent_embs, ws_start, ws_sents = build_sentence_structures(train_ids, emb, m)
    print(f"[phase2] cümle yapıları hazır ({sent_embs.shape[0]} cümle)")
    log_line(LOG_PATH, f"structures ready sents={sent_embs.shape[0]}")

    shared = dict(
        emb=emb, centroids=centroids, members=members,
        follower_mat=follower_mat,
        row_denom=row_denominators(follower_mat, FIXED_FOLLOWER_ALPHA, m),
        alpha=FIXED_FOLLOWER_ALPHA, unigram_p=unigram_p,
        ctx_k=FIXED_CTX_K, temperature=FIXED_TEMPERATURE,
        ctx_decay=FIXED_CTX_DECAY, uni_mix=FIXED_UNI_MIX,
        idf=idf, sent_embs=sent_embs, ws_start=ws_start, ws_sents=ws_sents,
    )

    def make_model(kw: Dict[str, object]) -> Phase2Model:
        return Phase2Model(**shared, **kw)  # type: ignore[arg-type]

    # ---- Seçim: YALNIZ val (AGENTS §4.1) ----
    scan: List[Dict[str, object]] = []
    # no-select: faz1-taban (tek bağlam gömmesi, 4 bölge, top_m=20, kapısız)
    baseline_kw: Dict[str, object] = {
        "per_position": False, "use_idf": False,
        "n_clusters_use": 4, "top_m": FIXED_TOP_M, "sent_thr": None,
    }
    if args.no_select:
        chosen: Dict[str, object] = {"variant": "baseline",
                                     "val_ppl": float("nan"), **baseline_kw}
        log_line(LOG_PATH, "no-select: faz1-taban sabit parametreler")
    else:
        grid = candidate_grid(variants)
        print(f"[phase2] val taraması: {len(grid)} aday")
        best: Optional[Dict[str, object]] = None
        for cand in grid:
            kw = candidate_to_kwargs(cand)
            model = make_model(kw)
            ppl, tok, _ = evaluate_teacher_force(
                model, val_ids, log_every=10**9, log_path=LOG_PATH)
            row = {**cand, "val_ppl": ppl, "val_tokens": tok}
            scan.append(row)
            extra = " ".join(f"{k}={v}" for k, v in cand.items()
                             if k != "variant")
            log_line(LOG_PATH, f"SELECT[phase2 {cand['variant']} {extra}] "
                               f"val PPL={ppl:.4f} tokens={tok}")
            print(f"[phase2] SELECT {cand} val PPL={ppl:.4f}")
            if best is None or ppl < float(str(best["val_ppl"])):
                best = row
        assert best is not None
        chosen = best
        log_line(LOG_PATH,
                 f"SELECT[phase2 best] {chosen['variant']} "
                 f"val_PPL={float(str(chosen['val_ppl'])):.4f}")
        print(f"[phase2] seçilen: {chosen}")

    chosen_kw = candidate_to_kwargs(chosen) \
        if chosen["variant"] != "baseline" else baseline_kw
    model = make_model(chosen_kw)

    # ---- Test: seçimbasi SONRA, bir kez ----
    ppl, tok, eval_s = evaluate_teacher_force(
        model, test_ids, log_path=LOG_PATH)
    print(f"[phase2] TEST PPL={ppl:.4f} (tokens={tok}, {eval_s:.1f} s)")
    log_line(LOG_PATH, f"TEST PPL={ppl:.4f} tokens={tok} eval_seconds={eval_s:.1f}")

    # ---- Örnekler (ham çıktı; yargı satırı YOK) ----
    samples = generate_phase2_samples(
        model, val_texts, vocab, itos, n_samples=args.gen_n)
    SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# phase2 samples — seed={SEED} ctx_k={FIXED_CTX_K} "
              f"30 token, greedy + T=0.8 sample\n")
    SAMPLES_PATH.write_text(header + "\n".join(samples) + "\n",
                            encoding="utf-8")
    print(f"[phase2] örnekler -> {SAMPLES_PATH}")

    payload = {
        "phase": 2,
        "model": "indexlm jump v2: position+idf / region-layer / sentence-gate",
        "seed": SEED,
        "variants": variants,
        "n_candidates": len(scan),
        "val_scan": scan,
        "params_selected_on_val": not args.no_select,
        "selected": {k: v for k, v in chosen.items()},
        "fixed_params": {
            "dim": FIXED_DIM, "n_clusters": args.n_clusters,
            "ctx_k": FIXED_CTX_K, "top_m": FIXED_TOP_M,
            "temperature": FIXED_TEMPERATURE,
            "follower_alpha": FIXED_FOLLOWER_ALPHA,
            "uni_mix": FIXED_UNI_MIX, "ctx_decay": FIXED_CTX_DECAY,
            "v2_top_m": V2_TOP_M,
        },
        "min_freq": FIXED_MIN_FREQ,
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
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"[phase2] metrics -> {METRICS_PATH}")
    log_line(LOG_PATH, f"done in {payload['total_seconds']}s; test_ppl={ppl:.4f}")


if __name__ == "__main__":
    main()