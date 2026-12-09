"""indexscale zıplama mekanizması — kapalı indexlm kolundan TAZE adaptasyon.

Mekanizma kaynağı: `_archive/indexlm/phase1_jump.py` (JumpModel) +
`phase2_jump.py` seçimi. Kapalı kolun EN İYİ konfigürasyonu faz2-v2
(top_r=8, test PPL 655.68 — logs/metrics_indexlm_phase2.json) idi; v2 varyantı
çalışma zamanında phase1 JumpModel.score()'a birebir düşer (per_position=False,
kapısız, IDF'siz; top_m=100, n_clusters_use=top_r=8). Bu modül o mekanizmayı
yeniden yazar — `_archive/`'den import EDİLMEZ:

  1. Gömme: kelime id'si → seed=42 sabit RNG'den D boyutlu vektör, L2
     normalize (deterministik rastgele projeksiyon; eğitim/BPE yok).
  2. İndeks: (kelime, kelimeyi izleyen kelime) çiftleri + seyrek takipçi
     SAYIM matrisi C (csr); Laplace homoslaması matrisin İÇİNDE değil,
     uniform-floor skaleri olarak score() içinde eklenir (seyrek matrisi
     yoğunlaştırma bellek patlamasını önler — matematiksel olarak birebir
     denk: G[i,j] = (C[i,j]+alpha)/(rowsum_i+alpha·m)).
  3. Hiyerarşi: k-means bölgeleri; çıkarımda bağlam → en yakın top_r bölge →
     bölge üyeleri içinde en yakın top_m kelime → softmax(-d²/T) ağırlık.
  4. Oy: p(f) = Σ_j (w_j/denom_j)·C[j,f] + Σ_j (w_j·alpha/denom_j), sonra
     (1-uni_mix)·p + uni_mix·unigram.

CPU-only (torch yok); deterministik (seed=42).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from indexscale.common import SEED, tokenize


def word_embeddings(n_rows: int, dim: int, seed: int = SEED) -> np.ndarray:
    """Deterministik kelime gömmeleri: (n_rows × D), seed'li RNG, L2 normalize.

    Son satır UNK içindir (id = n_rows-1). Normalize edildiği için
    benzerlik ≈ kelime eşleşmesi (farklı kelimeler yaklaşık ortogonal).
    """
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return emb / norms


def build_index(train_ids: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """İndeks cümlelerinden (kelime, takipçi) çiftleri indeksler.

    Returns:
        (words, followers): int32 dizileri; cümle sonu takipçi taşımaz.
        Toplam çift = Σ len(seq) - 1 (her cümle için).
    """
    words: List[int] = []
    followers: List[int] = []
    for seq in train_ids:
        for a, b in zip(seq[:-1], seq[1:]):
            words.append(a)
            followers.append(b)
    return (np.asarray(words, dtype=np.int32),
            np.asarray(followers, dtype=np.int32))


def build_follower_matrix(words: np.ndarray, followers: np.ndarray,
                          m: int) -> sparse.csr_matrix:
    """Ham takipçi SAYIM matrisi C (csr), shape (m, m), seyrek.

    Homoslama BURADA yapılmaz: `mat + alpha` seyrek matrisi yoğunlaştırırdı
    (m büyükken m² hücre → bellek patlaması). alpha katkısı JumpModel.score()
    içinde uniform-floor skaleri olarak eklenir (bkz. modül docstring).
    """
    rows = words.astype(np.int64)
    cols = followers.astype(np.int64)
    data = np.ones(rows.shape[0], dtype=np.float64)
    mat = sparse.coo_matrix((data, (rows, cols)), shape=(m, m))
    mat.sum_duplicates()  # yinelenen (i,j) çiftlerini toplar
    return mat.tocsr()


def row_denominators(mat: sparse.csr_matrix, alpha: float, m: int) -> np.ndarray:
    """Her kelime satırı için homoslu payda: rowsum_i + alpha·m.

    rowsum_i DEĞERLERİN toplamıdır (nnz sayısı değil); satır verisi >1
    olabilir (yinelenen çiftler sum_duplicates ile toplanmış olsa da).
    """
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    return row_sums + alpha * m


def cluster_words(emb: np.ndarray, n_clusters: int,
                  seed: int = SEED) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Kelime gömmelerini k-means ile bölgelere ayır (hiyerarşi katmanı).

    Returns:
        (assignments, centroids, members): her kelimenin bölgesi, merkezler
        (k × D), bölge başına üye kelime id dizileri.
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
    """Zıplama modeli: komşu-oylaması ile sonraki-kelime dağılımı.

    Kapalı kol faz2-v2'sinin birebir karşılığı: TEK reddiyeye-ağırlıklı
    bağlam gömmesi (ctx_decay), top_r bölge → top_m komşu → softmax(-d²/T) →
    Laplace-homos oy + alpha floor + unigram karışımı.
    """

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
        top_m: int = 100,
        n_clusters_use: int = 8,
        temperature: float = 0.1,
        ctx_decay: float = 0.1,
        uni_mix: float = 0.2,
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

    def score(self, ctx_ids: Sequence[int]) -> np.ndarray:
        """Bağlam için (m,) boyutunda sonraki-kelime dağılımı.

        Dağılım satır-başına Laplace-homos F ile aynıdır ve toplamı 1'dir:
            p(f) = Σ_j (w_j/denom_j)·C[j,f] + Σ_j (w_j·alpha/denom_j)
        (denom_j = rowsum_j + alpha·m olduğundan oy+floor toplamı w_j
        ağırlıklı olarak 1'e eşit; uni_mix karışımı da iki dağılımı 1'de
        tutar).
        """
        if not ctx_ids:
            return self.unigram_p
        # Bağlam gömmesi: REDDİYE ağırlıklı ortalama (son kelime=1,
        # bir önceki=ctx_decay, ...). Rastgele-projeksiyon uzayında farklı
        # kelimeler arası mesafe anlam taşımaz; güvenilir tek komşu bağlam
        # kelimesinin kendisidir.
        weights = self.ctx_decay ** np.arange(len(ctx_ids) - 1, -1, -1)
        weights = weights / weights.sum()
        ctx_emb = (self.emb[list(ctx_ids)] * weights[:, None]).sum(axis=0)
        # Bölge mesafeleri → en yakın n_clusters_use bölge
        d_c = ((self.centroids - ctx_emb) ** 2).sum(axis=1)
        n_use = min(self.n_clusters_use, self.centroids.shape[0])
        top_clusters = np.argpartition(d_c, n_use - 1)[:n_use]
        cand = np.concatenate([self.members[c] for c in top_clusters])
        # Komşular: bölge üyeleri içinde en yakın top_m kelime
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
        # Laplace-homos oy: sayımsal kısım + düz uniform alpha katkısı
        denom = np.maximum(self.row_denom[nbr_words], 1e-12)
        w_scaled = w / denom
        votes = np.asarray(w_scaled @ self.follower_mat[nbr_words]).ravel()
        floor = float((w * self.alpha / denom).sum())
        p = votes + floor
        # Unigram karışımı: Laplace floor'u uniform yayılır; frekans
        # bilgiselli taban için sayımsal unigram ile karıştır.
        if self.uni_mix > 0.0:
            p = (1.0 - self.uni_mix) * p + self.uni_mix * self.unigram_p
        return p

    def log_prob(self, ctx_ids: Sequence[int], w: int) -> float:
        """p(w | ctx) — teacher-force değerlendirme için."""
        p = self.score(ctx_ids)
        return math.log(max(float(p[w]), 1e-12))

    def sample_next(self, ctx_ids: Sequence[int], rng: np.random.Generator,
                    temperature: float) -> int:
        """Dağılımdan sıcaklıkla örneklemeli sonraki kelime id'si.

        temperature <= 0 → greedy (argmax).
        """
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
    split_ids: Sequence[Sequence[int]],
    log_every: int = 5000,
    log_path: Optional[Path] = None,
    max_sentences: Optional[int] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Tuple[float, int, float]:
    """Teacher-force PPL: her token için ctx = önceki ctx_k kelime.

    Args:
        model: Skorlanacak model.
        split_ids: Değerlendirilecek cümleler (val veya test).
        log_every: İlerleme satırı aralığı (cümle).
        log_path: İlerleme log'u (append-only).
        max_sentences: Yalnızca İLK N cümle değerlendirilir — duman testi
            parametresidir; TAM koşuda None bırakılır (protokol: test
            split'i tam değerlendirilir).
        progress: İlerleme callback'i (log'a yazmak isteyen çağırıcı için).

    Returns:
        (ppl, toplam_token, saniye)
    """
    t0 = time.time()
    ids = split_ids if max_sentences is None else split_ids[:max_sentences]
    total_ll = 0.0
    total_tok = 0
    for si, seq in enumerate(ids):
        for i, w in enumerate(seq):
            ctx = seq[max(0, i - model.ctx_k):i]
            total_ll += model.log_prob(ctx, w)
            total_tok += 1
        if log_every > 0 and (si + 1) % log_every == 0:
            msg = (f"eval {si + 1}/{len(ids)} cümle, tokens={total_tok}")
            if log_path is not None:
                from indexscale.common import log_line
                log_line(log_path, msg)
            if progress is not None:
                progress(msg)
    elapsed = time.time() - t0
    ppl = math.exp(-total_ll / max(total_tok, 1))
    return ppl, total_tok, elapsed


def generate_samples(
    model: JumpModel,
    val_texts: Sequence[str],
    vocab: dict,
    itos: Sequence[str],
    n_samples: int = 8,
    n_tokens: int = 30,
    sample_temperature: float = 0.8,
    seed: int = SEED,
) -> List[str]:
    """Val split'ten bağlam × (GREEDY + SAMPLE) × n_tokens — HAM üretim.

    Satır biçimi genmetrics.parse_sample_file ile uyumludur:
        BAĞLAM: <bağlam> ||| GREEDY: <üretilen>
        BAĞLAM: <bağlam> ||| SAMPLE: <üretilen>
    Bağlam: cümlenin ilk ctx_k kelimesi (vocab dışı elenir). Üretilen
    UNK'lar "<unk>" olarak yazılır. Deterministik (seed).
    """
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
