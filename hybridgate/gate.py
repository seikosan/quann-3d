"""Entropi kapısı + BPE-vocab uzayına adapte edilmiş eğitimsiz indeks retrieval'ı.

Kapı tanımı (görev hipotezi):
    H(p_cloud) > τ  →  p = (1−λ)·p_cloud + λ·p_index
    H(p_cloud) ≤ τ  →  p = p_cloud
H doğal logaritmayla (nat) ölçülür. τ, λ yalnız VAL'de seçilir; TEST tek
evaluation'dır (kapalı kol protokolü — bkz. README.md).

İndeks mekanizması `indexscale/jump.py`'den TAZE ADAPTE (import edilmez):
aynı hiyerarşi (rastgele-projeksiyon gömme → k-means bölgeleri → top_r bölge
→ top_m komşu → softmax(-d²/T) → Laplace-homos takipçi oyu + uniform floor +
unigram karışımı), TEK fark: sembol uzayı kelime-seviyesi değil, CloudLM'in
BPE vocab'ı (m=20000) — böylece p_index p_cloud ile AYNI uzaydadır ve
harmanlama doğrudan tanımlıdır. Kaynak satırları: word_embeddings
jump.py:37-47, çift sayımı jump.py:50-64, takipçi matrisi jump.py:67-80,
payda jump.py:83-90, k-means jump.py:93-109, score jump.py:150-194.

Sabit mekanizma parametreleri kapalı kol val seçimidir (indexscale/run_scale.py:85-96
FIXED_* değerleri; yeniden taranmaz): dim=128, n_clusters=512, ctx_k=3,
top_r=8, top_m=100, temperature=0.1, follower_alpha=1e-4, uni_mix=0.2,
ctx_decay=0.1, unigram_alpha=1.0. min_freq ADAPTASYONDA YOK: BPE vocab'ı
sabit 20000'dir, kelime-sıklık sönlüğü diye bir şey yoktur.

② dersi (R11c indexscale: indeks büyüdükçe PPL monoton kötüleşti, 913→2463 —
RESEARCH.md "Son Deneyler"): bu yüzden kapı, retrieval'ı SEÇİCİ kullanır —
yalnız CloudLM'in emin olmadığı (yüksek entropili) token'larında harmanlar.

CPU-only + deterministik: torch yalnız cloud logits'leri için (çağıran
verir); bu modüldeki indeks yolu numpy/scipy/sklearn, seed=42.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import sparse

# ---- Kapalı kol sabit parametreleri (indexscale/run_scale.py:85-96) ----
SEED: int = 42
FIXED_DIM: int = 128
FIXED_N_CLUSTERS: int = 512
FIXED_CTX_K: int = 3
FIXED_TOP_R: int = 8
FIXED_TOP_M: int = 100
FIXED_TEMPERATURE: float = 0.1
FIXED_FOLLOWER_ALPHA: float = 0.0001
FIXED_UNI_MIX: float = 0.2
FIXED_CTX_DECAY: float = 0.1
FIXED_UNIGRAM_ALPHA: float = 1.0

# Görev ızgarası + genişletme (README.md "τ/λ seçimi": ızgara VAL'de ucuz,
# per-example önbellekleme sonrası maliyeti ~0; entropi dağılımı a priori
# bilinmediğinden geniş aralık taranır).
TAU_GRID: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
LAM_GRID: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)


def cloud_entropy_nats(logits: torch.Tensor) -> torch.Tensor:
    """Satır başına softmax entropisi (nat). logits: (B, V) → (B,).

    H = -Σ p·log p, p = softmax(logits). Sayısal kararlılık için
    log_softmax üzerinden hesaplanır; gradyan gerekmez (no_grad altında).
    """
    logp = torch.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


def word_embeddings_bpe(n_rows: int, dim: int = FIXED_DIM,
                        seed: int = SEED) -> np.ndarray:
    """Deterministik BPE-id gömmeleri (n_rows × dim), L2 normalize.

    `indexscale/jump.py:37-47` (word_embeddings) replikası: seed'li
    default_rng, standart normal, satır normalize. Rastgele-projeksiyon
    uzayında farklı id'ler arası mesafe ANLAM taşımaz (jump.py:161-164 notu);
    güvenilir tek komşu bağlamın kendisidir — mekanizma bu yüzden takipçi
    oyunu ağırlıklı kullanır.
    """
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return emb / norms


def build_follower_pairs(encoded_rows: Sequence[Sequence[int]]
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """(kelime, takipçi) çiftleri — `indexscale/jump.py:50-64` replikası.

    Cümle sonu takipçi taşımaz (zip seq[:-1], seq[1:]); not
    BPETokenizer.encode <eos> eklediğinden (last_content, eos) çifti
    doğal olarak indeks içerisine girer (corpus istatistiğinin parçası).
    """
    words: List[int] = []
    followers: List[int] = []
    for seq in encoded_rows:
        for a, b in zip(seq[:-1], seq[1:]):
            words.append(a)
            followers.append(b)
    return (np.asarray(words, dtype=np.int32),
            np.asarray(followers, dtype=np.int32))


class BpeIndexRetriever:
    """Eğitimsiz BPE-takipçi retrieval'ı: p(next | ctx) — (m,) dağılımı.

    `indexscale/jump.py:112-194` (JumpModel) adaptasyonu; sembol uzayı
    m = BPE vocab (20000). score() çıktısı satır-başına Laplace-homos
    F ile aynıdır ve toplamı 1'dir (jump.py:150-157 ispatı birebir geçerli).
    """

    def __init__(
        self,
        emb: np.ndarray,
        centroids: np.ndarray,
        members: List[np.ndarray],
        follower_mat: sparse.csr_matrix,
        row_denom: np.ndarray,
        alpha: float = FIXED_FOLLOWER_ALPHA,
        unigram_p: np.ndarray = None,
        ctx_k: int = FIXED_CTX_K,
        top_m: int = FIXED_TOP_M,
        n_clusters_use: int = FIXED_TOP_R,
        temperature: float = FIXED_TEMPERATURE,
        ctx_decay: float = FIXED_CTX_DECAY,
        uni_mix: float = FIXED_UNI_MIX,
    ) -> None:
        self.emb = emb
        self.centroids = centroids
        self.members = members
        self.follower_mat = follower_mat   # ham sayım C (csr)
        self.row_denom = row_denom         # rowsum_i + alpha*m
        self.alpha = alpha
        self.unigram_p = unigram_p
        self.ctx_k = ctx_k
        self.top_m = top_m
        self.n_clusters_use = n_clusters_use
        self.temperature = temperature
        self.ctx_decay = ctx_decay
        self.uni_mix = uni_mix

    def score(self, ctx_ids: Sequence[int]) -> np.ndarray:
        """Bağlam için (m,) boyutunda sonraki-token dağılımı (toplamı 1).

        `indexscale/jump.py:150-194` (JumpModel.score) birebir adaptasyon:
        reddiyeye-ağırlıklı bağlam gömmesi → en yakın top_r bölge → bölge
        üyeleri içinde en yakın top_m komşu → softmax(-d²/T) → Laplace-homos
        oy + alpha floor → (1-uni_mix) karışımı.
        """
        if not ctx_ids:
            return self.unigram_p
        ctx_ids = list(ctx_ids)[-self.ctx_k:]
        weights = self.ctx_decay ** np.arange(len(ctx_ids) - 1, -1, -1)
        weights = weights / weights.sum()
        ctx_emb = (self.emb[list(ctx_ids)] * weights[:, None]).sum(axis=0)
        d_c = ((self.centroids - ctx_emb) ** 2).sum(axis=1)
        n_use = min(self.n_clusters_use, self.centroids.shape[0])
        top_clusters = np.argpartition(d_c, n_use - 1)[:n_use]
        cand = np.concatenate([self.members[c] for c in top_clusters])
        d2 = ((self.emb[cand] - ctx_emb) ** 2).sum(axis=1)
        k_nbr = min(self.top_m, cand.shape[0])
        nbr = np.argpartition(d2, k_nbr - 1)[:k_nbr]
        nbr_words = cand[nbr]
        nbr_d2 = d2[nbr]
        logits = -nbr_d2 / self.temperature
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        denom = np.maximum(self.row_denom[nbr_words], 1e-12)
        w_scaled = w / denom
        votes = np.asarray(w_scaled @ self.follower_mat[nbr_words]).ravel()
        floor = float((w * self.alpha / denom).sum())
        p = votes + floor
        if self.uni_mix > 0.0:
            p = (1.0 - self.uni_mix) * p + self.uni_mix * self.unigram_p
        return p


def build_retriever(encoded_rows: Sequence[Sequence[int]], m: int) -> BpeIndexRetriever:
    """İndeks cümlelerinden (BPE id dizileri) tam retriever kur.

    Adımlar run_scale.py:215-248 sırasının birebir adaptasyonu: çift sayımı
    → takipçi matrisi (csr, homoslama matrisin İÇİNDE değil score'da) →
    unigram (alpha=1.0) → gömme + k-means bölgeleri → JumpModel muadili.
    """
    from sklearn.cluster import KMeans

    words, followers = build_follower_pairs(encoded_rows)
    rows = words.astype(np.int64)
    cols = followers.astype(np.int64)
    data = np.ones(rows.shape[0], dtype=np.float64)
    mat = sparse.coo_matrix((data, (rows, cols)), shape=(m, m))
    mat.sum_duplicates()
    follower_mat = mat.tocsr()

    unigram_counts = np.bincount(
        np.asarray(followers, dtype=np.int64), minlength=m).astype(np.float64)
    total_pairs = float(words.shape[0])
    unigram_p = ((unigram_counts + FIXED_UNIGRAM_ALPHA)
                 / (total_pairs + FIXED_UNIGRAM_ALPHA * m)).astype(np.float64)

    row_sums = np.asarray(follower_mat.sum(axis=1)).ravel()
    row_denom = row_sums + FIXED_FOLLOWER_ALPHA * m

    emb = word_embeddings_bpe(m)
    k = min(FIXED_N_CLUSTERS, emb.shape[0])
    km = KMeans(n_clusters=k, random_state=SEED, n_init=3)
    labels = km.fit_predict(emb)
    members: List[np.ndarray] = [
        np.where(labels == c)[0].astype(np.int32) for c in range(k)
    ]

    return BpeIndexRetriever(
        emb=emb, centroids=km.cluster_centers_.astype(np.float32),
        members=members, follower_mat=follower_mat, row_denom=row_denom,
        alpha=FIXED_FOLLOWER_ALPHA, unigram_p=unigram_p,
        n_clusters_use=min(FIXED_TOP_R, k),
    )


# ---- Kapı harmanlaması (vektörleşmiş; per-example log-olasislik üzerinden) ----

def mix_log_prob(log_p_cloud_t: np.ndarray, log_p_index_t: np.ndarray,
                 entropy: np.ndarray, tau: float, lam: float) -> np.ndarray:
    """Harmanlanmış dağılımdan hedefin log-olasisliği (per-example).

    Kural: H > τ ise log[(1−λ)·p_cloud(t) + λ·p_index(t)], değilse log
    p_cloud(t) BİREBİR. λ=0 → p_cloud birebir (log(0) dallarına hiç
    girilmez; test: tests/test_gate.py). Sayısal kararlılık: logaddexp.
    """
    log_p_cloud_t = np.asarray(log_p_cloud_t, dtype=np.float64)
    log_p_index_t = np.asarray(log_p_index_t, dtype=np.float64)
    entropy = np.asarray(entropy, dtype=np.float64)
    if lam == 0.0:
        return log_p_cloud_t.copy()
    gated = entropy > tau
    mixed = np.logaddexp(
        log_p_cloud_t + math.log(1.0 - lam),
        log_p_index_t + math.log(lam),
    )
    out = np.where(gated, mixed, log_p_cloud_t)
    return out


@dataclass(frozen=True)
class GridConfig:
    """Tek (τ, λ) ızgara noktası + VAL sonucu."""
    tau: float
    lam: float
    val_ppl: float
    gate_rate: float  # H > τ olan örnek oranı


def ppl_from_losses(losses: np.ndarray, batch_ids: np.ndarray) -> float:
    """Paket-ortalama CE → PPL; `training/train_wiki.py:449-450` replikası.

    avg = paketlerin (paket-içi ortalama CE) ortalaması; ppl = exp(min(avg, 20)).
    batch_ids: her örneğin paket kimliği (son artık paket ayrı kimlik).
    """
    losses = np.asarray(losses, dtype=np.float64)
    batch_ids = np.asarray(batch_ids)
    unique_ids = np.unique(batch_ids)
    batch_means = np.array([losses[batch_ids == u].mean() for u in unique_ids])
    avg = float(batch_means.mean())
    return math.exp(min(avg, 20.0))


def select_tau_lambda(entropy: np.ndarray, log_p_cloud_t: np.ndarray,
                      log_p_index_t: np.ndarray, batch_ids: np.ndarray,
                      taus: Sequence[float] = TAU_GRID,
                      lams: Sequence[float] = LAM_GRID) -> Tuple[GridConfig, List[GridConfig]]:
    """VAL üzerinde (τ, λ) ızgarası; seçimi loglanabilir tablo + kazanan.

    Seçim kuralı (test ÖNCESİ sabit — README.md): en düşük VAL PPL;
    eşitlikte (1e-9 tolerans) daha küçük λ, o da eşitse daha küçük τ
    (saf CloudLM'e daha yakın nokta kazanır — muhafazakâr bağ).
    """
    results: List[GridConfig] = []
    for tau in taus:
        for lam in lams:
            lp = mix_log_prob(log_p_cloud_t, log_p_index_t, entropy, tau, lam)
            ppl = ppl_from_losses(-lp, batch_ids)
            gate_rate = float((np.asarray(entropy) > tau).mean())
            results.append(GridConfig(tau=tau, lam=lam, val_ppl=ppl,
                                      gate_rate=gate_rate))
    best_val = min(r.val_ppl for r in results)
    tied = [r for r in results if abs(r.val_ppl - best_val) < 1e-9]
    winner = min(tied, key=lambda r: (r.lam, r.tau))
    return winner, results


def gate_context(window: Sequence[int], ctx_k: int = FIXED_CTX_K) -> List[int]:
    """Pencerenin indeks bağlamı: son ctx_k token (ctx_k=3, kapalı kol sabiti).

    CloudLM penceresi (10 token) hedefin 1 öncekisini içerir; indeks de
    aynı hedefi bağlamın SON token'ından sonra tahmin eder → hizalı.
    """
    return list(window)[-ctx_k:]
