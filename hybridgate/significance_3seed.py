#!/usr/bin/env python3
"""hybridgate significance — 3-seed per-example paired ΔPPL anlamlılık testi.

Amaç: R11d (s42) + R11e (s43) entropi-kapılı harmanlama sinyalinin (pure→gated
PPL ↓ ~%19-20) ÜÇÜNCÜ seed (s44) ile tutarlılığını ve istatistiksel gücünü ölçmek.
retrieval ekseni (entropi-kapılı retrieval) için 3-seed tablosu + anlamlılık.

YÖNTEM (run_eval.py'yi DEĞİŞTİRMEDEN, aynı fonksiyonları import eder):
  - Her seed için tek GATED geçişi (_pass_split + retriever) hem cloud logp
    (lpc), hem indeks logp (lpi), hem entropi verir → pure ve gated per-example
    logp aynı geçişten türetilir (cloud logits retriever'dan bağımsız).
  - gated_logp = mix_log_prob(lpc, lpi, entropy, tau, lam)  [gate.py TEK kaynak]
  - pure_logp  = lpc
  - Δlogp_i = gated_logp_i - lpc_i  (per-example; >0 → gated o örnekte iyi)
  - PPL = ppl_from_losses(-logp, batch_ids)  [train_wiki.py:449-450 replikası]
  - τ/λ DONMUŞ: her seed'in kendi gated_full metrics JSON'ından okunur
    (VAL'de seçilmiş; burada yeniden seçilmez → test tek evaluation korunur).

İSTATİSTİK (scipy YOK — elle):
  - Per-example: paired bootstrap CI (mean Δlogp, B=10000) + Wilcoxon işaretli
   秩lar (n büyük → normal yaklaşım, tie-düzeltmeli).
  - Seed-seviyesi: 3 seed ΔPPL → işaret tutarlılığı + Wilcoxon (n≤10 → TAM
    enumerasyon) + mean ΔPPL bootstrap CI (seed yeniden örnekleme).
  - DÜRÜST UYARI: n=3 seed → Wilcoxon iki-yanlı p EN AZ 0.25 (p<0.05'e ulaşamaz).
    Per-example güç (285k örnek) "örneklem gürültüsü değil" der; seed-seviyesi
    "model değişkenliği" dir. İkisi birlikte raporlanır, yumuşatılmaz.

KULLANIM (repo kökünden, CPU-ONLY):
    python3 -u hybridgate/significance_3seed.py            # mevcut seed'ler
    python3 -u hybridgate/significance_3seed.py --seeds 42,43
Çıktı: stdout markdown tablo + hybridgate/results/significance_3seed.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hybridgate.common import (  # noqa: E402
    BATCH_SIZE,
    CORPUS_DEFAULT,
    DEVICE,
    MAX_TEXTS,
    SEQ_LEN,
    build_examples,
    eos_id_of,
    load_model_and_tokenizer,
    load_txt,
    make_batches,
    split_corpus,
)
from hybridgate.gate import (  # noqa: E402
    build_retriever,
    mix_log_prob,
    ppl_from_losses,
)
from hybridgate.run_eval import _encode_rows, _pass_split  # noqa: E402

LOG_DIR = REPO / "logs"
OUT_DIR = REPO / "hybridgate" / "results"

# Seed konfigürasyonu. gated_metrics: τ/λ + sanity-check (raporlanan test_ppl).
# Metrics JSON'u henüz yoksa seed ATLANIR (analyze_seed None döner) → s45/46/47
# için R12 kuyruğu (training/shell/run_r12_seeds454647.sh) eval fazını bitirene
# kadar beklenir; kuyruk sonundaki significance koşumu 6 seed'i analiz eder.
SEEDS: List[Dict[str, Any]] = [
    {"seed": 42, "split_seed": 42,
     "ckpt": "checkpoints/r10_200k_d64/combined_cap_s42",
     "gated_metrics": "logs/metrics_hybridgate_gated_full.json",
     "pure_metrics": "logs/metrics_hybridgate_pure_r10s42.json"},
    {"seed": 43, "split_seed": 43,
     "ckpt": "checkpoints/r10_200k_d64/combined_cap_s43",
     "gated_metrics": "logs/metrics_hybridgate_gated_full_s43split43.json",
     "pure_metrics": "logs/metrics_hybridgate_pure_r10s43split43.json"},
    {"seed": 44, "split_seed": 44,
     "ckpt": "checkpoints/r10_200k_d64/combined_cap_s44_fixed",
     "gated_metrics": "logs/metrics_hybridgate_gated_full_s44split44.json",
     "pure_metrics": "logs/metrics_hybridgate_pure_r10s44split44.json"},
    # R12 (kullanıcı kararı 2026-12-13, "(a) yapalım"): düzeltmeli protokol seed'leri.
    # s42/s43 protokol-karışık uyarısı için bkz. RESEARCH.md Son Deneyler (significance satırı).
    {"seed": 45, "split_seed": 45,
     "ckpt": "checkpoints/r10_200k_d64/combined_cap_s45_fixed",
     "gated_metrics": "logs/metrics_hybridgate_gated_full_r12s45split45.json",
     "pure_metrics": "logs/metrics_hybridgate_pure_r12s45split45.json"},
    {"seed": 46, "split_seed": 46,
     "ckpt": "checkpoints/r10_200k_d64/combined_cap_s46_fixed",
     "gated_metrics": "logs/metrics_hybridgate_gated_full_r12s46split46.json",
     "pure_metrics": "logs/metrics_hybridgate_pure_r12s46split46.json"},
    {"seed": 47, "split_seed": 47,
     "ckpt": "checkpoints/r10_200k_d64/combined_cap_s47_fixed",
     "gated_metrics": "logs/metrics_hybridgate_gated_full_r12s47split47.json",
     "pure_metrics": "logs/metrics_hybridgate_pure_r12s47split47.json"},
]


# --------------------------------------------------------------------------- #
#  İstatistik yardımcıları (scipy yok — elle)
# --------------------------------------------------------------------------- #
def _norm_sf(z: float) -> float:
    """İki-yanlı normal üst-kuyruk: 2*(1-Phi(|z|)) = erfc(|z|/sqrt2)."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def wilcoxon_signed_rank(diff: np.ndarray) -> Tuple[float, float, str]:
    """Wilcoxon işaretli秩lar testi (scipy'siz). Returns (stat, p, method).

    n<=10 → TAM enumerasyon (2^n işaret deseni); n>10 → normal yaklaşım
    (tie-düzeltmeli). İki-yanlı p. Sıfır farklar atılır.
    """
    diff = np.asarray(diff, dtype=np.float64)
    diff = diff[diff != 0.0]
    n = int(diff.size)
    if n == 0:
        return (0.0, 1.0, "empty")
    absd = np.abs(diff)
    # ortalama秩 (tie-düzeltmeli)
    order = np.argsort(absd, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_abs = absd[order]
    i = 0
    tie_sizes: List[int] = []
    while i < n:
        j = i
        while j + 1 < n and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-indexed ortalama rank
        ranks[order[i:j + 1]] = avg_rank
        tie_sizes.append(j - i + 1)
        i = j + 1
    signs = np.sign(diff)
    w_plus = float(ranks[signs > 0].sum())
    if n <= 10:
        # TAM enumerasyon: tüm 2^n işaret deseni. İki-yanlı p = 2*min(üst-kuyruk, alt-kuyruk).
        # DÜZELTME (2026-12-13): eskiden SADECE 2*P(W>=w_plus) → w_plus=0 (tüm işaretler
        # aynı yönde,ör. 3/3 seed aynı) iken p=1.0 veriyordu; doğru iki-yanlı exact p=0.25 (n=3).
        # min(geq,leq) ile her iki kuyruk sayılır. Per-example (n>10) normal-approx kullanır, etkilenmez.
        total = 0
        geq = 0
        leq = 0
        for mask in range(1 << n):
            w = 0.0
            for k in range(n):
                if mask & (1 << k):
                    w += ranks[k]
            total += 1
            if w >= w_plus - 1e-9:
                geq += 1
            if w <= w_plus + 1e-9:
                leq += 1
        p = min(1.0, 2.0 * min(geq, leq) / total)
        return (w_plus, p, f"exact(n={n})")
    # Normal yaklaşım + tie-düzeltme
    mean = n * (n + 1) / 4.0
    tie_corr = sum(t ** 3 - t for t in tie_sizes) / 48.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr
    if var <= 0:
        return (w_plus, 1.0, "degenerate")
    z = (w_plus - mean) / math.sqrt(var)
    return (w_plus, _norm_sf(z), f"normal-approx(n={n},z={z:.1f})")


def bootstrap_ci_mean(x: np.ndarray, B: int = 10000, seed: int = 0,
                      alpha: float = 0.05) -> Tuple[float, float]:
    """Mean için percentiles bootstrap CI (yeniden örnekleme)."""
    rng = np.random.default_rng(seed)
    n = int(x.size)
    means = np.empty(B, dtype=np.float64)
    for b in range(B):
        means[b] = float(x[rng.integers(0, n, n)].mean())
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi)


# --------------------------------------------------------------------------- #
#  Seed analizi
# --------------------------------------------------------------------------- #
def analyze_seed(cfg: Dict[str, Any], verbose: bool = True) -> Optional[Dict[str, Any]]:
    """Tek seed: gated geçişi → per-example Δlogp → PPL + bootstrap + Wilcoxon."""
    seed = int(cfg["seed"])  # type: ignore[arg-type]
    split_seed = int(cfg["split_seed"])  # type: ignore[arg-type]
    ckpt_dir = REPO / str(cfg["ckpt"])  # type: ignore[operator]
    gated_metrics_path = REPO / str(cfg["gated_metrics"])  # type: ignore[operator]
    pure_metrics_path = REPO / str(cfg["pure_metrics"])  # type: ignore[operator]

    if not gated_metrics_path.exists():
        if verbose:
            print(f"[seed {seed}] ATLANDI: gated_metrics yok ({gated_metrics_path.name}) "
                  f"— watcher (s44) henüz koşmadıysa beklenir.")
        return None
    gated_m = json.loads(gated_metrics_path.read_text(encoding="utf-8"))
    selected = gated_m["gated"]["selected"]
    tau = float(selected["tau"])  # type: ignore[index]
    lam = float(selected["lam"])  # type: ignore[index]
    reported_gated_ppl = gated_m["gated"]["test_ppl"]
    reported_pure_ppl = (json.loads(pure_metrics_path.read_text(encoding="utf-8"))["pure"]["test_ppl"]
                         if pure_metrics_path.exists() else None)

    t0 = time.time()
    # corpus + split (run_eval ile birebir)
    texts = load_txt(CORPUS_DEFAULT, MAX_TEXTS)
    train, val, test = split_corpus(texts, seed=split_seed)
    model, tok, ckpt = load_model_and_tokenizer(ckpt_dir)
    eos_id = eos_id_of(tok)
    test_rows = _encode_rows(tok, test, None)
    test_examples = build_examples(test_rows, SEQ_LEN)
    test_batches = make_batches(test_examples, BATCH_SIZE)

    # indeks = TAM train (orijinal gated_full koşullarını replike eder)
    n_idx = len(train)
    idx_rows = _encode_rows(tok, train[:n_idx], None)
    retriever = build_retriever(idx_rows, ckpt["vocab_size"])

    # TEK gated geçişi → lpc (cloud) + lpi (index) + entropy + batch_ids
    log_path = LOG_DIR / f"run_significance_s{seed}.log"
    data = _pass_split(model, retriever, test_batches, eos_id, log_path, f"test_s{seed}")

    lpc = data["lpc"]
    lpi = data["lpi"]
    entropy = data["entropy"]
    batch_ids = data["batch_ids"]

    gated_logp = mix_log_prob(lpc, lpi, entropy, tau, lam)
    pure_ppl = ppl_from_losses(-lpc, batch_ids)
    gated_ppl = ppl_from_losses(-gated_logp, batch_ids)

    # sanity: hesaplanan PPL raporlananla eşleşmeli (aynı fonksiyon+τ/λ)
    sanity_pure = (abs(pure_ppl - reported_pure_ppl) < 0.5) if reported_pure_ppl else None
    sanity_gated = abs(gated_ppl - reported_gated_ppl) < 0.5

    delta_logp = gated_logp - lpc  # per-example (>): gated iyi)
    delta_ppl = gated_ppl - pure_ppl
    gate_rate = float(np.mean(entropy > tau))
    mean_delta = float(delta_logp.mean())
    ci_lo, ci_hi = bootstrap_ci_mean(delta_logp, B=10000, seed=1000 + seed)
    w_stat, w_p, w_method = wilcoxon_signed_rank(delta_logp)

    result = {
        "seed": seed, "split_seed": split_seed, "ckpt": str(cfg["ckpt"]),
        "tau": tau, "lam": lam, "index_size": n_idx,
        "n_examples": int(lpc.size),
        "pure_ppl": round(pure_ppl, 4), "gated_ppl": round(gated_ppl, 4),
        "delta_ppl": round(delta_ppl, 4),
        "delta_ppl_pct": round(100.0 * delta_ppl / pure_ppl, 3),
        "reported_pure_ppl": reported_pure_ppl,
        "reported_gated_ppl": reported_gated_ppl,
        "sanity_pure_match": sanity_pure, "sanity_gated_match": sanity_gated,
        "gate_rate": round(gate_rate, 4),
        "mean_delta_logp": round(mean_delta, 6),
        "mean_delta_logp_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "wilcoxon_stat": round(w_stat, 2), "wilcoxon_p": w_p, "wilcoxon_method": w_method,
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print(f"[seed {seed}] pure={pure_ppl:.2f} gated={gated_ppl:.2f} "
              f"ΔPPL={delta_ppl:+.2f} ({result['delta_ppl_pct']:+.2f}%) "
              f"τ={tau} λ={lam} gate_rate={gate_rate:.3f} "
              f"sanity(pure={sanity_pure},gated={sanity_gated}) "
              f"meanΔlogp={mean_delta:+.5f} CI95=[{ci_lo:+.5f},{ci_hi:+.5f}] "
              f"wilcoxon p={w_p:.2e} ({w_method}) [{result['seconds']}s]")
    return result


def seed_level(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Seed-seviyesi: 3 seed ΔPPL → işaret tutarlılığı + Wilcoxon (exact) + bootstrap."""
    delta_ppls = np.array([float(r["delta_ppl"]) for r in per_seed], dtype=np.float64)
    n = int(delta_ppls.size)
    signs = np.sign(delta_ppls)
    n_neg = int((signs < 0).sum())
    n_pos = int((signs > 0).sum())
    w_stat, w_p, w_method = wilcoxon_signed_rank(delta_ppls)
    mean_delta = float(delta_ppls.mean())
    ci_lo, ci_hi = bootstrap_ci_mean(delta_ppls, B=10000, seed=7)
    return {
        "n_seeds": n,
        "delta_ppl_per_seed": [round(float(d), 4) for d in delta_ppls],
        "delta_ppl_pct_per_seed": [round(float(r["delta_ppl_pct"]), 3) for r in per_seed],
        "sign_consistency": f"{max(n_neg, n_pos)}/{n} aynı işaret "
                            f"({'gated daha iyi (hepsi↓)' if n_neg == n else 'karışık'})",
        "mean_delta_ppl": round(mean_delta, 4),
        "mean_delta_ppl_ci95_seed_bootstrap": [round(ci_lo, 4), round(ci_hi, 4)],
        "wilcoxon_seed_level": {"stat": round(w_stat, 2), "p": w_p, "method": w_method},
        # DÜZELTME (2026-12-13): alt-sınır eskiden 2**-n idi (bir-yanlı değer; n=3→0.125
        # yazıyordu). İki-yanlı exact Wilcoxon alt-sınırı 2**(1-n): n=3→0.25, n=6→0.031.
        "honest_note": (
            f"n={n} seed → Wilcoxon iki-yanlı exact p EN AZ {min(1.0, 2.0 ** (1 - n)) if n <= 10 else 0:.3f}"
            + (" (p<0.05 mümkün değil)." if n < 6 else " (p<0.05'e n≥6'da ulaşılabilir).")
            + " Per-example güç (n≈285k/seed) örneklem gürültüsünü "
            "eler; seed-seviyesi model değişkenliğini gösterir. İkisi birlikte yorumlanır."
        ),
    }


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="hybridgate 3-seed per-example ΔPPL anlamlılık testi (CPU-ONLY)")
    ap.add_argument("--seeds", type=str, default=None, help="virgülle ayrılmış seed filtresi (ör. 42,43)")
    ap.add_argument("--config", type=Path, default=None,
                    help="JSON dosyası: SEEDS listesini geçersiz kılar (ör. R13 homojen rerun konfigi)")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "significance_3seed.json")
    args = ap.parse_args()

    only = None
    if args.seeds:
        only = {int(s) for s in args.seeds.split(",")}
    seeds_cfg: List[Dict[str, Any]] = SEEDS
    if args.config:
        seeds_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    print(f"=== hybridgate significance — CPU-ONLY (DEVICE={DEVICE}), "
          f"run_eval.py import (değişiklik yok) ===")
    per_seed: List[Dict[str, Any]] = []
    for cfg in seeds_cfg:
        if only is not None and int(cfg["seed"]) not in only:  # type: ignore[arg-type]
            continue
        r = analyze_seed(cfg, verbose=True)
        if r is not None:
            per_seed.append(r)

    if not per_seed:
        print("HİÇBİR seed analiz edilemedi (gated_metrics JSON'ları yok).")
        sys.exit(1)

    seed_stats = seed_level(per_seed)

    # markdown tablo
    print("\n## Per-seed (per-example paired, tam test split)")
    print("| seed | pure PPL | gated PPL | ΔPPL | Δ% | τ | λ | gate_rate | meanΔlogp [CI95] | Wilcoxon p |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in per_seed:
        ci = r["mean_delta_logp_ci95"]
        print(f"| s{r['seed']} | {r['pure_ppl']:.2f} | {r['gated_ppl']:.2f} | "
              f"{r['delta_ppl']:+.2f} | {r['delta_ppl_pct']:+.2f}% | {r['tau']} | {r['lam']} | "
              f"{r['gate_rate']:.3f} | {r['mean_delta_logp']:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}] | "
              f"{r['wilcoxon_p']:.2e} |")

    print("\n## Seed-seviyesi (model değişkenliği)")
    print(f"- ΔPPL/seed: {seed_stats['delta_ppl_per_seed']}  (Δ%: {seed_stats['delta_ppl_pct_per_seed']})")
    print(f"- İşaret tutarlılığı: {seed_stats['sign_consistency']}")
    print(f"- mean ΔPPL: {seed_stats['mean_delta_ppl']:+.2f}  "
          f"CI95(seed-bootstrap)={seed_stats['mean_delta_ppl_ci95_seed_bootstrap']}")
    print(f"- Wilcoxon (seed): p={seed_stats['wilcoxon_seed_level']['p']:.3f} "
          f"({seed_stats['wilcoxon_seed_level']['method']})")
    print(f"- DÜRÜST: {seed_stats['honest_note']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"study": "hybridgate-significance", "device": DEVICE,
               "per_seed": per_seed, "seed_level": seed_stats}
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n→ JSON: {args.out}")


if __name__ == "__main__":
    main()