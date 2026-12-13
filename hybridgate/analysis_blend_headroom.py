#!/usr/bin/env python3
"""Harmanlama headroom analizi — VAL-ONLY (kapalı kol: TEST'e dokunmaz).

Soru (ablation sonrası, commit d279b55): sabit λ=0.3/τ=1.5 harmanlaması
per-token oracle'dan ne kadar uzak? İndeks hangi örnekleri kurtarıyor?
λ eğrisi tepede mi, yamaçta mı?

Ölçümler (hepsi VAL diliminde, run_eval ile BİREBIR aynı kurulum —
_pass_split/_encode_rows import edilir, kopyalanmaz; ölçüm tek kaynak):
  0. SANITY: sabit (τ=1.5, λ=0.3) VAL PPL kayıtlı grid değerini, ve
     (τ=-1, λ=0.3) ablation VAL değerini yeniden üretmeli (±0.05).
  1. İnce λ ızgarası (τ=1.5 kapılı + τ=-1 daima-harmanla): 0.05..0.95
     → tepe + λ=0.3'e göre kazanç. (Seçim-değişkeni tanısı; mekanizma
     parametreleri KAPALI — indexscale dersi gereği yeniden taranmaz.)
  2. Oracle-λ: örnek başına λ* = argmin −log[(1−λ)p_c + λ p_i] (0.01 ızgara,
     λ=0 ve 1 dahil) → adaptif-λ ailesinin TAVANI. Sabit (τ,λ) kapı
     yapılandırmalarının alt kümesi bu ailenin içinde → geçerli üst sınır.
     Oracle-kaynak: örnek başına min(p_cloud, p_index) → sert seçim tavani.
  3. Ayrışım: örnek başına kazanç (daima-harmanla λ=0.3) entropi-dekiline
     göre → kapı hipotezi ("indeks yüksek entropide daha çok işe yarar")
     test edilir; + indeksin tek başına kazandığı örnek oranı.

Protokol: VAL only — TEST okunmaz, yeni iddia üretilmez (diyagnostik).
Deterministik: split-tohumu = model-tohumu (kontaminasyon dersi).
Koşu: /opt/homebrew/bin/python3 -u hybridgate/analysis_blend_headroom.py --seed 44
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hybridgate.common import (  # noqa: E402
    BATCH_SIZE, CORPUS_DEFAULT, DEVICE, MAX_TEXTS, SEQ_LEN,
    build_examples, eos_id_of, load_model_and_tokenizer, load_txt,
    log_line, make_batches, split_corpus,
)
from hybridgate.gate import build_retriever, mix_log_prob, ppl_from_losses  # noqa: E402
from hybridgate.run_eval import _encode_rows, _pass_split  # noqa: E402

LOG_DIR = REPO / "logs"
OUT_DIR = REPO / "hybridgate" / "results"

CKPT_BY_SEED = {
    42: "checkpoints/r10_200k_d64/combined_cap_s42",
    43: "checkpoints/r10_200k_d64/combined_cap_s43",
    44: "checkpoints/r10_200k_d64/combined_cap_s44_fixed",
}
# Kayıtlı VAL PPL'ler (logs/metrics_hybridgate_gated_full*.json grid + ablation log):
# {seed: (gated τ=1.5 λ=0.3, always-blend τ=-1 λ=0.3)}
EXPECTED = {42: (67.8102, 68.34), 43: (68.7223, 69.19), 44: (67.362, 67.83)}
TOL = 0.05


def oracle_lambda_ppl(lpc, lpi, batch_ids):
    """Örnek başına en iyi λ (0..1, 0.01 adım) ile PPL + λ* dağılımı."""
    best = -lpc.copy()                      # λ=0 dallanması (logaddexp'sız)
    best_lam = np.zeros_like(lpc)
    for lam in np.arange(0.01, 1.0, 0.01):
        with np.errstate(divide="ignore"):
            loss = -np.logaddexp(lpc + np.log(1.0 - lam), lpi + np.log(lam))
        better = loss < best
        best = np.where(better, loss, best)
        best_lam = np.where(better, lam, best_lam)
    # λ=1 dallanması
    loss1 = -lpi
    better = loss1 < best
    best = np.where(better, loss1, best)
    best_lam = np.where(better, 1.0, best_lam)
    return best, best_lam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=sorted(CKPT_BY_SEED))
    ap.add_argument("--index-size", type=int, default=159888)
    ap.add_argument("--limit", type=int, default=None, help="smoke: val cümle sınırı")
    args = ap.parse_args()

    seed = args.seed
    ckpt_dir = REPO / CKPT_BY_SEED[seed]
    out_path = OUT_DIR / f"headroom_s{seed}.json"
    log_path = LOG_DIR / f"run_hybridgate_headroom_s{seed}.log"
    LOG_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    def say(msg):
        log_line(log_path, msg)
        print(f"[headroom:s{seed}] {msg}", flush=True)

    say(f"HEADROOM ANALİZİ başlatıldı seed={seed} ckpt={ckpt_dir} "
        f"index={args.index_size} limit={args.limit} device={DEVICE}")

    # --- kurulum (run_eval deseni birebir) ---
    texts = load_txt(CORPUS_DEFAULT, MAX_TEXTS)
    train, val, _test = split_corpus(texts, seed=seed)   # test HİÇ kullanılmaz
    say(f"split train={len(train)} val={len(val)} (test okunmadı)")
    model, tok, ckpt = load_model_and_tokenizer(ckpt_dir)
    eos_id = eos_id_of(tok)
    say(f"ckpt epoch={ckpt['epoch']} val_ppl={ckpt['ppl']:.2f}")

    val_rows = _encode_rows(tok, val, args.limit)
    val_examples = build_examples(val_rows, SEQ_LEN)
    val_batches = make_batches(val_examples, BATCH_SIZE)
    say(f"val örnek={len(val_examples)} paket={len(val_batches)}")

    n_idx = min(int(args.index_size), len(train))
    idx_rows = _encode_rows(tok, train[:n_idx], None)
    retriever = build_retriever(idx_rows, ckpt["vocab_size"])
    say(f"indeks kuruldu: {n_idx} cümle")

    vd = _pass_split(model, retriever, val_batches, eos_id, log_path, "val")
    lpc, lpi, ent = vd["lpc"], vd["lpi"], vd["entropy"]
    bids = vd["batch_ids"]
    say(f"VAL geçişi tamam: n={len(lpc)}")

    # --- 0. SANITY: kayıtlı VAL sayıları ---
    ppl_gated = float(ppl_from_losses(
        -mix_log_prob(lpc, lpi, ent, 1.5, 0.3), bids))
    ppl_always = float(ppl_from_losses(
        -mix_log_prob(lpc, lpi, ent, -1.0, 0.3), bids))
    ppl_pure = float(ppl_from_losses(-lpc, bids))
    exp_g, exp_a = EXPECTED[seed]
    ok = abs(ppl_gated - exp_g) <= TOL and abs(ppl_always - exp_a) <= TOL
    say(f"SANITY gated τ=1.5 λ=0.3: {ppl_gated:.4f} (kayıtlı {exp_g}) | "
        f"always τ=-1 λ=0.3: {ppl_always:.4f} (kayıtlı {exp_a}) | "
        f"pure: {ppl_pure:.4f} | {'OK' if ok else ('SMOKE — kıyas yok' if args.limit else 'HATA — pipeline uyumsuz!')}")
    if not ok and not args.limit:
        sys.exit(2)

    # --- 1. İnce λ ızgarası ---
    grid = []
    for lam in np.arange(0.05, 1.0, 0.05):
        g = float(ppl_from_losses(-mix_log_prob(lpc, lpi, ent, 1.5, float(lam)), bids))
        a = float(ppl_from_losses(-mix_log_prob(lpc, lpi, ent, -1.0, float(lam)), bids))
        grid.append({"lam": round(float(lam), 2), "gated": round(g, 4),
                     "always": round(a, 4)})
    best_g = min(grid, key=lambda r: r["gated"])
    best_a = min(grid, key=lambda r: r["always"])
    say(f"ince λ ızgarası: kapalı kol tepe λ={best_g['lam']} ({best_g['gated']}) | "
        f"daima-harmanla tepe λ={best_a['lam']} ({best_a['always']})")

    # --- 2. Oracle ---
    best_loss, best_lam = oracle_lambda_ppl(lpc, lpi, bids)
    ppl_oracle_lam = float(ppl_from_losses(best_loss, bids))
    oracle_src = float(ppl_from_losses(-np.maximum(lpc, lpi), bids))
    say(f"ORACLE-λ (adaptif tavan): {ppl_oracle_lam:.4f} | μλ*={best_lam.mean():.3f} "
        f"λ*>0.05 oranı={(best_lam > 0.05).mean():.3f}")
    say(f"ORACLE-kaynak (sert seçim tavani): {oracle_src:.4f}")
    say(f"HEADROOM: sabit always-blend {ppl_always:.2f} → oracle {ppl_oracle_lam:.2f} "
        f"= {ppl_always - ppl_oracle_lam:.2f} PPL potansiyel")

    # --- 3. Ayrışım: entropi-dekili × kazanç ---
    # KAZANÇ konvansiyonu: gain = loss_pure − loss_mix; POZİTİF = harmanlama o
    # örnegi iyileştirdi (indeks işe yaradı). (loss = −log p; mix_log_prob log-p döner.)
    gain = (-lpc) - (-mix_log_prob(lpc, lpi, ent, -1.0, 0.3))   # >0 = harmanlama kurtardı
    qs = np.quantile(ent, np.arange(0.0, 1.01, 0.1))
    dec = np.clip(np.digitize(ent, qs[1:-1]), 0, 9)
    deciles = []
    for d in range(10):
        m = dec == d
        if m.sum() == 0:
            continue
        deciles.append({
            "decile": d, "n": int(m.sum()),
            "entropi_ort": round(float(ent[m].mean()), 3),
            "kazan_ort": round(float(gain[m].mean()), 4),
            "kurtarma_orani": round(float((gain[m] > 0).mean()), 4),
        })
    frac_index_better = float((lpi > lpc).mean())
    say(f"AYRIŞIM: indeks tek başına daha iyi olan örnek oranı={frac_index_better:.3f}; "
        f"dekil kazançları: {[d['kazan_ort'] for d in deciles]}")

    out = {
        "study": "hybridgate-headroom", "seed": seed, "split_seed": seed,
        "ckpt": str(ckpt_dir), "index_size": n_idx, "device": str(DEVICE),
        "protocol": "VAL-ONLY diyagnostik; TEST okunmadı; mekanizma parametreleri kapalı",
        "n_val_examples": int(len(lpc)),
        "sanity": {"gated_tau1.5_lam0.3": round(ppl_gated, 4), "expected": exp_g,
                   "always_tau-1_lam0.3": round(ppl_always, 4), "expected_ablation": exp_a,
                   "tolerance": TOL, "ok": bool(ok)},
        "pure_val_ppl": round(ppl_pure, 4),
        "lam_fine_grid": grid,
        "grid_best": {"gated": best_g, "always": best_a},
        "oracle_lambda": {"ppl": round(ppl_oracle_lam, 4),
                          "mean_lam_star": round(float(best_lam.mean()), 4),
                          "frac_lam_gt_0.05": round(float((best_lam > 0.05).mean()), 4),
                          "headroom_vs_fixed_always": round(ppl_always - ppl_oracle_lam, 4)},
        "oracle_source_ppl": round(oracle_src, 4),
        "frac_index_better": round(frac_index_better, 4),
        "entropy_deciles": deciles,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    say(f"JSON -> {out_path}")
    say(f"HEADROOM ANALİZİ TAMAM ({out['runtime_seconds']}s)")


if __name__ == "__main__":
    main()