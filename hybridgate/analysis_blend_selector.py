#!/usr/bin/env python3
"""Selector analizi — 'indeks ne zaman kazanıyor?' işlenebilir feature ile öngörülebilir mi?
VAL-ONLY (kapalı kol: TEST'e dokunmaz; diyagnostik).

Bağlam (headroom analizi, commit sonrasi): ornek-basi kaynak/secim tavani ~48 PPL
(sabit harmanlama ~68) → ~20 PPL'lik TAVAN, ama bu 'her orneigin kazananini
bilmek' demek. Pratik soru: inference ANINDA gorulebilen feature'lar
(cloud entropisi, indeks oy entropisi, top-2 marj, top-10 kütle) kazananı
ne kadar iyi öngörüyor? AUC yüksek → adaptif seçici (kapı) prototipi değerli;
AUC ~0.5 → tavan erişilemez, harmanlama hikayesi oldugu gibi kalir.

Etiketler (ikisi de raporlanir):
  index_wins   : lpi > lpc (indeks tek başına cloud'u yendi)
  blend_helps  : daima-harmanlama λ=0.3 pure'den iyi (karar-kaplının gerçek hedefi)

Not: lpi (indeksin gerçek token'a verdiği olasılık) inference'da GÖRÜLEMEZ
(hedef bilinmiyor) → feature degil, yalnız analiz ekseni olarak basılır.
Deterministik; split-tohumu = model-tohumu. Koşu:
  /opt/homebrew/bin/python3 -u hybridgate/analysis_blend_selector.py --seed 44
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hybridgate.common import (  # noqa: E402
    BATCH_SIZE, CORPUS_DEFAULT, DEVICE, MAX_TEXTS, SEQ_LEN,
    build_examples, eos_id_of, load_model_and_tokenizer, load_txt,
    log_line, make_batches, split_corpus,
)
from hybridgate.gate import build_retriever, gate_context, mix_log_prob  # noqa: E402
from hybridgate.run_eval import _encode_rows, _forward_logits  # noqa: E402

LOG_DIR = REPO / "logs"
OUT_DIR = REPO / "hybridgate" / "results"
CKPT_BY_SEED = {
    42: "checkpoints/r10_200k_d64/combined_cap_s42",
    43: "checkpoints/r10_200k_d64/combined_cap_s43",
    44: "checkpoints/r10_200k_d64/combined_cap_s44_fixed",
}
LAM = 0.3  # VAL-secili sabit (kapalı)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC (bağlar ortalama rank)."""
    r = stats.rankdata(scores)
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=sorted(CKPT_BY_SEED))
    ap.add_argument("--index-size", type=int, default=159888)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    seed = args.seed
    ckpt_dir = REPO / CKPT_BY_SEED[seed]
    out_path = OUT_DIR / f"selector_s{seed}.json"
    log_path = LOG_DIR / f"run_hybridgate_selector_s{seed}.log"
    LOG_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    def say(msg):
        log_line(log_path, msg)
        print(f"[selector:s{seed}] {msg}", flush=True)

    say(f"SELECTOR ANALİZİ başlatıldı seed={seed} index={args.index_size} limit={args.limit}")
    texts = load_txt(CORPUS_DEFAULT, MAX_TEXTS)
    train, val, _test = split_corpus(texts, seed=seed)
    model, tok, ckpt = load_model_and_tokenizer(ckpt_dir)
    eos_id = eos_id_of(tok)
    val_rows = _encode_rows(tok, val, args.limit)
    val_examples = build_examples(val_rows, SEQ_LEN)
    val_batches = make_batches(val_examples, BATCH_SIZE)
    n_idx = min(int(args.index_size), len(train))
    idx_rows = _encode_rows(tok, train[:n_idx], None)
    retriever = build_retriever(idx_rows, ckpt["vocab_size"])
    say(f"kurulum tamam: val örnek={len(val_examples)} indeks={n_idx} cümle")

    F = {k: [] for k in ("cloud_ent", "idx_ent", "margin2", "top10", "lpi")}
    Y_wins, Y_helps, LPC, LPI = [], [], [], []
    t1 = time.time()
    for bi, batch in enumerate(val_batches):
        ent_b, lpc_b, tgt_b = _forward_logits(model, batch, eos_id)
        lpis = np.empty(len(batch))
        for i, (w, t) in enumerate(batch):
            p = retriever.score(gate_context(w))
            p = np.clip(p, 1e-12, None)
            lpis[i] = np.log(max(float(p[t]), 1e-12))
            s = np.sort(p)[::-1]
            F["idx_ent"].append(float(-(p * np.log(p)).sum()))
            F["margin2"].append(float(s[0] - s[1]))
            F["top10"].append(float(s[:10].sum()))
        F["cloud_ent"].append(ent_b)
        LPC.append(lpc_b); LPI.append(lpis)
        if (bi + 1) % 500 == 0:
            say(f"  geçiş {bi+1}/{len(val_batches)} ({time.time()-t1:.0f}s)")

    lpc = np.concatenate(LPC); lpi = np.concatenate(LPI)
    cloud_ent = np.concatenate(F["cloud_ent"])
    idx_ent = np.asarray(F["idx_ent"]); margin2 = np.asarray(F["margin2"]); top10 = np.asarray(F["top10"])
    lpi_arr = lpi
    mix = mix_log_prob(lpc, lpi_arr, cloud_ent, -1.0, LAM)   # daima-harmanla λ=0.3
    wins = (lpi_arr > lpc).astype(np.int64)
    helps = ((-lpc) > (-mix)).astype(np.int64)               # gain>0 → harmanlama iyi
    say(f"geçiş tamam n={len(lpc)} ({time.time()-t1:.0f}s) | frac_wins={wins.mean():.4f} "
        f"frac_helps={helps.mean():.4f}")

    feats = {"cloud_ent": cloud_ent, "idx_ent": idx_ent,
             "margin2": margin2, "top10": top10, "lpi_not_observable": lpi_arr}
    aucs_wins = {k: round(auc(v, wins), 4) for k, v in feats.items()}
    aucs_helps = {k: round(auc(v, helps), 4) for k, v in feats.items()}
    say(f"AUC[index_wins]:  {aucs_wins}")
    say(f"AUC[blend_helps]: {aucs_helps}")

    out = {
        "study": "hybridgate-selector", "seed": seed, "split_seed": seed,
        "ckpt": str(ckpt_dir), "index_size": n_idx, "device": str(DEVICE),
        "protocol": "VAL-ONLY diyagnostik; TEST okunmadı",
        "n_examples": int(len(lpc)), "lam": LAM,
        "frac_index_wins": round(float(wins.mean()), 4),
        "frac_blend_helps": round(float(helps.mean()), 4),
        "auc_index_wins": aucs_wins, "auc_blend_helps": aucs_helps,
        "note": "lpi inference'da gözlenemez (hedef bilinmez) — yalnız referans ekseni",
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    say(f"JSON -> {out_path}")
    say(f"SELECTOR ANALİZİ TAMAM ({out['runtime_seconds']}s)")


if __name__ == "__main__":
    main()