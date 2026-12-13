#!/usr/bin/env python3
"""hybridgate — R10 s42 combined+cap CloudLM + entropi kapısı + eğitimsiz indeks.

Kullanım (repo kökünden, CPU-ONLY):
    python3 -u hybridgate/run_eval.py --mode pure  --tag pure_r10s42
    python3 -u hybridgate/run_eval.py --mode gated --tag gated_50k  --index-size 50000
    python3 -u hybridgate/run_eval.py --mode gated --tag gated_full --index-size 159888
    # duman (protokol dışı kısaltma):
    python3 -u hybridgate/run_eval.py --mode gated --tag smoke --index-size 5000 \
        --max-eval-sentences 2000

Protokol (kapalı kol — bkz. hybridgate/README.md):
  1. corpus + 80/10/10 split (seed=42; train_wiki.py:117-132 replikası)
  2. checkpoint (R10 s42 combined+cap best) + BPE yükle (CPU, eval)
  3. val/test örnekleri (≥11 BPE token; 10→1 pencereler; batch 64)
  4. [gated] indeks: train split'in ilk N cümlesi (BPE takipçi retrieval'ı)
  5. VAL geçişi: p_cloud entropisi + hedef log-olasisliği; [gated] p_index;
     (τ,λ) ızgarası VAL'de seçilir, seçim + tablo loglanır
  6. TEST: TEK evaluation (pure veya seçilen τ/λ ile gated)
  7. SAMPLE üretimi (val bağlamları) + genmetrics MODÜLÜYLE ölçüm

Çıktılar (append-only log; kök-göreli):
    logs/run_hybridgate_<tag>.log         adım başlıklı koşu log'u
    logs/metrics_hybridgate_<tag>.json    PPL'ler + seçilen τ/λ + protokol
    hybridgate/results/samples_<tag>.txt  ham üretim örnekleri
    genmetrics/results/hybridgate_<tag>.json  genmetrics import ile örnek metrikleri
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hybridgate.common import (  # noqa: E402
    BATCH_SIZE,
    CORPUS_DEFAULT,
    CKPT_DIR_DEFAULT,
    DEVICE,
    MAX_TEXTS,
    SEQ_LEN,
    SHUFFLE_SEED,
    SPLIT_SEED,
    build_examples,
    eos_id_of,
    load_model_and_tokenizer,
    load_txt,
    log_line,
    make_batches,
    split_corpus,
    step_header,
)
from hybridgate.gate import (  # noqa: E402
    BpeIndexRetriever,
    build_follower_pairs,
    build_retriever,
    cloud_entropy_nats,
    gate_context,
    mix_log_prob,
    select_tau_lambda,
    ppl_from_losses,
)

# genmetrics MODÜLÜ import edilir (kopyalanmaz) — ölçüm tanımı tek kaynak.
GENMETRICS_DIR = REPO / "genmetrics"
if str(GENMETRICS_DIR) not in sys.path:
    sys.path.insert(0, str(GENMETRICS_DIR))
from metrics import (  # noqa: E402
    compression_ratio,
    distinct_n_per_gen,
    generation_metrics,
    parse_sample_file,
)

LOG_DIR = REPO / "logs"
RESULTS_DIR = REPO / "hybridgate" / "results"
GENMETRICS_OUT_DIR = REPO / "genmetrics" / "results"

TOTAL_STEPS = 7
_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
GEN_TEMP: float = 0.8  # SAMPLE üretim sıcaklığı (indexscale sabiti)


@torch.no_grad()
def _forward_logits(model, batch: Sequence[Tuple[List[int], int]],
                    eos_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch için cloud logits → (entropi nat, hedef log-p-cloud, hedef id).

    Mask = (inputs != 0) & (inputs != eos) — train_wiki.py:442 ile aynı.
    Entropi `cloud_entropy_nats` (gate.py); log-p hedefin kendi token'ından.
    """
    inputs = torch.tensor([w for w, _ in batch], dtype=torch.long, device=DEVICE)
    targets = torch.tensor([t for _, t in batch], dtype=torch.long, device=DEVICE)
    mask = (inputs != 0) & (inputs != eos_id)
    logits, _, _ = model(inputs, mask)
    logp = torch.log_softmax(logits, dim=-1)
    entropy = cloud_entropy_nats(logits).cpu().numpy().astype(np.float64)
    lpc = logp[np.arange(inputs.shape[0]), targets].cpu().numpy().astype(np.float64)
    return entropy, lpc, targets.cpu().numpy()


def _pass_split(model, retriever: Optional[BpeIndexRetriever],
                batches: List[List[Tuple[List[int], int]]], eos_id: int,
                log_path: Path, split_name: str, log_every_batches: int = 200
                ) -> Dict[str, np.ndarray]:
    """Bir split'in tamamı için per-example entropi/lpc (+ varsa lpi) dizileri.

    Returns:
        {"entropy", "lpc", "lpi" (gated ise), "batch_ids", "targets"}
    """
    entropies: List[np.ndarray] = []
    lpcs: List[np.ndarray] = []
    lpis: List[np.ndarray] = []
    batch_ids: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    t0 = time.time()
    for bi, batch in enumerate(batches):
        ent, lpc, tgt = _forward_logits(model, batch, eos_id)
        entropies.append(ent)
        lpcs.append(lpc)
        targets_all.append(tgt)
        batch_ids.append(np.full(len(batch), bi, dtype=np.int64))
        if retriever is not None:
            lpis.append(np.array([
                np.log(max(float(retriever.score(gate_context(w))[t]), 1e-12))
                for w, t in batch
            ], dtype=np.float64))
        if (bi + 1) % log_every_batches == 0:
            log_line(log_path, f"{split_name} geçiş: {bi + 1}/{len(batches)} "
                               f"paket ({time.time() - t0:.0f}s)")
    out: Dict[str, np.ndarray] = {
        "entropy": np.concatenate(entropies),
        "lpc": np.concatenate(lpcs),
        "batch_ids": np.concatenate(batch_ids),
        "targets": np.concatenate(targets_all),
    }
    if retriever is not None:
        out["lpi"] = np.concatenate(lpis)
    return out


def _generate_samples(model, retriever: Optional[BpeIndexRetriever],
                      tok, val_texts: Sequence[str], tau: float, lam: float,
                      n_samples: int, n_tokens: int) -> List[str]:
    """Val bağlamlarından GREEDY + SAMPLE üretimi (kapı: mod=seçili yapılandırma).

    Bağlam: cümlenin ilk ≤3 BPE token'ı (prompt); her adımda cloud dağılımı
    + (gated ise) son-3-token indeks bağlamı; kapı H > τ ise harmanlar.
    SAMPLE: T=0.8, rng seed=42 (deterministik); eos örneklenirse dur.
    Satır biçimi genmetrics.parse_sample_file uyumlu:
        BAĞLAM: <bağlam> ||| GREEDY: <üretilen>
    """
    rng = np.random.default_rng(SHUFFLE_SEED)
    eos_id = tok._tokenizer.token_to_id("<eos>") or 1
    lines: List[str] = []
    with torch.no_grad():  # üretim geçişi de gradyan grafı kurmaz
        for text in val_texts[:n_samples]:
            ids = tok.encode(text)
            if ids and ids[-1] == eos_id:
                ids = ids[:-1]
            prompt = ids[:3]
            if not prompt:
                continue
            ctx_text = tok.decode(prompt)
            for mode, temp in (("GREEDY", 0.0), ("SAMPLE", GEN_TEMP)):
                cur = list(prompt)
                gen: List[int] = []
                for _ in range(n_tokens):
                    tokens = torch.tensor([cur], dtype=torch.long, device=DEVICE)
                    mask = (tokens != 0) & (tokens != eos_id)
                    logits, _, _ = model(tokens, mask)
                    cloud = torch.softmax(logits[0], dim=-1)
                    p = cloud
                    if retriever is not None:
                        h = float(cloud_entropy_nats(logits)[0])
                        if h > tau:
                            p_index = torch.tensor(retriever.score(cur), dtype=torch.float32)
                            p = (1.0 - lam) * cloud + lam * p_index
                    if temp <= 0.0:
                        nxt = int(torch.argmax(p).item())
                    else:
                        probs = (p / p.sum()).clamp(min=1e-12)
                        probs = probs / probs.sum()
                        # FIXED (denetim O11): torch.multinomial tohumsuz
                        # global RNG kullanıyordu → SAMPLE çıktıları
                        # yeniden üretilemezdi (docstring'deki "seed=42
                        # deterministik" vaadi yalandı). Artık :163'teki
                        # tohumlu numpy rng örnekliyor → deterministik.
                        p_np = probs.detach().cpu().numpy().astype(np.float64)
                        p_np = p_np / p_np.sum()  # float64 tol. için yeniden normalize
                        nxt = int(rng.choice(p_np.size, p=p_np))
                    if nxt == eos_id:
                        break
                    gen.append(nxt)
                    cur = cur + [nxt]
                lines.append(f"BAĞLAM: {ctx_text} ||| {mode}: {tok.decode(gen)}")
    return lines


def _score_samples_file(samples_path: Path) -> Dict[str, object]:
    """Sample dosyasını genmetrics MODÜLÜYLE ölçer (indexscale deseni, import)."""
    lines = parse_sample_file(samples_path)
    per_mode: Dict[str, Dict[str, float]] = {}
    for mode in ("GREEDY", "SAMPLE"):
        sel = [ln for ln in lines if ln.mode == mode]
        if not sel:
            continue
        gens = [ln.tokens for ln in sel]
        gm = [generation_metrics(g) for g in gens]
        per_mode[mode] = {
            "n": float(len(sel)),
            "distinct_1": distinct_n_per_gen(gens, 1),
            "distinct_2": distinct_n_per_gen(gens, 2),
            "repetition_rate_4": float(np.mean([m["repetition_rate_4"] for m in gm])),
            "ttr": float(np.mean([m["ttr"] for m in gm])),
            "max_repeat_run": float(max(m["max_repeat_run"] for m in gm)),
            "compression_ratio": compression_ratio(" ".join(ln.text for ln in sel)),
        }
    return {"n_lines": float(len(lines)), "per_mode": per_mode}


def _encode_rows(tok, texts: Sequence[str], limit: Optional[int]) -> List[List[int]]:
    """Metinleri BPE id'ye çevir (encode <eos> ekler; limit varsa ilk N cümle)."""
    sel = texts if limit is None else texts[:limit]
    return [tok.encode(t) for t in sel]


def run_pipeline(mode: str, tag: str, index_size: Optional[int],
                 corpus: Path, ckpt_dir: Path,
                 max_eval_sentences: Optional[int], gen_n: int,
                 gen_tokens: int, split_seed: int = SPLIT_SEED,
                 force_tau: Optional[float] = None,
                 force_lam: Optional[float] = None) -> Dict[str, object]:
    """Tek koşunun uçtan uca pipeline'ı; metrics payload'ını döndürür."""
    if not _TAG_RE.match(tag):
        raise ValueError(f"geçersiz tag: {tag!r}")
    if mode not in ("pure", "gated"):
        raise ValueError(f"mode pure|gated olmalı: {mode!r}")
    if mode == "gated" and (index_size is None or index_size <= 0):
        raise ValueError("gated mod için --index-size pozitif zorunlu")

    log_path = LOG_DIR / f"run_hybridgate_{tag}.log"
    metrics_path = LOG_DIR / f"metrics_hybridgate_{tag}.json"
    samples_path = RESULTS_DIR / f"samples_{tag}.txt"
    genmetrics_path = GENMETRICS_OUT_DIR / f"hybridgate_{tag}.json"
    smoke = max_eval_sentences is not None
    step_seconds: Dict[str, float] = {}
    t_start = time.time()

    def header(step: int, msg: str) -> None:
        step_header(log_path, step, TOTAL_STEPS, msg)

    # ---- 1/7 corpus + split ----
    t0 = time.time()
    header(1, f"corpus yükle + 80/10/10 split (seed={split_seed}) corpus={corpus.name} "
              f"max_texts={MAX_TEXTS}" + (" [DUMAN]" if smoke else ""))
    texts = load_txt(corpus, MAX_TEXTS)
    train, val, test = split_corpus(texts, seed=split_seed)
    step_seconds["split"] = round(time.time() - t0, 2)
    log_line(log_path, f"corpus={len(texts)} split train={len(train)} "
                       f"val={len(val)} test={len(test)}")
    print(f"[hybridgate:{tag}] split train={len(train)} val={len(val)} test={len(test)}")

    # ---- 2/7 checkpoint + BPE (CPU, eval) ----
    t0 = time.time()
    header(2, f"checkpoint + BPE yükle (device={DEVICE}, eval) ckpt_dir={ckpt_dir}")
    model, tok, ckpt = load_model_and_tokenizer(ckpt_dir)
    eos_id = eos_id_of(tok)
    bpe_canon = REPO / "checkpoints" / "r10_200k_d64" / "baseline_s42" / "wiki_bpe.json"
    bpe_ok = bpe_canon.exists() and (ckpt_dir / "wiki_bpe.json").read_bytes() == bpe_canon.read_bytes()
    step_seconds["load"] = round(time.time() - t0, 2)
    log_line(log_path, f"ckpt epoch={ckpt['epoch']} val_ppl={ckpt['ppl']:.2f} "
                       f"config={ckpt['config']} memory={ckpt.get('memory_config')}")
    log_line(log_path, f"vocab={ckpt['vocab_size']} ego_trace_yüklendi="
                       f"{'ego_trace' in ckpt} BPE_kanonik_eşleşme={bpe_ok}")
    print(f"[hybridgate:{tag}] model yüklendi: epoch={ckpt['epoch']} "
          f"val_ppl={ckpt['ppl']:.2f} BPE_kanonik={bpe_ok}")

    # ---- 3/7 val/test örnekleri ----
    t0 = time.time()
    header(3, f"örnekler: ≥{SEQ_LEN + 1} BPE token filtresi + {SEQ_LEN}→1 pencere + "
              f"batch {BATCH_SIZE} (shuffle seed={SHUFFLE_SEED})"
              + (f" [DUMAN: ilk {max_eval_sentences} cümle]" if smoke else ""))
    val_rows = _encode_rows(tok, val, max_eval_sentences)
    test_rows = _encode_rows(tok, test, max_eval_sentences)
    val_texts_f = [t for t, r in zip(val, val_rows) if len(r) >= SEQ_LEN + 1]
    test_texts_f = [t for t, r in zip(test, test_rows) if len(r) >= SEQ_LEN + 1]
    val_examples = build_examples(val_rows, SEQ_LEN)
    test_examples = build_examples(test_rows, SEQ_LEN)
    val_batches = make_batches(val_examples, BATCH_SIZE)
    test_batches = make_batches(test_examples, BATCH_SIZE)
    step_seconds["examples"] = round(time.time() - t0, 2)
    log_line(log_path, f"val: {len(val_texts_f)} cümle → {len(val_examples)} örnek "
                       f"({len(val_batches)} paket) | test: {len(test_texts_f)} cümle "
                       f"→ {len(test_examples)} örnek ({len(test_batches)} paket)")
    print(f"[hybridgate:{tag}] val {len(val_examples)} örnek, "
          f"test {len(test_examples)} örnek")

    # ---- 4/7 indeks (yalnız gated) ----
    retriever: Optional[BpeIndexRetriever] = None
    index_info: Dict[str, object] = {}
    if mode == "gated":
        t0 = time.time()
        n_idx = min(int(index_size), len(train))
        header(4, f"indeks kur: train split'in ilk {n_idx} cümlesi "
                  f"(istenen={index_size}; BPE takipçi çiftleri + k-means bölgeleri)")
        idx_rows = _encode_rows(tok, train[:n_idx], None)
        retriever = build_retriever(idx_rows, ckpt["vocab_size"])
        words, _ = build_follower_pairs(idx_rows)
        index_info = {
            "index_size_requested": int(index_size),
            "index_sentences_actual": n_idx,
            "index_pairs": int(words.shape[0]),
            "symbol_space_m": int(ckpt["vocab_size"]),
        }
        step_seconds["index"] = round(time.time() - t0, 2)
        log_line(log_path, f"indeks çiftleri={words.shape[0]} m={ckpt['vocab_size']} "
                           f"({step_seconds['index']}s)")
        print(f"[hybridgate:{tag}] indeks: {index_info}")
    else:
        header(4, "ATLANDI (pure mod — indeks yok)")

    # ---- 5/7 VAL geçişi + (gated) ızgara seçimi ----
    t0 = time.time()
    header(5, "VAL geçişi (p_cloud entropisi + hedef log-p"
              + ("; p_index" if retriever is not None else "") + ")")
    val_data = _pass_split(model, retriever, val_batches, eos_id, log_path, "val")
    pure_val_ppl = ppl_from_losses(-val_data["lpc"], val_data["batch_ids"])
    ent = val_data["entropy"]
    quant = {q: float(np.quantile(ent, p)) for q, p in
             (("p10", .10), ("p25", .25), ("p50", .50), ("p75", .75), ("p90", .90))}
    log_line(log_path, f"VAL entropi (nat): mean={ent.mean():.3f} "
                       + " ".join(f"{k}={v:.3f}" for k, v in quant.items()))
    log_line(log_path, f"pure VAL PPL (aynı geçiş): {pure_val_ppl:.2f}")
    selected: Optional[Dict[str, float]] = None
    grid_table: List[Dict[str, float]] = []
    if retriever is not None:
        winner, results = select_tau_lambda(
            ent, val_data["lpc"], val_data["lpi"], val_data["batch_ids"])
        for r in results:
            grid_table.append({"tau": r.tau, "lam": r.lam,
                               "val_ppl": round(r.val_ppl, 4),
                               "gate_rate": round(r.gate_rate, 4)})
            log_line(log_path, f"ızgara τ={r.tau:.1f} λ={r.lam:.1f} "
                               f"val_ppl={r.val_ppl:.2f} gate_rate={r.gate_rate:.3f}")
        selected = {"tau": winner.tau, "lam": winner.lam,
                    "val_ppl": winner.val_ppl, "gate_rate": winner.gate_rate}
        log_line(log_path, f"SEÇİM (kural: min VAL PPL; eşitlikte küçük λ, sonra "
                           f"küçük τ): τ={winner.tau} λ={winner.lam} "
                           f"val_ppl={winner.val_ppl:.2f} "
                           f"gate_rate={winner.gate_rate:.3f}")
        print(f"[hybridgate:{tag}] seçilen τ={winner.tau} λ={winner.lam} "
              f"val_ppl={winner.val_ppl:.2f}")
    if force_tau is not None and selected is not None:
        # DİAGNOSTİK ABLASYON (ana iddia degil): tau zorla (orn. -1 = daima harmanla),
        # lam varsayilan VAL-secili deger. Soru: kapi, harmanlamaya kasilgi katki
        # veriyor mu? (ENTROPI_GATE_PATENT_DEGERLENDIRME.md boslugu — "KOSULMADI — cikarim")
        fl = force_lam if force_lam is not None else float(selected["lam"])
        abl_losses = -mix_log_prob(val_data["lpc"], val_data["lpi"], ent,
                                   float(force_tau), fl)
        abl_val_ppl = ppl_from_losses(abl_losses, val_data["batch_ids"])
        abl_gate_rate = float((ent > float(force_tau)).mean())
        log_line(log_path, f"ABLATION forced tau={force_tau} lam={fl} "
                           f"val_ppl={abl_val_ppl:.2f} gate_rate={abl_gate_rate:.3f} "
                           f"(VAL-secili: tau={selected['tau']} lam={selected['lam']} "
                           f"val_ppl={selected['val_ppl']:.2f} — referans olarak korundu)")
        selected = {"tau": float(force_tau), "lam": fl,
                    "val_ppl": abl_val_ppl, "gate_rate": abl_gate_rate}
        print(f"[hybridgate:{tag}] ABLATION forced tau={force_tau} lam={fl} "
              f"val_ppl={abl_val_ppl:.2f} gate_rate={abl_gate_rate:.3f}")
    step_seconds["val_pass"] = round(time.time() - t0, 2)

    # ---- 6/7 TEST: TEK evaluation ----
    t0 = time.time()
    header(6, "TEST (TEK evaluation; "
              + ("seçilen τ/λ ile gated" if selected else "pure p_cloud") + ")")
    test_data = _pass_split(model, retriever, test_batches, eos_id, log_path, "test")
    pure_test_ppl = ppl_from_losses(-test_data["lpc"], test_data["batch_ids"])
    gated_test_ppl: Optional[float] = None
    if selected is not None:
        # Kapı formülü TEK kaynak: gate.mix_log_prob (tests/test_gate.py sınar).
        losses = -mix_log_prob(test_data["lpc"], test_data["lpi"],
                               test_data["entropy"],
                               selected["tau"], selected["lam"])
        gated_test_ppl = ppl_from_losses(losses, test_data["batch_ids"])
        log_line(log_path, f"TEST pure PPL={pure_test_ppl:.2f} | "
                           f"gated PPL={gated_test_ppl:.2f} "
                           f"(τ={selected['tau']} λ={selected['lam']})")
        print(f"[hybridgate:{tag}] TEST pure={pure_test_ppl:.2f} "
              f"gated={gated_test_ppl:.2f}")
    else:
        log_line(log_path, f"TEST pure PPL={pure_test_ppl:.2f}")
        print(f"[hybridgate:{tag}] TEST pure={pure_test_ppl:.2f}")
    step_seconds["test_pass"] = round(time.time() - t0, 2)

    # ---- 7/7 örnek üretim + genmetrics ----
    t0 = time.time()
    header(7, f"örnek üretim (val, {gen_n} bağlam × GREEDY+SAMPLE × {gen_tokens} "
              f"token) + genmetrics ölçümü")
    lines = _generate_samples(model, retriever, tok, val_texts_f,
                              selected["tau"] if selected else 0.0,
                              selected["lam"] if selected else 0.0,
                              gen_n, gen_tokens)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# hybridgate samples — tag={tag} mode={mode} "
            f"index_size={index_info.get('index_sentences_actual', '-')} "
            f"tau={selected['tau'] if selected else '-'} "
            f"lam={selected['lam'] if selected else '-'} "
            f"gen_tokens={gen_tokens} T={GEN_TEMP} seed={SHUFFLE_SEED}\n")
    samples_path.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    gen_payload: Dict[str, object] = {
        "study": "hybridgate", "tag": tag, "mode": mode,
        "samples_path": str(samples_path),
        **_score_samples_file(samples_path),
    }
    genmetrics_path.parent.mkdir(parents=True, exist_ok=True)
    genmetrics_path.write_text(json.dumps(gen_payload, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    step_seconds["samples"] = round(time.time() - t0, 2)
    log_line(log_path, f"samples -> {samples_path}")
    log_line(log_path, f"genmetrics -> {genmetrics_path}")

    total = round(time.time() - t_start, 2)
    payload: Dict[str, object] = {
        "study": "hybridgate",
        "tag": tag,
        "mode": mode,
        "device": DEVICE,
        "smoke": smoke,
        "max_eval_sentences": max_eval_sentences,
        "corpus": str(corpus),
        "corpus_sentences": len(texts),
        "split_seed": split_seed,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "val_sentences_filtered": len(val_texts_f),
        "test_sentences_filtered": len(test_texts_f),
        "val_examples": len(val_examples),
        "test_examples": len(test_examples),
        "protocol": {
            "seq_len": SEQ_LEN, "batch": BATCH_SIZE,
            "min_tokens": SEQ_LEN + 1, "shuffle_seed": SHUFFLE_SEED,
            "ppl": "exp(min(ortalama_paket_ce, 20)); train_wiki.py:449-450 replikası",
            "shuffle_deviation": "orijinal eval tohumsuz global shuffle kullanır "
                                 "(train_wiki.py:70); burada random.Random(42) sabit",
            "test_single_evaluation": True,
            "tau_lambda_selected_on": "val",
        },
        "checkpoint": {
            "path": str(ckpt_dir / "wiki_cloud_best.pt"),
            "epoch": ckpt["epoch"], "selection_ppl_val": ckpt["ppl"],
            "config": ckpt["config"], "memory_config": ckpt.get("memory_config"),
            "vocab_size": ckpt["vocab_size"],
            "ego_trace_loaded": "ego_trace" in ckpt,
            "bpe_matches_canonical": bpe_ok,
        },
        "entropy_val_nats": {"mean": float(ent.mean()), **quant},
        "pure": {"val_ppl": pure_val_ppl, "test_ppl": pure_test_ppl},
        "gated": {"selected": selected, "grid": grid_table,
                  "test_ppl": gated_test_ppl},
        "index": index_info,
        "step_seconds": step_seconds,
        "total_seconds": total,
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
        "samples_path": str(samples_path),
        "genmetrics_path": str(genmetrics_path),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    log_line(log_path, f"done in {total}s; pure_test={pure_test_ppl:.2f} "
                       # Denetim düzeltmesi (KÜÇÜK): `if gated_test_ppl`
                       # 0.0 PPL'i de falsy sayıyordu → "is not None".
                       + (f"gated_test={gated_test_ppl:.2f}"
                          if gated_test_ppl is not None else "")
                       + f" (tag={tag})")
    print(f"[hybridgate:{tag}] metrics -> {metrics_path} (toplam {total}s)")
    return payload


def main() -> None:
    """CLI: --mode/--tag zorunlu; --index-size gated modda zorunlu."""
    ap = argparse.ArgumentParser(
        description="hybridgate — CloudLM + entropi kapısı + eğitimsiz indeks "
                    "(CPU-ONLY; MPS'e dokunmaz)")
    ap.add_argument("--mode", type=str, required=True, choices=["pure", "gated"])
    ap.add_argument("--tag", type=str, required=True,
                    help="Çıktı dosya eki (ör. pure_r10s42, gated_50k, smoke)")
    ap.add_argument("--index-size", type=int, default=None,
                    help="İndeks boyutu: train split'in ilk N cümlesi "
                         "(gated modda zorunlu; n>len(train) → tüm train)")
    ap.add_argument("--corpus", type=Path, default=CORPUS_DEFAULT)
    ap.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR_DEFAULT)
    ap.add_argument("--max-eval-sentences", type=int, default=None,
                    help="YALNIZ duman testi: val/test değerlendirmesini ilk "
                         "N cümleyle kısalt; tam koşuda kullanılmaz")
    ap.add_argument("--gen-n", type=int, default=8)
    ap.add_argument("--gen-tokens", type=int, default=30)
    ap.add_argument("--split-seed", type=int, default=SPLIT_SEED,
                    help="Split tohumu. PROTOKOL: modelin EĞİTİMDE kullandığı "
                         "tohumla eşleşmeli (R10 s42→42, s43→43); farklı tohum "
                         "test dilimini modelin train verisiyle çakıştırır "
                         "(s43/split42 olayı: %%79,7 örtüşme → PPL artefaktı)")
    ap.add_argument("--force-tau", type=float, default=None,
                    help="Diyagnostik ablation: tau'yu zorla (orn. -1 = daima harmanla); "
                         "ana iddia VAL-secili tau/lambda ile kalir")
    ap.add_argument("--force-lam", type=float, default=None,
                    help="Diyagnostik ablation: lambda'yu zorla (varsayilan: VAL-secili)")
    args = ap.parse_args()
    run_pipeline(
        mode=args.mode, tag=args.tag, index_size=args.index_size,
        corpus=args.corpus, ckpt_dir=args.ckpt_dir,
        max_eval_sentences=args.max_eval_sentences,
        gen_n=args.gen_n, gen_tokens=args.gen_tokens,
        split_seed=args.split_seed,
        force_tau=args.force_tau, force_lam=args.force_lam)


if __name__ == "__main__":
    main()
