"""int8_edge_bench.py — "INT8 bedava" iddiasini ulce donustur.

Uc eksik kaparinca uretilmis kod:
  1. GERCEK int8 graf  : FP32 ONNX -> onnxruntime static/dynamic INT8 (ORT 1.31)
  2. dogal testte drift: 4096-rastgele proxy yerine tam dogal test dilimi
  3. edge-realistik bench + bootstrap %95 guven araliklari

Alt komutlar:
  val-stage   : (CSV'yi BIR kez yukler) T2 kuantizasyon+parity + T4 kalibrasyon
                taramasi + T6 kalibrasyon tohum tekrarlari — TAMAMI VAL'DE.
  bench       : T5 edge-realistik gecikme/throughput (sentetik token, CSV gerekmez)
  final-test  : T2/T3/T6 FINAL dogrulamasi — test yalniz burada, TEK kosu.

Protokol (AGENTS §4.1 + gorev): ayar/tune her seye VAL'de; test eflagi
(final-test) hicbir karari etkilemez. Test dilimi build_data ile deterministik
(tekrar edge_eval.int8_auc cagrisiyla): build_data(df, 50000, 10000, 4700000,
0.5, 0.0013) -> n_test=4.7M istenir ama test fold'unda 2,372,258 satir var,
o yüzden tam fold alinir (kayitli edge_eval_full_scale.json ile ayni mekanizma).

Calibration her zaman bundled quantizer ile tokenlanmis VAL satirlarindan;
test tokenlari kalibrasyona hic girmez (K3).

Run (repo kokunden):
  python3 -u fraud/src/int8_edge_bench.py val-stage   2>&1 | tee -a logs/run_int8_edge_bench.log
  python3 -u fraud/src/int8_edge_bench.py bench       2>&1 | tee -a logs/run_int8_edge_bench.log
  python3 -u fraud/src/int8_edge_bench.py final-test  2>&1 | tee -a logs/run_int8_edge_bench.log
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import datasets
import edge_eval
import train_quann as tq
from edge_eval import DeployPath, _chunked_proba, _to_quant, _calibrate
from qcloud_fraud import QCloudFraudClassifier
from quantize import FeatureQuantizer

RESULTS = config.RESULTS_DIR
FP32_ONNX = os.path.join(RESULTS, "deploy_v2", "model.onnx")
INT8_STATIC_ONNX = os.path.join(RESULTS, "deploy_v2", "model_int8_static.onnx")
INT8_DYNAMIC_ONNX = os.path.join(RESULTS, "deploy_v2", "model_int8_dynamic.onnx")
RECORDED = os.path.join(RESULTS, "edge_eval_full_scale.json")  # referans AUC'ler (okuma)

USECOLS = ["User", "Is Fraud?", "Amount", "Time", "Month", "Day", "Year",
           "Zip", "Use Chip", "MCC", "Merchant City", "Merchant Name",
           "Merchant State", "Errors?"]


def log(msg: str):
    print(f"=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg} ===", flush=True)


def _env() -> dict:
    return {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "note": "CPU only; MPS bos birakildi (canli CloudLM run'i).",
    }


def load_deploy(checkpoint: str):
    """Checkpoint -> (model, bundled quantizer, DeployPath)."""
    model = QCloudFraudClassifier.load_quann(checkpoint, torch.device("cpu"))
    raw = torch.load(checkpoint, map_location="cpu")
    if not raw.get("quantizer"):
        raise SystemExit("checkpoint'te bundled quantizer yok — reproducibility kirilir")
    fq = FeatureQuantizer.from_dict(raw["quantizer"])
    dp = DeployPath(model).eval()
    return model, fq, dp


def build_splits(df, fq, n_val: int) -> dict:
    """int8_auc ile birebir split proseduru (te_sel deterministik)."""
    return tq.build_data(df, 50000, n_val, 4_700_000, 0.5, 0.0013, quantizer=fq)


def toks_to_np(tok: np.ndarray):
    t = torch.tensor(tok, dtype=torch.long)
    msk = (t != 0) & (t != 1)
    return t, msk


# --------------------------------------------------------------- T2: gercek int8
class _CalibrationReader:
    """ORT 1.31 CalibrationDataReader arayuzu: get_next() -> dict | None
    (onnxruntime/quantization/calibrate.py:191-208)."""

    def __init__(self, ids: np.ndarray, mask: np.ndarray, batch: int = 500):
        self.ids, self.mask, self.batch = ids, mask, batch
        self._i = 0

    def get_next(self):
        if self._i >= len(self.ids):
            return None
        s = self._i
        self._i += self.batch
        return {"ids": self.ids[s:s + self.batch],
                "mask": self.mask[s:s + self.batch]}


def _ort_session(path: str, threads: int | None = None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads is not None:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, sess_options=so,
                                providers=["CPUExecutionProvider"])


def _ort_proba(sess, ids: np.ndarray, mask: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    outs = []
    for s in range(0, len(ids), chunk):
        outs.append(sess.run(None, {"ids": ids[s:s + chunk],
                                    "mask": mask[s:s + chunk]})[0])
    return np.concatenate(outs)


STATIC_VARIANTS = ("minmax", "percentile", "minmax_mm", "percentile_mm")
# Kayitli bulgu (2026-12-11): duz MinMax QDQ bu grafigi bozuyor (parity mean
# ~0.83, VAL AUC ~0.29). Cotum adaylari: percentile (outlier kirpmasi) ve
# op-kapsami siniri (yalniz MatMul/Gemm — fake-quant'in karisik hassasiyet
# kapsamina benzer). Varyant secimi VAL AUC ile (test hic kullanilmaz).


def _quantize_static(ids: np.ndarray, mask: np.ndarray, out_path: str,
                     variant: str = "minmax") -> dict:
    from onnxruntime.quantization import (quantize_static, QuantFormat,
                                          QuantType, CalibrationMethod)
    reader = _CalibrationReader(ids, mask)
    kw: dict = {"quant_format": QuantFormat.QDQ, "per_channel": True,
                "reduce_range": False, "weight_type": QuantType.QInt8}
    if variant.startswith("percentile"):
        kw["calibrate_method"] = CalibrationMethod.Percentile
        kw["extra_options"] = {"percentile": 99.99, "symmetric": True}
    else:
        kw["calibrate_method"] = CalibrationMethod.MinMax
    if variant.endswith("_mm"):
        kw["op_types_to_quantize"] = ["MatMul", "Gemm"]
    quantize_static(FP32_ONNX, out_path, calibration_data_reader=reader, **kw)
    return {"path": out_path, "kb": round(os.path.getsize(out_path) / 1024, 1),
            "calib_n": int(len(ids)), "variant": variant, "ok": True}


def _quantize_dynamic(out_path: str) -> dict:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(FP32_ONNX, out_path, weight_type=QuantType.QInt8,
                     per_channel=True, reduce_range=False)
    return {"path": out_path, "kb": round(os.path.getsize(out_path) / 1024, 1),
            "ok": True}


def real_int8(val_stage: dict, fq: FeatureQuantizer) -> dict:
    """T2: FP32 ONNX -> gercek INT8 (statik varyant taramasi + dynamic).

    Statik varyant secimi VAL AUC ile; kalibrasyon dilimi = kayitli int8_auc
    protokolunun VAL dilimi (rec_tok, n=10000) — final-test'teki fake-quant
    ile AYNI satirlar. Kazanan model -> INT8_STATIC_ONNX.
    """
    from sklearn.metrics import roc_auc_score
    log("T2/gercek-int8: statik varyant taramasi + dynamic quantization (ORT)")
    rec_tok = val_stage["rec_tok"]
    t_c, m_c = toks_to_np(rec_tok)
    data = val_stage["data"]
    y_va = data["y"][data["va_sel"]]
    t_all, m_all = toks_to_np(data["tok_va"])
    p_fp32_val = _chunked_proba(val_stage["dp"], t_all, m_all)
    auc_fp32_val = float(roc_auc_score(y_va, p_fp32_val))
    log(f"  VAL FP32 referans: n={len(y_va):,} AUC-ROC={auc_fp32_val:.6f}")

    res: dict = {"fp32_onnx_kb": round(os.path.getsize(FP32_ONNX) / 1024, 1),
                 "auc_fp32_val": auc_fp32_val, "static_variants": {}}

    # --- statik varyant taramasi (VAL'de secim) ---
    winner = None
    for variant in STATIC_VARIANTS:
        path = os.path.join(RESULTS, f"_tmp_static_{variant}.onnx")
        try:
            info = _quantize_static(t_c.numpy(), m_c.numpy(), path, variant=variant)
            p = _ort_proba(_ort_session(path), t_all.numpy(), m_all.numpy())
            auc = float(roc_auc_score(y_va, p))
            d = np.abs(p - p_fp32_val)
            info.update({"val_auc_roc": auc,
                         "val_drift_mean": float(d.mean()),
                         "val_drift_p99": float(np.percentile(d, 99)),
                         "viable": bool(auc >= auc_fp32_val - 0.005)})
            res["static_variants"][variant] = info
            log(f"  statik {variant:15s} VAL AUC={auc:.6f} "
                f"drift_mean={d.mean():.5f} kb={info['kb']} "
                f"viable={info['viable']}")
            if winner is None or auc > res["static_variants"][winner]["val_auc_roc"]:
                winner = variant
        except Exception as e:  # noqa: BLE001
            res["static_variants"][variant] = {"ok": False,
                                               "error": f"{type(e).__name__}: {e}"}
            log(f"  statik {variant:15s} BASARISIZ: {e}")

    if winner is not None:
        os.replace(os.path.join(RESULTS, f"_tmp_static_{winner}.onnx"),
                   INT8_STATIC_ONNX)
        res["static"] = {**res["static_variants"][winner], "path": INT8_STATIC_ONNX}
        val_stage["static_variant"] = winner
    for variant in STATIC_VARIANTS:  # kazananimdisik tmp'leri temizle
        tmp = os.path.join(RESULTS, f"_tmp_static_{variant}.onnx")
        if os.path.exists(tmp):
            os.remove(tmp)

    # --- dynamic (weight-only) INT8 ---
    try:
        res["dynamic"] = _quantize_dynamic(INT8_DYNAMIC_ONNX)
    except Exception as e:  # noqa: BLE001
        res["dynamic"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        log(f"  dynamic quantization BASARISIZ: {e}")

    # Parity: GERCEK CSV satirlari (User0 alt kumesi, deploy oz-test deseni).
    frame = datasets.load_small()
    tok = fq.transform(frame)
    t, msk = toks_to_np(tok)
    ids_np, mask_np = tok, msk.numpy()
    with torch.no_grad():
        p_torch = _chunked_proba(val_stage["dp"], t, msk).astype(np.float64)
    sess32 = _ort_session(FP32_ONNX)
    p_onnx = _ort_proba(sess32, ids_np, mask_np).astype(np.float64)
    res["parity_torch_vs_fp32onnx"] = {
        "n_rows": int(len(tok)),
        "max_abs_diff": float(np.abs(p_torch - p_onnx).max()),
    }
    for tag in ("static", "dynamic"):
        if not res.get(tag, {}).get("ok"):
            continue
        p = _ort_proba(_ort_session(res[tag]["path"]), ids_np, mask_np).astype(np.float64)
        d = np.abs(p - p_onnx)
        res[f"parity_fp32onnx_vs_{tag}"] = {
            "n_rows": int(len(tok)),
            "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "p99_abs_diff": float(np.percentile(d, 99)),
            "nan_count": int(np.isnan(p).sum()),
        }
        log(f"  parity fp32-onnx vs {tag}: max={d.max():.4e} mean={d.mean():.4e} "
            f"p99={np.percentile(d, 99):.4e} nan={int(np.isnan(p).sum())}")

    out = os.path.join(RESULTS, "edge_bench_real_int8.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    log(f"-> {out} (statik kazanan: {winner})")
    return res


# ------------------------------------------------------- T4: kalibrasyon taramasi
def _fake_quant_proba(dp: DeployPath, calib_t: torch.Tensor, calib_m: torch.Tensor,
                      t: torch.Tensor, m: torch.Tensor, per_channel: bool) -> np.ndarray:
    q = _to_quant(copy.deepcopy(dp), weight_per_channel=per_channel)
    _calibrate(q, calib_t, calib_m)
    return _chunked_proba(q, t, m)


def calib_sweep(val_stage: dict, fq: FeatureQuantizer) -> dict:
    """T4: kalibrasyon buyuklugu duyarliligi — VAL'de (test hic kullanilmaz)."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    log("T4/calib-sweep: n=1k/5k/10k/50k (VAL, fake-quant tensor+channel)")
    dp = val_stage["dp"]
    data = val_stage["data"]
    y_va = data["y"][data["va_sel"]]
    tok_va = data["tok_va"]
    t_all, m_all = toks_to_np(tok_va)
    p_fp32 = _chunked_proba(dp, t_all, m_all)
    auc_fp32 = float(roc_auc_score(y_va, p_fp32))
    log(f"  VAL FP32 referans: n={len(y_va):,} fraud={int(y_va.sum())} AUC-ROC={auc_fp32:.6f}")

    sweep = []
    for n in (1_000, 5_000, 10_000, 50_000):
        c_t, c_m = toks_to_np(tok_va[:n])
        row = {"calib_n": n}
        for tag, pc in (("tensor", False), ("channel", True)):
            p = _fake_quant_proba(dp, c_t, c_m, t_all, m_all, per_channel=pc)
            d = np.abs(p - p_fp32)
            row[tag] = {
                "auc_roc": float(roc_auc_score(y_va, p)),
                "auc_pr": float(average_precision_score(y_va, p)),
                "drift_mean": float(d.mean()),
                "drift_p99": float(np.percentile(d, 99)),
                "drift_max": float(d.max()),
            }
        sweep.append(row)
        log(f"  n={n:>6,}: tensor AUC={row['tensor']['auc_roc']:.6f} "
            f"channel AUC={row['channel']['auc_roc']:.6f} "
            f"drift_mean ch={row['channel']['drift_mean']:.5f}")

    # Gercek motor kontrolu: kazanan statik varyant, n=1k vs n=10k kalibrasyon
    # (VAL AUC). Dilim = rec_tok (kayitli protokol VAL dilimi).
    real = {}
    try:
        svar = val_stage.get("static_variant", "minmax")
        for n in (1_000, 10_000):
            t_c, m_c = toks_to_np(val_stage["rec_tok"][:n])
            path = os.path.join(RESULTS, f"_tmp_static_calib{n}.onnx")
            _quantize_static(t_c.numpy(), m_c.numpy(), path, variant=svar)
            p = _ort_proba(_ort_session(path), t_all.numpy(), m_all.numpy())
            real[f"static_n{n}"] = {
                "auc_roc": float(roc_auc_score(y_va, p)),
                "drift_mean": float(np.abs(p - p_fp32).mean()),
                "drift_p99": float(np.percentile(np.abs(p - p_fp32), 99)),
            }
            os.remove(path)
            log(f"  gercek static ONNX n={n}: AUC={real[f'static_n{n}']['auc_roc']:.6f}")
    except Exception as e:  # noqa: BLE001
        real["error"] = f"{type(e).__name__}: {e}"
        log(f"  gercek-motor taramasi atlandi: {e}")

    out = os.path.join(RESULTS, "edge_bench_calib_sweep.json")
    res = {"val_n": int(len(y_va)), "val_fraud": int(y_va.sum()),
           "static_variant_real_engine": val_stage.get("static_variant"),
           "val_note": "val dilimi fraud_frac=0.5 ile zenginlestirilmis "
                       "(build_data.train_frac); AUC siralamaya dayali, yayginlik "
                       "degiskenliginden etkilenmez; drift/esik sayilari dogal "
                       "oranli testtedekinden farklı olabilir.",
           "auc_fp32_val": auc_fp32, "sweep": sweep, "real_engine": real,
           "env": _env()}
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    log(f"-> {out}")
    return res


# ------------------------------------------------- T6: kalibrasyon tohum tekrarlari
def calib_seeds(val_stage: dict, seeds=(0, 1, 2)) -> dict:
    """T6: ayni kalibrasyon buyuklugu (10k), farkli tohumla orneklenen satirlar."""
    from sklearn.metrics import roc_auc_score
    log(f"T6/calib-seeds: tohumlar={seeds} n=10000 (VAL)")
    dp = val_stage["dp"]
    data = val_stage["data"]
    y_va = data["y"][data["va_sel"]]
    tok_va = data["tok_va"]
    t_all, m_all = toks_to_np(tok_va)
    p_fp32 = _chunked_proba(dp, t_all, m_all)
    rng_pool = np.arange(len(tok_va))

    per_seed = []
    for s in seeds:
        pick = np.random.default_rng(s).choice(rng_pool, size=10_000, replace=False)
        pick.sort()  # siralama: ayni satirlar, farkli SECIM
        c_t, c_m = toks_to_np(tok_va[pick])
        row = {"seed": int(s)}
        for tag, pc in (("tensor", False), ("channel", True)):
            p = _fake_quant_proba(dp, c_t, c_m, t_all, m_all, per_channel=pc)
            d = np.abs(p - p_fp32)
            row[tag] = {"auc_roc": float(roc_auc_score(y_va, p)),
                        "drift_mean": float(d.mean()),
                        "drift_p99": float(np.percentile(d, 99))}
        per_seed.append(row)
        log(f"  seed={s}: tensor AUC={row['tensor']['auc_roc']:.6f} "
            f"channel AUC={row['channel']['auc_roc']:.6f}")

    spread = {tag: max(r[tag]["auc_roc"] for r in per_seed)
                  - min(r[tag]["auc_roc"] for r in per_seed)
              for tag in ("tensor", "channel")}
    out = os.path.join(RESULTS, "edge_bench_calib_seeds.json")
    res = {"calib_n": 10_000, "val_n": int(len(y_va)), "seeds": per_seed,
           "auc_spread_max_minus_min": spread, "env": _env()}
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    log(f"  AUC yayilimi (max-min): {spread} -> {out}")
    return res


# ------------------------------------------------------------ T5: edge benchmark
def bench(threads_list=(1, 2, 4)) -> dict:
    """T5: batch=1 gecikme + batch throughput + K-scaling + RSS (ORT CPU)."""
    import psutil
    log("T5/bench: edge-realistik benchmark (laptop CPU — ALT SINIR, hedef cihaz YOK)")
    dp_model, fq, dp = load_deploy(os.path.join(RESULTS, "quann_hybrid_full.pt"))
    vocab = dp_model.vocab_size
    proc = psutil.Process(os.getpid())

    models = {"fp32": FP32_ONNX}
    for tag, path in (("static", INT8_STATIC_ONNX), ("dynamic", INT8_DYNAMIC_ONNX)):
        if os.path.exists(path):
            models[tag] = path
        else:
            log(f"  {tag} ONNX yok — bench atlandi ({path})")
    res: dict = {"device_note": "Apple-Silicon laptop CPU; Raspberry Pi/ARM YOK — "
                                "sayilar edge ALT SINIRI, hedef cihaz kapisi DEGIL.",
                 "contention_note": "Es zamanli CloudLM egitimi CPU kullaniyor olabilir "
                                    "(ps aux ile kontrol et); tum konfigürasyonlar ayni "
                                    "icinde kosuldu.",
                 "models": {k: os.path.basename(v) for k, v in models.items()},
                 "files_kb": {k: round(os.path.getsize(v) / 1024, 1) for k, v in models.items()},
                 "batch1": {}, "throughput": {}, "k_scaling": {}, "rss": {}}

    def _synth(n: int, k: int):
        rng = np.random.default_rng(0)
        ids = rng.integers(2, vocab, size=(n, k)).astype(np.int64)
        mask = np.isin(ids, np.arange(2, vocab))
        return ids, mask

    # batch=1: tek islem gecikmesi (edge senaryosu)
    ids1, mask1 = _synth(1, 13)
    for mtag, path in models.items():
        for th in threads_list:
            rss0 = proc.memory_info().rss
            sess = _ort_session(path, threads=th)
            rss1 = proc.memory_info().rss
            for _ in range(50):
                sess.run(None, {"ids": ids1, "mask": mask1})
            ts = []
            for _ in range(300):
                t0 = time.perf_counter()
                sess.run(None, {"ids": ids1, "mask": mask1})
                ts.append(time.perf_counter() - t0)
            ms = np.asarray(ts) * 1e3
            res["batch1"][f"{mtag}_t{th}"] = {
                "p50_ms": float(np.percentile(ms, 50)),
                "p90_ms": float(np.percentile(ms, 90)),
                "p99_ms": float(np.percentile(ms, 99)),
                "max_ms": float(ms.max()),
                "rss_after_load_kb": round(rss1 / 1024),
                "rss_delta_load_kb": round((rss1 - rss0) / 1024),
            }
            log(f"  batch1 {mtag} t={th}: p50={np.percentile(ms, 50):.4f}ms "
                f"p99={np.percentile(ms, 99):.4f}ms")
            del sess

    # throughput: B=256
    ids_b, mask_b = _synth(256, 13)
    for mtag, path in models.items():
        for th in threads_list:
            sess = _ort_session(path, threads=th)
            for _ in range(5):
                sess.run(None, {"ids": ids_b, "mask": mask_b})
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                sess.run(None, {"ids": ids_b, "mask": mask_b})
                ts.append(time.perf_counter() - t0)
            tps = 256 * (len(ts) / np.sum(ts))
            res["throughput"][f"{mtag}_t{th}"] = {"batch": 256, "tx_per_s": float(tps),
                                                  "p50_batch_ms": float(np.percentile(np.asarray(ts) * 1e3, 50))}
            log(f"  throughput {mtag} t={th}: {tps:.0f} tx/s (B=256)")
            del sess

    # K-scaling: ONNX export'ta K=13 sabit (dynamic_axes yalniz batch ekseni) —
    # K=13/25/50 torch DeployPath uzerinde kosulur; orijinal k_scaling ile
    # ayni yontem (edge_eval.py:240-259). ORT K-caplari referans disidir.
    dp.eval()
    for k in (13, 25, 50):
        t_k = torch.randint(2, vocab, (512, k))
        m_k = (t_k != 0) & (t_k != 1)
        with torch.no_grad():
            for _ in range(5):
                dp(t_k, m_k)
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                dp(t_k, m_k)
                ts.append(time.perf_counter() - t0)
        ms = np.asarray(ts) * 1e3
        p50 = float(np.percentile(ms, 50)) / 512
        res["k_scaling"][f"torch_k{k}"] = {"k": k, "engine": "torch",
                                           "per_tx_p50_ms": p50,
                                           "tx_per_s": float(512 * (len(ts) / np.sum(ts)))}
        log(f"  K-scaling torch K={k}: per-tx p50={p50:.4f}ms")

    rss_end = proc.memory_info().rss
    res["rss"]["process_rss_end_kb"] = round(rss_end / 1024)
    out = os.path.join(RESULTS, "edge_bench_latency.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    log(f"-> {out}")
    return res


# ------------------------------------------------------- T6: bootstrap AUC farklari
def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Tie-duyarli Mann-Whitney AUC (bootstrap icin sklearn'den hizli)."""
    from scipy.stats import rankdata
    r = rankdata(p)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_pair(y: np.ndarray, p_ref: np.ndarray, p_alt: np.ndarray,
                   n_boot: int = 200, seed: int = 42) -> dict:
    """Eslenmis bootstrap: delta AUC (alt - referans) %95 CI."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        diffs.append(_fast_auc(yb, p_alt[idx]) - _fast_auc(yb, p_ref[idx]))
    d = np.asarray(diffs)
    return {"delta_auc_mean": float(d.mean()),
            "ci95_low": float(np.percentile(d, 2.5)),
            "ci95_high": float(np.percentile(d, 97.5)),
            "n_boot": int(len(d)), "seed": seed}


# ------------------------------------------------------------- final-test (T2/T3/T6)
def final_test(checkpoint: str, boot_b: int = 200) -> dict:
    """FINAL tek kosu: dogal testte AUC-ROC/PR + drift + bayrak degisimi + CI.

    Bu komut disinda hicbir alt komut test dilimini DOKUNMAZ.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score
    import metrics as fm
    log("FINAL-TEST: dogal test — TEK kosu (T2 AUC + T3 drift/flip + T6 bootstrap)")
    model, fq, dp = load_deploy(checkpoint)
    df = edge_eval._read_big(USECOLS)
    log(f"  rows={len(df):,}")
    data = build_splits(df, fq, 10_000)
    y_te = data["y"][data["te_sel"]]
    y_va = data["y"][data["va_sel"]]
    tok_te, tok_va = data["tok_te"], data["tok_va"]
    del df
    t_te, m_te = toks_to_np(tok_te)
    t_va, m_va = toks_to_np(tok_va)
    ids_te, mask_te = tok_te, m_te.numpy()

    # --- FP32 referanslar (torch + ORT) ---
    p_fp32_torch = _chunked_proba(dp, t_te, m_te)
    sess32 = _ort_session(FP32_ONNX)
    p_fp32_onnx = _ort_proba(sess32, ids_te, mask_te)
    # --- fake-quant (kayitli protokol: tensor + channel, val n=10k kalibrasyon) ---
    p_fake_t = _fake_quant_proba(dp, t_va, m_va, t_te, m_te, per_channel=False)
    p_fake_c = _fake_quant_proba(dp, t_va, m_va, t_te, m_te, per_channel=True)

    # --- gercek int8 ONNX ---
    p_static = p_dynamic = None
    if os.path.exists(INT8_STATIC_ONNX):
        p_static = _ort_proba(_ort_session(INT8_STATIC_ONNX), ids_te, mask_te)
    if os.path.exists(INT8_DYNAMIC_ONNX):
        p_dynamic = _ort_proba(_ort_session(INT8_DYNAMIC_ONNX), ids_te, mask_te)

    # --- esik: VAL FP32 uzerinde (test hic kullanilmadi) ---
    p_va_fp32 = _chunked_proba(dp, t_va, m_va)
    thr = float(fm.best_threshold(y_va, p_va_fp32))
    log(f"  esik (VAL FP32 best_threshold beta=2): {thr:.4f}")

    variants = {"fp32_torch": p_fp32_torch, "fp32_onnx": p_fp32_onnx,
                "fake_tensor": p_fake_t, "fake_channel": p_fake_c}
    if p_static is not None:
        variants["int8_static"] = p_static
    if p_dynamic is not None:
        variants["int8_dynamic"] = p_dynamic

    auc = {}
    for tag, p in variants.items():
        auc[tag] = {"auc_roc": float(roc_auc_score(y_te, p)),
                    "auc_pr": float(average_precision_score(y_te, p))}
        log(f"  {tag:14s} AUC-ROC={auc[tag]['auc_roc']:.7f} AUC-PR={auc[tag]['auc_pr']:.7f}")

    # --- tekrar uretim kontrolu: kayitli edge_eval_full_scale.json ---
    repro = {"source": RECORDED}
    if os.path.exists(RECORDED):
        rec = json.load(open(RECORDED)).get("int8_auc", {})
        repro["fp32_torch"] = {"recorded": rec.get("auc_fp32"),
                               "rerun": auc["fp32_torch"]["auc_roc"],
                               "diff": abs(auc["fp32_torch"]["auc_roc"] - rec.get("auc_fp32", np.nan))}
        repro["fake_tensor"] = {"recorded": rec.get("auc_int8_tensor"),
                                "rerun": auc["fake_tensor"]["auc_roc"],
                                "diff": abs(auc["fake_tensor"]["auc_roc"] - rec.get("auc_int8_tensor", np.nan))}
        repro["fake_channel"] = {"recorded": rec.get("auc_int8_channel"),
                                 "rerun": auc["fake_channel"]["auc_roc"],
                                 "diff": abs(auc["fake_channel"]["auc_roc"] - rec.get("auc_int8_channel", np.nan))}
        log(f"  tekrar uretim: fp32 Δ={repro['fp32_torch']['diff']:.2e} "
            f"tensor Δ={repro['fake_tensor']['diff']:.2e} "
            f"channel Δ={repro['fake_channel']['diff']:.2e}")

    # --- T3: drift + bayrak degisimi (esik = VAL'de secilen) ---
    pred_fp32 = p_fp32_torch >= thr
    tp0 = int(np.sum(pred_fp32 & (y_te == 1))); fp0 = int(np.sum(pred_fp32 & (y_te == 0)))
    fn0 = int(np.sum(~pred_fp32 & (y_te == 1)))
    drift, flips = {}, {}
    for tag, p in variants.items():
        if tag.startswith("fp32"):
            continue
        ref = p_fp32_onnx if tag.startswith("int8") else p_fp32_torch
        d = np.abs(p - ref)
        drift[tag] = {"reference": "fp32_onnx" if tag.startswith("int8") else "fp32_torch",
                      "mean": float(d.mean()), "p50": float(np.percentile(d, 50)),
                      "p99": float(np.percentile(d, 99)), "max": float(d.max())}
        pred = p >= thr
        flips[tag] = {
            "flag_flips": int(np.sum(pred != pred_fp32)),
            "flip_rate": float(np.mean(pred != pred_fp32)),
            "tp": int(np.sum(pred & (y_te == 1))), "fp": int(np.sum(pred & (y_te == 0))),
            "fn": int(np.sum(~pred & (y_te == 1))),
            "d_tp_vs_fp32": int(np.sum(pred & (y_te == 1))) - tp0,
            "d_fp_vs_fp32": int(np.sum(pred & (y_te == 0))) - fp0,
            "d_fn_vs_fp32": int(np.sum(~pred & (y_te == 1))) - fn0,
        }
        log(f"  drift {tag:14s}: mean={drift[tag]['mean']:.5f} p99={drift[tag]['p99']:.4f} "
            f"max={drift[tag]['max']:.4f} | flip={flips[tag]['flag_flips']} "
            f"(dTP={flips[tag]['d_tp_vs_fp32']:+d} dFP={flips[tag]['d_fp_vs_fp32']:+d} "
            f"dFN={flips[tag]['d_fn_vs_fp32']:+d})")

    # --- T6: bootstrap %95 CI (eslenmis, tam test) ---
    boot = {}
    for tag in ("fake_tensor", "fake_channel", "int8_static", "int8_dynamic"):
        if tag not in variants:
            continue
        boot[f"fp32_torch_vs_{tag}"] = bootstrap_pair(y_te, p_fp32_torch, variants[tag],
                                                      n_boot=boot_b, seed=42)
        b = boot[f"fp32_torch_vs_{tag}"]
        log(f"  bootstrap fp32 vs {tag}: Δ={b['delta_auc_mean']:+.6f} "
            f"CI95=[{b['ci95_low']:+.6f}, {b['ci95_high']:+.6f}]")

    fp32_pred_stats = {"tp": tp0, "fp": fp0, "fn": fn0, "threshold": thr}
    out = os.path.join(RESULTS, "edge_bench_final_test.json")
    res = {
        "protocol": {
            "checkpoint": checkpoint,
            "tokenized_with": "bundled quantizer",
            "calibration": "VAL split n=10000 (test hic kullanilmadi)",
            "test": "full natural test fold (deterministik build_data; kayitli "
                    "edge_eval_full_scale.json ile ayni dilim)",
            "threshold": f"VAL FP32 best_threshold(beta=2) = {thr:.4f}",
            "test_single_run": True,
        },
        "n_test": int(len(y_te)), "n_fraud": int(y_te.sum()),
        "base_rate": float(y_te.mean()),
        "auc": auc, "reproduction_check": repro,
        "fp32_pred_stats": fp32_pred_stats,
        "drift": drift, "flips": flips,
        "bootstrap_auc_delta": boot,
        "env": _env(),
    }
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    log(f"-> {out}")
    return res


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("val-stage", "bench", "final-test"))
    ap.add_argument("--checkpoint",
                    default=os.path.join(RESULTS, "quann_hybrid_full.pt"))
    ap.add_argument("--boot-b", type=int, default=200,
                    help="bootstrap tekrar sayisi (final-test)")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    os.makedirs(RESULTS, exist_ok=True)

    if args.command == "bench":
        bench()
        return

    if args.command == "val-stage":
        log("VAL-STAGE: CSV yukleniyor (24.4M satir — birkac dakika)")
        df = edge_eval._read_big(USECOLS)
        log(f"  rows={len(df):,}")
        model, fq, dp = load_deploy(args.checkpoint)
        data = build_splits(df, fq, 50_000)  # sweep icin buyuk val havuzu
        val_stage = {"model": model, "fq": fq, "dp": dp, "data": data}
        log(f"  val havuzu n={len(data['va_sel']):,} "
            f"fraud={int(data['y'][data['va_sel']].sum())}")
        # Kayitli int8_auc protokolunun kalibrasyon dilimi (edge_eval.py:354 +
        # 377-379): va_users=fold 8, sample_from_users(n=10000, frac=0.5,
        # SEED+1), tok_va[:10000]. final-test ayni dilimi birebir yeniden kurar.
        groups = df[config.GROUP_COL].to_numpy()
        uniq = np.unique(groups)
        fold = tq.user_folds(len(uniq), n_splits=10)
        va_users = sorted({int(u) for u, f in zip(uniq, fold) if int(f) == 8})
        rec_sel = tq.sample_from_users(df, va_users, 10_000, 0.5, config.SEED + 1)
        assert len(rec_sel) == 10_000, f"kayitli kalibrasyon dilimi {len(rec_sel)} != 10000"
        rec_tok = fq.transform(df.iloc[rec_sel])
        val_stage["rec_tok"] = rec_tok
        log(f"  kayitli protokol kalibrasyon dilimi: n={len(rec_sel):,} "
            f"fraud={int(data['y'][rec_sel].sum())}")
        real_int8(val_stage, fq)
        calib_sweep(val_stage, fq)
        calib_seeds(val_stage)
        return

    if args.command == "final-test":
        final_test(args.checkpoint, boot_b=args.boot_b)


if __name__ == "__main__":
    main()
