#!/usr/bin/env python3
"""edge_latency_proxy — INT8 fraud ONNX推理 gecikmesi: kısıtlı-CPU (nice/taskpolicy) proxy.

BAĞLAM: int8_edge_bench.py T5 gecikmeyi BOŞTALaptop CPU'da ölçer (p50 0,0164 ms/işlem,
~60.782 işlem/s). Ama hedef edge cihaz (RPi/ARM/mikroişlemci) YOK ve gerçek cihazda
süreç çoğu zaman düşük öncelikli / yarışmalı (contention) çalışır. Bu proxy, gerçek
donanım beklemeden "kısıtlı CPU'da gecikme ne kadar bozulur?" sorusunu cevaplar:
AYNI sentetik input + AYNI ONNX oturumu, farklı CPU-öncelik/içerik koşullarında.

KOŞULLAR (sweep):
  - baseline : mevcut öncelik (nice raporlanır)
  - nice10 / nice19 : `nice -n 10/19` alt-process (düşük öncelik — edge arka plan işi)
  - bg       : macOS `taskpolicy -b` (background QoS) — varsa
  - loadK    : K adet CPU-burn alt-process ile yarışma (opsiyonel, her koşulda)

ÖLÇÜM: batch=1 (tek işlem, edge senaryosu), 50 warmup + N run, perf_counter,
p50/p95/p99/max + tx/s. Input int8_edge_bench._synth ile AYNI biçim (ids 1×13, mask).

DÜRÜST SINIR (çıktıya da yazılır): Apple-Silicon laptop CPU; Raspberry Pi/ARM YOK.
Sayılar edge ALT SINIRIDIR, hedef cihaz kapısı DEĞİL. nice/taskpolicy görelî bozulmayı
gösterir; mutlak gecikme hedef cihaza göre değişir.

KULLANIM (repo kökünden):
    /opt/homebrew/bin/python3 fraud/src/edge_latency_proxy.py            # tek koşul (mevcut öncelik)
    /opt/homebrew/bin/python3 fraud/src/edge_latency_proxy.py --sweep    # nice/taskpolicy tablosu
    ... --runs 500 --load 2 --model fraud/results/deploy_v2/model_int8_static.onnx
Çıktı: stdout tablo + fraud/results/edge_latency_proxy.json (YENİ dosya — edge_bench'e dokunmaz)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL = REPO / "fraud" / "results" / "deploy_v2" / "model_int8_static.onnx"
QUANTIZER = REPO / "fraud" / "results" / "deploy_v2" / "quantizer.json"
OUT_JSON = REPO / "fraud" / "results" / "edge_latency_proxy.json"
SEQ = 13  # int8_edge_bench batch1 k (ids 1×13)
VOCAB_DEFAULT = 221  # fraud bundled quantizer vocab (qat_gate.json:221)


def _vocab() -> int:
    if QUANTIZER.exists():
        try:
            q = json.loads(QUANTIZER.read_text())
            for key in ("vocab_size", "vocab", "n_vocab"):
                if key in q:
                    return int(q[key])
        except Exception:
            pass
    return VOCAB_DEFAULT


def _synth(n: int, k: int, vocab: int):
    """int8_edge_bench._synth ile birebir biçim (sentetik token, CSV gerekmez)."""
    rng = np.random.default_rng(0)
    ids = rng.integers(2, vocab, size=(n, k)).astype(np.int64)
    mask = np.isin(ids, np.arange(2, vocab))
    return ids, mask


def _ort_session(path: str, threads: Optional[int] = None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads is not None:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def _nice_level() -> int:
    try:
        return os.getpriority(os.PRIO_PROCESS, 0)
    except Exception:
        return -1


def _measure_timed(model_path: str, runs: int, threads: Optional[int], vocab: int) -> Dict[str, Any]:
    """Doğru per-run zamanlama (her run ayrı perf_counter)."""
    ids1, mask1 = _synth(1, SEQ, vocab)
    sess = _ort_session(model_path, threads=threads)
    for _ in range(50):
        sess.run(None, {"ids": ids1, "mask": mask1})
    ts: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"ids": ids1, "mask": mask1})
        ts.append(time.perf_counter() - t0)
    wall = sum(ts)
    ms = np.asarray(ts, dtype=np.float64) * 1e3
    return {
        "n_runs": runs,
        "p50_ms": round(float(np.percentile(ms, 50)), 5),
        "p95_ms": round(float(np.percentile(ms, 95)), 5),
        "p99_ms": round(float(np.percentile(ms, 99)), 5),
        "max_ms": round(float(ms.max()), 5),
        "mean_ms": round(float(ms.mean()), 5),
        "tx_per_s": round(1000.0 / float(ms.mean()), 1),
        "wall_s": round(wall, 2),
        "nice": _nice_level(),
    }


def _cpu_burn(seconds: float):
    """Yarışma simülasyonu: bu process'i CPU ile meşgul et (loadK için)."""
    t_end = time.time() + seconds
    x = 0
    while time.time() < t_end:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return x


def run_condition(model_path: str, runs: int, threads: Optional[int], vocab: int) -> Dict[str, Any]:
    return _measure_timed(model_path, runs, threads, vocab)


def _child_main(model_path: str, runs: int, threads: Optional[int], vocab: int) -> None:
    """Alt-process: ölç + JSON stdout (sweep toplaması için)."""
    res = run_condition(model_path, runs, threads, vocab)
    sys.stdout.write("__JSON__" + json.dumps(res) + "\n")


def sweep(model_path: str, runs: int, threads: Optional[int], vocab: int,
          load: int) -> List[Dict[str, Any]]:
    """Her koşul için kendi alt-process'ini başlat (nice/taskpolicy), topla."""
    py = sys.executable
    me = str(Path(__file__).resolve())
    conditions: List[Dict[str, Any]] = []

    def _spawn(label: str, prefix: List[str]) -> Dict[str, Any]:
        cmd = prefix + [py, me, "--child", "--model", str(model_path),
                        "--runs", str(runs), "--vocab", str(vocab)]
        if threads is not None:
            cmd += ["--threads", str(threads)]
        if load > 0:
            # yarışma: K CPU-burn alt-process ölçüm boyunca koşar
            burners = [subprocess.Popen([py, "-c",
                       f"import time;t=time.time()+{runs*0.02+8};"
                       f"exec('while time.time()<t: x=1')"]) for _ in range(load)]
        else:
            burners = []
        t0 = time.time()
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=runs * 0.5 + 120)
        finally:
            for b in burners:
                b.terminate()
        payload = None
        for line in out.stdout.splitlines():
            if line.startswith("__JSON__"):
                payload = json.loads(line[len("__JSON__"):])
        if payload is None:
            payload = {"error": "child JSON yok", "stderr": out.stderr[-400:]}
        payload["condition"] = label
        payload["load"] = load
        return payload

    conditions.append(_spawn("baseline", []))
    conditions.append(_spawn("nice10", ["nice", "-n", "10"]))
    conditions.append(_spawn("nice19", ["nice", "-n", "19"]))
    # taskpolicy background (macOS-only; yoksa atla)
    tp = subprocess.run(["which", "taskpolicy"], capture_output=True, text=True)
    if tp.returncode == 0 and tp.stdout.strip():
        conditions.append(_spawn("bg-taskpolicy", ["taskpolicy", "-b"]))
    else:
        conditions.append({"condition": "bg-taskpolicy", "skipped": "taskpolicy yok"})
    return conditions


def main() -> None:
    ap = argparse.ArgumentParser(description="INT8 fraud ONNX gecikme proxy (nice/taskpolicy/contention)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=None, help="ONNX intra_op threads (None=ORT varsayılanı)")
    ap.add_argument("--vocab", type=int, default=None)
    ap.add_argument("--load", type=int, default=0, help="K CPU-burn yarışma process'i")
    ap.add_argument("--sweep", action="store_true", help="nice/taskpolicy koşullarını tara")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    vocab = args.vocab or _vocab()
    model_path = str(args.model)
    if not Path(model_path).exists():
        sys.exit(f"model yok: {model_path}")

    if args.child:
        _child_main(model_path, args.runs, args.threads, vocab)
        return

    print(f"=== edge_latency_proxy — model={Path(model_path).name} "
          f"({os.path.getsize(model_path)/1024:.1f} KB) runs={args.runs} "
          f"load={args.load} nice={_nice_level()} ===")
    print(f"NOT: Apple-Silicon laptop CPU; RPi/ARM YOK → edge ALT SINIRI, hedef cihaz kapısı değil.")

    if args.sweep:
        results = sweep(model_path, args.runs, args.threads, vocab, args.load)
    else:
        results = [run_condition(model_path, args.runs, args.threads, vocab)]
        results[0]["condition"] = "single"

    # tablo
    print("\n| koşul | nice | p50 ms | p95 ms | p99 ms | max ms | tx/s |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        if "error" in r or r.get("skipped"):
            print(f"| {r.get('condition','?')} | — | SKIPPED/error: {r.get('error') or r.get('skipped')} | | | | |")
            continue
        print(f"| {r['condition']} | {r['nice']} | {r['p50_ms']:.5f} | {r['p95_ms']:.5f} | "
              f"{r['p99_ms']:.5f} | {r['max_ms']:.5f} | {r['tx_per_s']:.0f} |")

    base = next((r for r in results if r.get("condition") == "baseline" and "p50_ms" in r), None)
    if base and args.sweep:
        print("\nBozulma (baseline'a göre p50):")
        for r in results:
            if "p50_ms" in r and r.get("condition") != "baseline":
                deg = 100.0 * (float(r["p50_ms"]) - float(base["p50_ms"])) / float(base["p50_ms"])
                print(f"  {r['condition']}: {r['p50_ms']:.5f} ms ({deg:+.1f}%)")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "study": "edge-latency-proxy", "model": Path(model_path).name,
        "model_kb": round(os.path.getsize(model_path) / 1024, 1),
        "runs": args.runs, "threads": args.threads, "load": args.load, "vocab": vocab,
        "device_note": "Apple-Silicon laptop CPU; RPi/ARM YOK — edge ALT SINIRI, hedef cihaz kapısı değil",
        "nice_baseline": _nice_level(), "results": results,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n→ JSON: {OUT_JSON.relative_to(REPO)}")


if __name__ == "__main__":
    main()