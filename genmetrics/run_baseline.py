#!/usr/bin/env python3
"""genmetrics baseline — arşiv indexlm sample dosyalarının ölçüm tablosu.

`_archive/indexlm/results/phase{1,2,3,4}_samples.txt` dosyalarını
(SADECE OKUR) parse eder; faz × mod (GREEDY/SAMPLE/ÜRETİM) başına
metrik tablosunu üretir:
  - distinct_1 / distinct_2 : üretim bazında ortalama (distinct_n_per_gen)
  - repetition_rate_4       : üretim bazında ortalama (n=4)
  - max_repeat_run          : faz×mod içindeki EN UZUN ardışık tekrar zinciri
  - ttr                     : üretim bazında ortalama
  - compression_ratio       : modün birleştirilmiş metni (zlib, level 9)

Amaç: faz3/4'te gözle verilen "ve ve ve" döngüsü hükmünü sayıya çevirmek;
greedy satırlarında max_repeat_run + repetition_rate yüksek çıkmalı.

Çıktılar: genmetrics/results/baseline_samples.json + baseline_samples.txt
"""
from __future__ import annotations

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

from metrics import (
    SampleLine,
    compression_ratio,
    distinct_n_per_gen,
    max_repeat_run,
    parse_sample_file,
    repetition_rate,
    type_token_ratio,
)

logging.basicConfig(level=logging.INFO, format="[genmetrics] %(message)s")
logger = logging.getLogger("genmetrics.run_baseline")

REPO = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO / "_archive" / "indexlm" / "results"
OUT_DIR = REPO / "genmetrics" / "results"
PHASES = [1, 2, 3, 4]


def group_by_mode(
        lines: List[SampleLine]) -> "OrderedDict[str, List[SampleLine]]":
    """Satırları mod'a göre grupla (dosyada görünme sırası korunur)."""
    groups: "OrderedDict[str, List[SampleLine]]" = OrderedDict()
    for ln in lines:
        groups.setdefault(ln.mode, []).append(ln)
    return groups


def phase_metrics(lines: List[SampleLine]) -> Dict[str, object]:
    """Bir mod grubu için özet metrikler (tanım: metrics.generation_metrics).

    Args:
        lines: Aynı faz×mod'a ait parse edilmiş satırlar (boş olamaz).

    Returns:
        n_gens, distinct_1/2 (üretim-ortalama), repetition_rate_4
        (üretim-ortalama), max_repeat_run (grup maks), ttr (üretim-ortalama),
        compression_ratio (birleşik metin, zlib level 9).
    """
    if not lines:
        raise ValueError("phase_metrics: boş grup")
    token_lists = [ln.tokens for ln in lines]
    pooled = " ".join(ln.text for ln in lines)
    return {
        "n_gens": len(lines),
        "distinct_1": round(distinct_n_per_gen(token_lists, 1), 4),
        "distinct_2": round(distinct_n_per_gen(token_lists, 2), 4),
        "repetition_rate_4": round(
            sum(repetition_rate(t) for t in token_lists) / len(token_lists), 4),
        "max_repeat_run": max(max_repeat_run(t) for t in token_lists),
        "ttr": round(sum(type_token_ratio(t) for t in token_lists)
                     / len(token_lists), 4),
        "compression_ratio": round(compression_ratio(pooled), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {"phases": {}}
    table_rows: List[List[str]] = []

    for ph in PHASES:
        path = ARCHIVE_DIR / f"phase{ph}_samples.txt"
        if not path.exists():
            logger.warning("dosya yok, atlandı: %s", path)
            continue
        lines = parse_sample_file(path)
        if not lines:
            logger.warning("parse edilebilir satır yok: %s", path)
            continue
        phase_entry: Dict[str, object] = {}
        for mode, grp in group_by_mode(lines).items():
            m = phase_metrics(grp)
            phase_entry[mode] = m
            table_rows.append([
                f"faz{ph}", mode, str(m["n_gens"]),
                f"{m['distinct_1']:.4f}", f"{m['distinct_2']:.4f}",
                f"{m['repetition_rate_4']:.4f}", str(m["max_repeat_run"]),
                f"{m['ttr']:.4f}", f"{m['compression_ratio']:.4f}"])
        report["phases"][f"phase{ph}"] = phase_entry
        logger.info("phase%d: modlar=%s", ph, list(phase_entry))

    json_path = OUT_DIR / "baseline_samples.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    header = (f"{'faz':<6} {'mod':<8} {'n':>3} {'dist-1':>8} {'dist-2':>8} "
              f"{'rep-4':>8} {'maxrun':>7} {'ttr':>8} {'zlib':>8}")
    txt_lines = [header, "-" * len(header)]
    txt_lines += [" ".join(f"{c:<8}" if i < 2 else f"{c:>8}"
                           for i, c in enumerate(row)) for row in table_rows]
    txt_path = OUT_DIR / "baseline_samples.txt"
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    logger.info("json -> %s", json_path)
    logger.info("özet -> %s", txt_path)
    print("\n".join(txt_lines))


if __name__ == "__main__":
    main()
