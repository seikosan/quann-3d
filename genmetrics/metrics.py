#!/usr/bin/env python3
"""genmetrics — üretilen metnin kalitesini sayısallaştıran ölçüm katmanı.

Saf Python (stdlib + re); harici NLP paketi yok. indexlm'in dört fazındaki
"anlam kopuk / <unk> döngüsü" hükümlerini gözle vermek yerine ölçülebilir
kılmak için yazıldı; sonraki denemeler (ölçekleme eğrisi, kopya mekanizması)
bu ölçülerle kıyaslanacak.

Metrik tanımları (bkz. README.md):
  distinct_n      : benzersiz n-gram / toplam n-gram (kaydiran pencere)
  repetition_rate : 1 - distinct_n  = (toplam - benzersiz) / toplam n-gram
  max_repeat_run  : ardışık en uzun TEK-token tekrar zinciri
  type_token_ratio: benzersiz token / toplam token
  compression_ratio: len(zlib.compress(text, 9)) / len(text utf-8 bayt)
"""
from __future__ import annotations

import logging
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

logger = logging.getLogger("genmetrics")

# Türkçe dahil noktalama: token'dan ayrılıp kendi token'ı olur.
_PUNCT_RE = re.compile(r"([.,;:!?…\"'«»()\[\]\-–—])")

# Sample dosyası satır biçimi (arşiv indexlm sample'larıyla birebir):
#   BAĞLAM: <bağlam> ||| GREEDY: <üretilen>
#   BAĞLAM: <bağlam> ||| SAMPLE: <üretilen>
#   BAĞLAM: <bağlam> ||| ÜRETİM: <üretilen>   (faz1 tek-mod biçimi)
_SAMPLE_RE = re.compile(
    r"^BAĞLAM:\s*(?P<context>.*?)\s*\|\|\|\s*"
    r"(?P<mode>[A-ZÜİÖÇŞĞ]+):\s*(?P<text>.*)$")


def tokenize(text: str) -> List[str]:
    """Boşluk bölmesi + noktalama ayrımı. <unk> TEK token kalır.

    Args:
        text: Ham üretilen metin.

    Returns:
        Token listesi (boş string'ler atılmış).
    """
    spaced = _PUNCT_RE.sub(r" \1 ", text)
    return [t for t in spaced.split() if t]


def _ngram_counts(tokens: Sequence[str], n: int) -> tuple:
    """(toplam n-gram sayısı, benzersiz n-gram sayısı). n<=0 → (0,0)."""
    if n <= 0:
        return 0, 0
    total = len(tokens) - n + 1
    if total <= 0:
        return 0, 0
    uniq = len({tuple(tokens[i:i + n]) for i in range(total)})
    return total, uniq


def distinct_n(tokens: Sequence[str], n: int) -> float:
    """Korpus düzeyinde n-gram çeşitliliği: benzersiz/total n-gram.

    Kaydiran pencere: "a b a b" için n=2 bigramlar (a,b),(b,a),(a,b) →
    3 toplam, 2 benzersiz → 2/3. n > token sayısı → 0.0 (tanımsız).
    """
    total, uniq = _ngram_counts(tokens, n)
    return uniq / total if total > 0 else 0.0


def distinct_n_per_gen(gen_tokens_list: Sequence[Sequence[str]], n: int) -> float:
    """Üretim bazında ortalama distinct-n (her üretimin kendi oranı ortalanır).

    n token'dan KISA üretimler atılır (oran tanımsız); hiç geçerli üretim
    yoksa 0.0 döner.
    """
    vals = [distinct_n(g, n) for g in gen_tokens_list if len(g) >= n]
    return sum(vals) / len(vals) if vals else 0.0


def repetition_rate(tokens: Sequence[str], n: int = 4) -> float:
    """Tekrar eden n-gram oranı: (toplam - benzersiz) / toplam = 1 - distinct_n.

    0.0 = hiç n-gram yinelenmiyor; 1.0 = tüm n-gram'lar tek tip.
    n > token sayısı → 0.0 (tanımsız, döngü iddiası kurulamaz).
    """
    total, uniq = _ngram_counts(tokens, n)
    return (total - uniq) / total if total > 0 else 0.0


def max_repeat_run(tokens: Sequence[str]) -> int:
    """Ardışık en uzun TEK-token tekrar zinciri ("ve ve ve" → 3).

    Döngü olgusunun (ör. "ve ve ve ..." greedy çöküşü) doğrudan ölçüsü.
    Boş girdi → 0.
    """
    best = cur = 0
    prev: object = None
    for t in tokens:
        cur = cur + 1 if t == prev else 1
        prev = t
        if cur > best:
            best = cur
    return best


def type_token_ratio(tokens: Sequence[str]) -> float:
    """TTR = benzersiz token / toplam token. Boş girdi → 0.0."""
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def compression_ratio(text: str, level: int = 9) -> float:
    """zlib boyut oranı: len(compress(text, level)) / len(text utf-8).

    Düşük oran = metin çok sıkışıyor = tekrar yüksek; yüksek oran =
    yordumsallık yüksek. (0,1] aralığı; boş metin → 1.0. Aynı girdi →
    aynı çıktı (zlib level sabit).
    """
    data = text.encode("utf-8")
    if not data:
        return 1.0
    return len(zlib.compress(data, level)) / len(data)


def generation_metrics(tokens: Sequence[str]) -> Dict[str, float]:
    """Tek üretimin tüm metrikleri (run_baseline + testler aynı tanımı kullanır).

    Returns:
        distinct_1, distinct_2, repetition_rate_4, max_repeat_run, ttr.
    """
    return {
        "distinct_1": distinct_n(tokens, 1),
        "distinct_2": distinct_n(tokens, 2),
        "repetition_rate_4": repetition_rate(tokens, 4),
        "max_repeat_run": float(max_repeat_run(tokens)),
        "ttr": type_token_ratio(tokens),
    }


@dataclass(frozen=True)
class SampleLine:
    """Sample dosyasındaki tek satır: bağlam + mod + üretilen metin."""

    context: str
    mode: str
    text: str
    tokens: List[str]


def parse_sample_file(path: Path) -> List[SampleLine]:
    """`BAĞLAM: ... ||| <MOD>: ...` satırlarını parse et.

    '#' ile başlayan başlık ve boş satırlar atlanır; biçime uymayan
    satır UYARI loglanıp atlanır (sessiz veri kaybı olmaz).
    """
    out: List[SampleLine] = []
    for lineno, raw in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE_RE.match(line)
        if m is None:
            logger.warning("parse edilemedi (satır %d): %.60s", lineno, line)
            continue
        text = m.group("text")
        out.append(SampleLine(
            context=m.group("context"), mode=m.group("mode"),
            text=text, tokens=tokenize(text)))
    logger.info("%s: %d satır parse edildi", Path(path).name, len(out))
    return out
