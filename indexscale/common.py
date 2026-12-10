"""indexscale ortak yardımcıları: yükleme, bölme (AGENTS §4.1), tokenizasyon,
vocab, log.

Kapalı indexlm kolundan (_archive/indexlm/common.py) TAZE port — `_archive/`
import edilmez. Arşiv kusuru düzeltildi: arşivde DATA_PATH `_archive/` içine
gösteriyordu ve corpus bulunamıyordu; burada yollar repo-kökü görelidir
(REPO = bu dosyanın dedesinin dizini = depo kökü).

CPU-only: torch kullanılmaz (MPS'te ayrı eğitim koşuyor — dokunulmaz).
"""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import List, Tuple

# Repo kökü: indexscale/common.py → indexscale/ → <repo>
REPO: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = REPO / "data" / "turkish_wiki_1500k.txt"
SEED: int = 42


def load_sentences(path: Path = DATA_PATH,
                   max_texts: int | None = None) -> List[str]:
    """Corpus'u satır satır okur; boş satırlar atlanır.

    Args:
        path: Satır başına bir cümle içeren dosya.
        max_texts: Verilirse ilk N dolu satır alınır (duman testi için).
    """
    texts: List[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            texts.append(s)
            if max_texts is not None and len(texts) >= max_texts:
                break
    return texts


def split_80_10_10(texts: List[str],
                   seed: int = SEED) -> Tuple[List[str], List[str], List[str]]:
    """AGENTS.md §4.1 ZORUNLU bölme: %80 train / %10 val / %10 test.

    random.Random(seed).shuffle ile deterministiktir; AGENTS §4.1'deki
    `random.seed(seed); random.shuffle(...)` dilimleriyle birebir aynı
    permütasyonu üretir (aynı Mersenne stream). Test yalnız değerlendirme
    içindir; üç bölüm çift çift kesişmez.
    """
    data = list(texts)
    rng = random.Random(seed)
    rng.shuffle(data)
    n = len(data)
    tr = int(n * 0.8)
    va = int(n * 0.1)
    return data[:tr], data[tr:tr + va], data[tr + va:]


def tokenize(sentence: str) -> List[str]:
    """Kelime-seviyesi tokenizer: küçük harf + boşluk ayacı.

    BPE KULLANILMAZ: kapalı kolun faz2-v2 protokolü de kelime-seviyesidir
    (BPE yalnız faz3/4'te öğrenilmiş gömme testindeydi; o hat kapandı).
    """
    return sentence.lower().split()


def build_vocab(sentences: List[str], min_freq: int = 2) -> Tuple[dict, List[str]]:
    """İndeks cümlelerinden kelime→id ve id→kelime sözlüğü kurar.

    Args:
        sentences: Yalnız indeks kaynağı (train alt kümesi). Val/test
            ASLA dahil edilmez (AGENTS §4.1).
        min_freq: Eşik altındaki kelimeler vocab dışı (UNK) sayılır.
    """
    counts: dict[str, int] = {}
    for s in sentences:
        for tok in tokenize(s):
            counts[tok] = counts.get(tok, 0) + 1
    vocab: dict[str, int] = {}
    for tok, c in sorted(counts.items()):
        if c >= min_freq:
            vocab[tok] = len(vocab)
    itos: List[str] = [""] * len(vocab)
    for tok, i in vocab.items():
        itos[i] = tok
    return vocab, itos


def encode(sentence: str, vocab: dict) -> List[int]:
    """Cümleyi id dizisine çevirir; vocab dışı kelime UNK (id=len(vocab)) olur.

    UNK sabit id sayesinde konum kaymaz; sembol uzayı m = len(vocab)+1.
    """
    unk = len(vocab)
    return [vocab.get(t, unk) for t in tokenize(sentence)]


def log_line(path: Path, msg: str) -> None:
    """logs/ APPEND-ONLY: satır sonu ekle; mevcut içeriğe dokunma (AGENTS §3.3)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")


def step_header(path: Path, step: int | str, total: int, msg: str) -> None:
    """Adım başlığı: `=== [YYYY-MM-DD HH:MM] N/M: mesaj ===` (AGENTS §3.4).

    `step` alt-adım etiketi de alabilir (ör. "5b"): aynı ana adımın ikinci
    alt geçişi için — logda iki ayrı adımın aynı numarayı taşımaması için.
    """
    stamp = time.strftime("%Y-%m-%d %H:%M")
    log_line(path, f"=== [{stamp}] {step}/{total}: {msg} ===")
