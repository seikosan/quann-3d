"""indexlm ortak yardımcıları: yükleme, bölme (AGENTS §4.1), tokenizasyon.

Saf Python/numpy; torch kullanılmaz (MPS'te ayrı eğitim koşuyor — CPU sabit).
"""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "turkish_sentences.txt"
SEED = 42


def load_sentences(path: Path = DATA_PATH, max_texts: int | None = None) -> List[str]:
    """Corpus'u satır satır okur. Boş satırlar atılır.

    Args:
        path: Cümle dosyası (satır başına bir cümle).
        max_texts: Verilirse ilk N cümle alınır (duman testi için).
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


def split_80_10_10(texts: List[str], seed: int = SEED) -> Tuple[List[str], List[str], List[str]]:
    """AGENTS.md §4.1 ZORUNLU bölme: %80 train / %10 val / %10 test.

    random.seed(seed); random.shuffle ile belirlenimci (deterministik) bölme.
    Test yalnız değerlendirme içindir; train/val/test hiçbir çifti kesişmez.
    """
    data = list(texts)
    rng = random.Random(seed)
    rng.shuffle(data)
    n = len(data)
    tr = int(n * 0.8)
    va = int(n * 0.1)
    return data[:tr], data[tr:tr + va], data[tr + va:]


def tokenize(sentence: str) -> List[str]:
    """Kelime-seviyesi tokenizer: küçük harf + boşluk ayacı. BPE yok (ilk tur basitliği)."""
    return sentence.lower().split()


def log_line(path: Path, msg: str) -> None:
    """logs/ APPEND-ONLY: satır sonu ekle; mevcut içeriğe dokunma (AGENTS §3.3)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")


def build_vocab(sentences: List[str], min_freq: int = 2) -> Tuple[dict, List[str]]:
    """Train split'ten kelime→id ve id→kelime sözlüğü kurar.

    Args:
        sentences: Yalnız train split (test/val ASLA dahil edilmez).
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
    itos: List[str] = ["" for _ in range(len(vocab))]
    for tok, i in vocab.items():
        itos[i] = tok
    return vocab, itos


def encode(sentence: str, vocab: dict) -> List[int]:
    """Cümleyi id dizisine çevirir; vocab dışı kelime atlanır (dizi kısa kalır).

    Not: Atlanan kelimeler konum kaydırır; zıplama modeli bunu kabul eder çünkü
    bağlam yine 'önceki k kelime' kuralıyla okunur. UNK tokeni konum bozmaz.
    """
    return [vocab[t] for t in tokenize(sentence) if t in vocab]
