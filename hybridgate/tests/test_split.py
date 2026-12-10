"""Split determinizmi (seed=42) + örnek/paket türetme determinizmi.

split_corpus, training/train_wiki.py:117-132 replikasıdır; AGENTS §4.1'in
dilimleme kodbloğuyla (random.seed(42); random.shuffle; int(n*0.8) dilimleri)
birebir eşitlik sınanır. make_batches, iter_shuffled_batches'in
deterministik sadeleştirmesidir (train_wiki.py:43-98): örnek kümesi korunur.
"""
from __future__ import annotations

import random

from hybridgate.common import (
    BATCH_SIZE,
    SPLIT_SEED,
    build_examples,
    load_txt,
    make_batches,
    split_corpus,
)


def _toy(n: int = 1000) -> list:
    return [f"cümle {i}" for i in range(n)]


def test_split_deterministic_same_input_same_split():
    """Aynı girdi + aynı seed → iki çağrı birebir aynı üç bölümü döner."""
    texts = _toy()
    a = split_corpus(texts, seed=SPLIT_SEED)
    b = split_corpus(list(texts), seed=SPLIT_SEED)
    assert a == b


def test_split_matches_agents_section_4_1_block():
    """AGENTS §4.1 kodbloğuyla birebir eşitlik (aynı Mersenne stream)."""
    texts = _toy(1000)
    # AGENTS §4.1 referans dilimi:
    all_texts = list(texts)
    random.seed(42)
    random.shuffle(all_texts)
    n = len(all_texts)
    tr, va = int(n * 0.8), int(n * 0.1)
    ref = (all_texts[:tr], all_texts[tr:tr + va], all_texts[tr + va:])
    assert split_corpus(texts, seed=42) == ref


def test_split_sizes_and_disjointness():
    """80/10/10 oranları, çift çift kesişimsizlik, birleşim = girdi."""
    texts = _toy(1000)
    tr, va, te = split_corpus(texts, seed=SPLIT_SEED)
    assert (len(tr), len(va), len(te)) == (800, 100, 100)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert sorted(tr + va + te) == sorted(texts)


def test_split_seed_changes_permutation():
    """Farklı seed → farklı permütasyon (split gerçekten seed'e bağlı)."""
    texts = _toy(200)
    assert split_corpus(texts, seed=42) != split_corpus(texts, seed=43)


def test_run_pipeline_split_seed_param_wired():
    """--split-seed plumbing regresyon kilidi: run_pipeline split_seed alır.

    PROTOKOL (s43/split42 olayı, 2026-12-10): split tohumu modelin eğitimde
    kullandığı tohumla eşleşmeli. s43 model seed=43 split'te eğitildi
    (train_wiki.py:190 args.seed); seed=42 split ile değerlendirilirse test
    diliminin ~%79,7'si modelin train verisine ait olur → PPL artefaktı
    (85.03 gerçek ↔ 38.31 kontamine). Parametre yoksa/varsayılan 42'den
    saparsa bu test kırılır.
    """
    import inspect
    import sys
    from pathlib import Path
    # Modül adı çakışması kilidi: run_eval genmetrics.metrics'i ister; takım-
    # koşusunda sys.modules önbelleğinde fraud/src/metrics.py olabilir (önbellek
    # sys.path'ten önce geçer). genmetrics'i path başına sabitle, taze çözümlə.
    _GM = Path(__file__).resolve().parents[2] / "genmetrics"
    if str(_GM) in sys.path:
        sys.path.remove(str(_GM))
    sys.path.insert(0, str(_GM))
    sys.modules.pop("metrics", None)
    from hybridgate.run_eval import run_pipeline
    sig = inspect.signature(run_pipeline)
    assert "split_seed" in sig.parameters
    assert sig.parameters["split_seed"].default == SPLIT_SEED


def test_load_txt_length_filter(tmp_path):
    """20-300 karakter filtresi + max_lines SEMANTİĞİ (ham satır sayacı)."""
    p = tmp_path / "c.txt"
    lines = ["kisa", " " * 25 + "x" * 25, "x" * 301, "x" * 300, ""]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    got = load_txt(p, max_lines=None)
    # "kisa"(4) atılır; " "*25+"x"*25 strip→25 x (20-300 ✓) alınır;
    # 301 atılır; 300 alınır; boş atılır (load_txt strip eder — train_wiki.py:110)
    assert got == ["x" * 25, "x" * 300]
    # max_lines=3 → ilk 3 HAM satır taranır → sadece strip-25 geçer
    assert load_txt(p, max_lines=3) == ["x" * 25]


def test_build_examples_windowing_and_filter():
    """≥seq_len+1 filtresi + (10→1) pencereler: n token → n-seq_len örnek."""
    short = [1] * 10            # 10 < 11 → elenir
    exact = list(range(11))     # 11 → 1 örnek: ([0..9], 10)
    long_ = list(range(13))     # 13 → 3 örnek
    ex = build_examples([short, exact, long_], seq_len=10)
    assert len(ex) == 4
    assert ex[0] == (list(range(10)), 10)
    assert ex[1] == (list(range(10)), 10)
    assert ex[2] == (list(range(1, 11)), 11)
    assert ex[3] == (list(range(2, 12)), 12)
    # Her örneğin penceresi 10 token; hedef pencereden SONRAKI token
    for w, t in ex:
        assert len(w) == 10


def test_make_batches_deterministic_and_covering():
    """Aynı girdi → aynı paketler; her örnek TAM bir kez; son paket artık."""
    ex = [(list(range(i, i + 10)), i + 10) for i in range(10)]
    b1 = make_batches(ex, batch_size=4, shuffle_seed=42)
    b2 = make_batches(list(ex), batch_size=4, shuffle_seed=42)
    assert b1 == b2
    assert [len(b) for b in b1] == [4, 4, 2]
    flat = [e for b in b1 for e in b]
    assert sorted(map(str, flat)) == sorted(map(str, ex))
    # Gerçek protokol boyutu: 64
    assert BATCH_SIZE == 64
