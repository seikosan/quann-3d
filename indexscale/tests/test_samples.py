"""(c) Üretim sample dosyası genmetrics.parse_sample_file ile parse edilebiliyor.

generate_samples'ın yazdığı satır biçimi (BAĞLAM: ... ||| GREEDY/SAMPLE: ...)
genmetrics METRIC MODÜLÜNÜN parser'ıyla çözülmeli; mod'lar ve token'lar
beklenir gibi; aynı seed → aynı çıktı (determinizm).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Modül adı çakışması kilidi: metrics fraud/src ile ortak üst-düzey ad;
# takım-koşusunda sys.modules önbelleği sys.path'ten önce geçer ve başka bir
# paketin src'si path başında olabilir. genmetrics'i path'in başına sabitle,
# önbelleği düşür, taze çözümlə (conftest genmetrics'i zaten sys.path'e koyar).
_GM = Path(__file__).resolve().parents[2] / "genmetrics"
if str(_GM) in sys.path:
    sys.path.remove(str(_GM))
sys.path.insert(0, str(_GM))
sys.modules.pop("metrics", None)

from metrics import parse_sample_file  # noqa: E402  (conftest sys.path)

from indexscale.common import SEED, split_80_10_10
from indexscale.jump import (
    JumpModel,
    build_follower_matrix,
    build_index,
    cluster_words,
    generate_samples,
    row_denominators,
    word_embeddings,
)
from indexscale.run_scale import encode_split, select_index_source


def _tiny_model():
    """Minik ama gerçek model: 120 cümlelik toy corpus, dim=8, 2 bölge."""
    rng_words = ["selam", "dünya", "su", "ekmek", "yol", "güneş",
                 "deniz", "rüzgar", "kitap", "okul"]
    texts = [" ".join(rng_words[i % len(rng_words)]
                      for i in range(j, j + 7))
             for j in range(0, 120 * 7, 7)]
    train, val, _test = split_80_10_10(texts, seed=SEED)
    index_texts = select_index_source(train, 50)
    vocab, itos, index_ids, _v, _t = encode_split(
        index_texts, [], [], min_freq=1)
    m = len(vocab) + 1
    words, followers = build_index(index_ids)
    mat = build_follower_matrix(words, followers, m)
    counts = np.bincount(np.asarray(followers, dtype=np.int64),
                         minlength=m).astype(np.float64)
    alpha = 1e-4
    unigram_p = (counts + 1.0) / (float(words.shape[0]) + alpha * m)
    emb = word_embeddings(m, 8, seed=SEED)
    _lab, centroids, members = cluster_words(emb, 2, seed=SEED)
    model = JumpModel(
        emb=emb, centroids=centroids, members=members, follower_mat=mat,
        row_denom=row_denominators(mat, alpha, m), alpha=alpha,
        unigram_p=unigram_p, ctx_k=3, top_m=5, n_clusters_use=2,
        temperature=0.1, ctx_decay=0.1, uni_mix=0.2)
    val_texts = [s for s in val if s.strip()][:4]
    return model, val_texts, vocab, itos


def test_sample_lines_parse_with_genmetrics(tmp_path):
    """Üretilen satırlar dosyaya yazılır → parse_sample_file çözer."""
    model, val_texts, vocab, itos = _tiny_model()
    lines = generate_samples(model, val_texts, vocab, itos,
                             n_samples=4, n_tokens=10, sample_temperature=0.8)
    assert len(lines) == 8  # 4 bağlam × (GREEDY + SAMPLE)
    f = tmp_path / "samples_test.txt"
    header = "# test — seed=42\n"
    f.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    parsed = parse_sample_file(f)
    assert len(parsed) == 8  # '#' başlığı atlandı, 8 veri satırı kaldı
    modes = [p.mode for p in parsed]
    assert modes == ["GREEDY", "SAMPLE"] * 4
    assert all(p.tokens for p in parsed)  # her satırda >=1 token
    assert all(p.context for p in parsed)


def test_sample_generation_deterministic(tmp_path):
    """Aynı seed + aynı model → birebir aynı sample satırları."""
    model, val_texts, vocab, itos = _tiny_model()
    a = generate_samples(model, val_texts, vocab, itos, n_samples=3,
                         n_tokens=8, seed=SEED)
    b = generate_samples(model, val_texts, vocab, itos, n_samples=3,
                         n_tokens=8, seed=SEED)
    assert a == b


def test_score_samples_file_roundtrip(tmp_path):
    """score_samples_file, parse'ın ürettiği dosyadan mod bazlı metrik verir."""
    from indexscale.run_scale import score_samples_file

    model, val_texts, vocab, itos = _tiny_model()
    lines = generate_samples(model, val_texts, vocab, itos, n_samples=2,
                             n_tokens=12)
    f = tmp_path / "samples_roundtrip.txt"
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = score_samples_file(f)
    assert rep["n_lines"] == 4.0
    assert set(rep["per_mode"]) == {"GREEDY", "SAMPLE"}
    for mode_stats in rep["per_mode"].values():
        assert mode_stats["n"] == 2.0
        assert 0.0 <= mode_stats["compression_ratio"] <= 1.0
