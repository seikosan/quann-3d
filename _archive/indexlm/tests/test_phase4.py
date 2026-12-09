"""indexlm Faz 4 birim testleri: birlikte-ızgara kurulumu ve iki gömme
hattının LM-BPE parametre paylaşımları (regression guard). Hermetik —
corpus/BPE/torch eğitimi gerektirmez.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import phase3_jump as p3  # noqa: E402
import phase4_joint as p4  # noqa: E402


def test_grid_composition_and_uniqueness():
    """17 benzersiz aday: 15 tam {top_r}×{T} bloğu + 2 tekli değişim.

    Aday sayısı × parametre kombinasyonu doğruluğu: her satır BASE_PARAMS
    üzerine EN FAZLA İKİ alandan farklı olmalı; teklikler tam olarak BİR
    alandan farklı ve temel değerini (uni_mix=0.2, f_alpha=0.0001)
    TEKRARLAMAMALI (Faz 3 konfigürasyonu tam blokta zaten var).
    """
    grid = p4.build_grid()
    assert len(grid) == 17
    keys = [tuple(sorted(r.items())) for r in grid]
    assert len(set(keys)) == 17, "ızgarada tekrar eden aday var"
    # İlk 15: tam blok — her (top_r, T) çifti birebir
    expected_block = {(tr, t) for tr in p4.TOP_R_GRID for t in p4.TEMP_GRID}
    block_pairs = {(r["top_r"], r["temperature"]) for r in grid[:15]}
    assert block_pairs == expected_block, "tam blok {top_r}×{T} eksik/fazla"
    # Son 2: tekli değişimler — tam olarak 1 alan farklı, ctx_decay sabit
    for row in grid[15:]:
        diff = {k for k in row if row[k] != p4.BASE_PARAMS[k]}
        assert len(diff) == 1, f"teklik birden fazla alandan farklı: {diff}"
        assert row["ctx_decay"] == p4.FIXED_CTX_DECAY, "ctx_decay sabit kalmalı"
    # ctx_decay HER adayda 0.1
    assert all(r["ctx_decay"] == 0.1 for r in grid)


def test_grid_contains_faz3_configuration():
    """Faz 3'ün sabit konfigürasyonu ızgarada ADAY olarak bulunmalı.

    Confounder kapatmanın ön koşulu: faz3'ün (rastgele değil öğrenilmiş
    gömmeyle) kullandığı T=0.1 / uni_mix=0.2 / f_alpha=0.0001 / top_r=2
    noktası birlikte taramanın bir satırı olmalı; aksi hâlde 'faz3'ün
    en iyi hâli' ızgarayla karşılaştırılamaz.
    """
    grid = p4.build_grid()
    faz3_point = {"top_r": 2, "temperature": 0.1, "uni_mix": 0.2,
                  "f_alpha": 0.0001, "ctx_decay": 0.1}
    assert faz3_point in grid, "Faz 3 konfigürasyonu ızgarada yok"
    # BASE_PARAMS da faz3 ile aynı olmalı (regression guard)
    for k, v in faz3_point.items():
        assert p4.BASE_PARAMS[k] == v, f"BASE_PARAMS[{k}] faz3'ten sapmış"
    # Sabitler faz3 ile birebir
    assert p4.FIXED_CTX_K == p3.FIXED_CTX_K
    assert p4.FIXED_N_CLUSTERS == p3.FIXED_N_CLUSTERS
    assert p4.FIXED_MIN_FREQ == p3.FIXED_MIN_FREQ


def test_learned_pipeline_shares_phase3_constants():
    """İki bölüm aynı LM-BPE parametrelerini paylaşır (regression guard).

    phase4'ün öğrenilmiş hattı phase3'ün SABİTLERİNİ import eder
    (POOL_W, SEQ_LEN, BPE_VOCAB_LIMIT, UNK_PIECE_ID) — kopya değil.
    Modül kimlikleri (is) eşit olmalı; biri değişirse diğerini de
    değişmeli (aynı gömme hattı garantisi).
    """
    assert p4.BPE_VOCAB_LIMIT is p3.BPE_VOCAB_LIMIT
    assert p4.POOL_W is p3.POOL_W
    assert p4.SEQ_LEN is p3.SEQ_LEN
    assert p4.UNK_PIECE_ID is p3.UNK_PIECE_ID
    # Gömme hattı fonksiyonları da phase3'ten gelen nesneler
    assert p4.build_learned_embeddings.__module__ == "phase4_joint"
    for fname in ("compose_word_embeddings", "encode_train_positions",
                  "encode_words_bpe", "restrict_bpe_vocab",
                  "train_next_word_lm", "load_bpeTokenizer", "copy_bpe"):
        assert getattr(p4, fname) is getattr(p3, fname), \
            f"{fname} phase3 kopyası değil, import edilmemiş"
