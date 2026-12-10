"""genmetrics birim testleri: distinct-n, döngü ölçüleri, TTR sınırları,
sample-parser fixture ve compression deterministiği. Hermetik — ağır
hesap/eğitim yok, arşiv dosyalarına bağımlılık yok (fixture tmp'de).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Modül adı çakışması kilidi: metrics fraud/src ile ortak üst-düzey ad;
# takım-koşusunda sys.modules önbelleği sys.path'ten önce geçer. Kendi
# modülümüzü taze çözümlmek için önbelleği düşür (genmetrics zaten path'te).
sys.modules.pop("metrics", None)

from metrics import (  # noqa: E402
    compression_ratio,
    distinct_n,
    max_repeat_run,
    parse_sample_file,
    repetition_rate,
    tokenize,
    type_token_ratio,
)


def test_distinct_n_toy_cases():
    """(a) Toy distinct-n: hepsi benzersiz → 1.0; tekrarlı desen → düşük.

    NOT (spesifikasyon sapması, raporlandı): "a b a b" örneğinde 0.5
    değeri distinct-1'e (2 benzersiz tip / 4 token) karşılık gelir;
    standart kaydiran-pencere distinct-2 = 2/3 ≈ 0.667 (bigramlar
    (a,b),(b,a),(a,b): 3 toplam, 2 benzersiz). Her iki değer de burada
    doğrulanır.
    """
    uniq = ["k", "elma", "armut", "defter"]
    assert distinct_n(uniq, 1) == 1.0
    assert distinct_n(uniq, 2) == 1.0  # 3 bigram, 3 benzersiz
    abab = ["a", "b", "a", "b"]
    assert distinct_n(abab, 1) == 0.5          # 2/4 — spesifikasyon sayısı
    assert abs(distinct_n(abab, 2) - 2 / 3) < 1e-9  # 2/3 — standart formül
    assert distinct_n(["a"], 2) == 0.0         # n > uzunluk → tanımsız


def test_repeat_loop_detection():
    """(b) "ve ve ve" döngüsü: max_repeat_run ≥ 3 + repetition_rate yüksek."""
    loop3 = tokenize("ve ve ve")
    assert max_repeat_run(loop3) == 3
    assert max_repeat_run(["a", "b", "a", "a", "a", "b"]) == 3  # en uzun zincir
    # 12 token'lık gerçekçi greedy çöküşü ("ve"×12)
    collapse = ["ve"] * 12
    assert max_repeat_run(collapse) == 12
    rep = repetition_rate(collapse, n=4)
    # 9 dört-gram, 1 benzersiz → (9-1)/9 ≈ 0.889
    assert rep > 0.8, f"tekrar oranı beklenenin altında: {rep}"
    assert repetition_rate(tokenize("güneş doğu batı"), n=4) == 0.0  # tanımsız


def test_ttr_bounds():
    """(c) TTR sınırları: (0,1]; tümü farklı → 1.0; boş → 0.0."""
    assert type_token_ratio([]) == 0.0
    assert type_token_ratio(["a", "b", "c"]) == 1.0
    r = type_token_ratio(["ve", "ve", "bu", "bu"])
    assert 0.0 < r <= 1.0
    assert abs(r - 0.5) < 1e-9  # 2 benzersiz / 4 token
    assert type_token_ratio(["x"] * 10) == 0.1  # 1/10 alt sınırı davranışı


def test_sample_parser_fixture(tmp_path):
    """(d) Parser fixture: iki modlu satır + başlık doğru ayrılır."""
    fixture = tmp_path / "phaseX_samples.txt"
    fixture.write_text(
        "# phaseX samples — seed=42 test fixture\n"
        "BAĞLAM: restorasyon ekibi, tarihi ||| GREEDY: eserlerin ve ve ve\n"
        "BAĞLAM: restorasyon ekibi, tarihi ||| SAMPLE: eski bir köyde,\n",
        encoding="utf-8")
    lines = parse_sample_file(fixture)
    assert len(lines) == 2, "başlık atlanmalı, 2 veri satırı kalmalı"
    assert lines[0].mode == "GREEDY"
    assert lines[0].context == "restorasyon ekibi, tarihi"
    assert lines[0].tokens[:2] == ["eserlerin", "ve"]  # noktalama ayrımı
    assert lines[1].mode == "SAMPLE"
    assert "<unk>" in tokenize("bir <unk> ve")  # <unk> tek token kalır
    # Biçime uymayan satır atlanır (sessiz kayıp yok — warning loglanır)
    fixture.write_text("BOZUK SATIR\nBAĞLAM: x ||| GREEDY: y\n",
                       encoding="utf-8")
    assert len(parse_sample_file(fixture)) == 1


def test_compression_ratio_deterministic():
    """(e) compression_ratio deterministik + aralık (0,1] + sıra sağlığı."""
    repetitive = "ve ve ve " * 200
    diverse = " ".join(
        f"kelime{i}" for i in range(200))
    r1 = compression_ratio(repetitive)
    r2 = compression_ratio(repetitive)
    assert r1 == r2, "aynı girdi farklı oran verdi (deterministik değil)"
    assert 0.0 < r1 <= 1.0
    assert compression_ratio("") == 1.0  # boş metin tanımı
    # Tekrarlı metin daha sıkışır → oran daha düşük (yordumsallık sırası)
    assert r1 < compression_ratio(diverse), \
        "tekrarlı metin 'diverse' metinden az sıkışmadı"
