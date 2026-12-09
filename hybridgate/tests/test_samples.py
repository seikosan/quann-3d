"""Sample dosyası biçimi: genmetrics.parse_sample_file ile uyum sınaması.

Üretim biçimi (run_eval._generate_samples):
    BAĞLAM: <bağlam metni> ||| GREEDY: <üretilen>
    BAĞLAM: <bağlam metni> ||| SAMPLE: <üretilen>
genmetrics/metrics.py parse_sample_file bu dosyayı MODÜL olarak import
edilerek doğrulanır (ölçüm tanımı tek kaynak — kopya yok).
"""
from __future__ import annotations

from genmetrics.metrics import parse_sample_file  # type: ignore[import-not-found]


def test_parse_sample_file_roundtrip(tmp_path):
    """Yazılan dosya genmetrics ile aynı (context, mode, tokens) üçlüsünü verir."""
    src = tmp_path / "s.txt"
    src.write_text(
        "BAĞLAM: bir iki ||| GREEDY: üç dört\n"
        "BAĞLAM: beş altı ||| SAMPLE: yedi sekiz\n",
        encoding="utf-8",
    )
    lines = parse_sample_file(src)
    assert len(lines) == 2
    assert lines[0].context == "bir iki"
    assert lines[0].mode == "GREEDY"
    assert lines[1].mode == "SAMPLE"
    # tokens: üretilen metnin token listesi (boş değil)
    assert isinstance(lines[0].tokens, list)


def test_parse_sample_file_skips_comment_lines(tmp_path):
    """'#' ile başlayan açıklama satırları atlanır, veri satırları korunur."""
    src = tmp_path / "s.txt"
    src.write_text(
        "# hybridgate samples — tag=duman\n"
        "BAĞLAM: alpha beta ||| GREEDY: gama\n",
        encoding="utf-8",
    )
    lines = parse_sample_file(src)
    assert len(lines) == 1
    assert lines[0].context == "alpha beta"


def test_parse_sample_file_both_modes_same_context(tmp_path):
    """Aynı bağlamlı GREEDY+SAMPLE çifti doğru ayrıştırılır (üretim deseni)."""
    src = tmp_path / "s.txt"
    src.write_text(
        "BAĞLAM: x ||| GREEDY: a b c\n"
        "BAĞLAM: x ||| SAMPLE: a d e\n",
        encoding="utf-8",
    )
    lines = parse_sample_file(src)
    modes = [ln.mode for ln in lines]
    assert modes == ["GREEDY", "SAMPLE"]
    assert lines[0].tokens != lines[1].tokens
