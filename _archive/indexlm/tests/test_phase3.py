"""indexlm Faz 3 birim testleri: gömme determinizmi (seed sabiti) ve
unk/vocab-dışı kelime yolu. Stub tokenizer kullanır — gerçek BPE/corpus
dosyalarına bağımlı değildir, hızlı ve hermetik koşar.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phase3_jump import (  # noqa: E402
    PAD_ID,
    UNK_PIECE_ID,
    compose_word_embeddings,
    encode_train_positions,
    encode_words_bpe,
    restrict_bpe_vocab,
)


class StubTokenizer:
    """encode_batch/get_vocab sözleşmesine uyan sahte tokenizer.

    Kelime-başına tek parça: VOCAB'daki kelimeler tek id'ye, 'zzzqqq'
    korunan küme DIŞINDA bir id'ye (99), diğerleri boş parça listesine
    map edilir (UNK yolu testi için).
    """

    VOCAB = {"aa": 10, "bb": 11, "cc": 12, "dd": 13}

    def get_vocab(self):
        return dict(self.VOCAB)

    def encode_batch(self, texts, add_special_tokens=False):
        out = []
        for t in texts:
            ids = []
            for w in t.split():
                if w == "zzzqqq":
                    ids.append(99)  # korunan küme DIŞINDA parça
                elif w in self.VOCAB:
                    ids.append(self.VOCAB[w])
            out.append(SimpleNamespace(ids=ids, tokens=[str(i) for i in ids]))
        return out


def test_word_embedding_determinism_and_normalization():
    """Aynı girdi + aynı ağırlık → birebir aynı matris; satırlar normalize.

    Determinizm iddiası (docstring: 'girdiler aynıysa çıktı birebir aynı')
    doğrudan koşılır: iki çağrı np.array_equal ile karşılaştırılır.
    """
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((20, 8)).astype(np.float32)
    piece_ids = [[10, 11], [12], [], [13, 13, 10]]
    a = compose_word_embeddings(weights, ["w0", "w1", "w2", "w3"],
                                piece_ids, unk_row=UNK_PIECE_ID)
    b = compose_word_embeddings(weights, ["w0", "w1", "w2", "w3"],
                                piece_ids, unk_row=UNK_PIECE_ID)
    assert a.shape == (4, 8)
    assert np.array_equal(a, b), "gömme kompozisyonu deterministik değil"
    norms = np.linalg.norm(a, axis=1)
    assert np.allclose(norms, 1.0), f"satırlar L2 normalize değil: {norms}"
    # Boş parça satırı (w2) → <unk> parça satırının normalize hâline eşit
    unk_expect = weights[UNK_PIECE_ID] / np.linalg.norm(weights[UNK_PIECE_ID])
    assert np.allclose(a[2], unk_expect, atol=1e-6)


def test_unknown_word_path_end_to_end():
    """Vocab-dışı kelime: parçası korunmayan kelime → boş liste → UNK satırı.

    encode_words_bpe korunan küme dışını atar; compose boş listeyi unk_row'a
    düşürür; çıktı sonlu ve normalize kalır (score() çökmez).
    """
    tok = StubTokenizer()
    kept = {PAD_ID, UNK_PIECE_ID, 10, 11, 12, 13}
    pieces = encode_words_bpe(tok, kept, ["aa", "zzzqqq", "cc"])
    assert pieces[0] == [10]         # 'aa' → tek parça 10
    assert pieces[1] == [], "korunmayan parça süzülmeli"
    assert pieces[2] == [12]
    rng = np.random.default_rng(7)
    weights = rng.standard_normal((20, 8)).astype(np.float32)
    emb = compose_word_embeddings(weights, ["aa", "zzzqqq", "cc"],
                                  pieces, unk_row=UNK_PIECE_ID)
    assert np.isfinite(emb).all(), "UNK yolu sonlu gömme üretmedi"
    unk_expect = weights[UNK_PIECE_ID] / np.linalg.norm(weights[UNK_PIECE_ID])
    assert np.allclose(emb[1], unk_expect, atol=1e-6), \
        "vocab-dışı kelime <unk> satırına düşmedi"


def test_restrict_vocab_keeps_specials_and_frequent():
    """Kısıtlı BPE vocab: özel tokenlar HER ZAMAN korunur + en sık parçalar."""
    tok = StubTokenizer()
    texts = ["aa aa bb", "aa cc"]  # aa×3, bb×1, cc×1
    kept, total = restrict_bpe_vocab(tok, texts, limit=4)
    assert {PAD_ID, 1, UNK_PIECE_ID} <= kept, "özel tokenlar korunmadı"
    assert total == 5, f"parça sayımı yanlış: {total}"
    assert 10 in kept and len(kept) == 4, "en sık parça (10) girmedi/limit aşımı"
    assert 11 not in kept, "limit dolunca nadir parça dışarıda kalmalı"


def test_encode_train_positions_padding():
    """Pozisyon üretimi: t=1'de bağlam sol-PAD dolgulu, hedef doğru parça."""
    tok = StubTokenizer()
    kept = {PAD_ID, UNK_PIECE_ID, 10, 11, 12}
    ctx, tgt = encode_train_positions(tok, kept, ["aa bb"], pool_w=4,
                                      seq_len=10)
    # 'aa bb' → parçalar [10, 11] (stub: harf başına); tek pozisyon t=1
    assert ctx.shape == (1, 4) and tgt.shape == (1,)
    assert tgt[0] == 11
    assert list(ctx[0]) == [PAD_ID, PAD_ID, PAD_ID, 10], \
        f"sol padding hatalı: {ctx[0]}"
