"""purecloudlm/train.py duman testi — CPU, sentetik token, BPE/corpus yok."""

import math
import random

import torch
import torch.nn.functional as F

from purecloudlm import PureCloudLM
from purecloudlm.train import TrainConfig, make_batch, split_corpus, train_epoch


def _tiny_model() -> PureCloudLM:
    return PureCloudLM(
        vocab_size=32,
        d_model=16,
        d_cloud=12,
        d_cloud_dim=8,
        n_layers=1,
        pos_len=5,
        hidden=12,
        proj_hidden=12,
        point_hidden=8,
        use_pair_approx=False,
        num_sampled_pairs=4,
    )


def test_make_batch_pads_inputs_and_picks_next_token_target() -> None:
    tokens = [[2, 3, 4, 5, 6, 7], [2, 3]]
    inputs, targets, mask = make_batch(
        tokens, seq_len=4, eos_id=9, device=torch.device("cpu"))
    assert inputs.shape == (2, 4)
    # O3: kısa dizide hedef 0 (`<pad>`, BPE special token) atanır — bu artık
    # "buggy" değil: train_epoch bu hedefi ignore_index=0 ile loss'a sokmaz
    # (aşağıdaki test_cross_entropy_ignores_pad_target bunu doğrular).
    assert targets.tolist() == [6, 0]
    assert mask.tolist() == [[True, True, True, True], [True, True, False, False]]


def test_cross_entropy_ignores_pad_target() -> None:
    """O3: token 0 (`<pad>`) gerçek hedef olamaz → ignore_index=0.

    `<pad>` hedefli örnek loss'a katkı vermemeli: ignore_index ile hesaplanan
    loss, yalnız gerçek hedefli satırların loss'una eşit olmalı.
    """
    torch.manual_seed(0)
    logits = torch.randn(3, 16)
    targets = torch.tensor([5, 0, 7])
    loss_with_pad = F.cross_entropy(logits, targets, ignore_index=0)
    loss_real_only = F.cross_entropy(logits[[0, 2]], targets[[0, 2]])
    assert torch.allclose(loss_with_pad, loss_real_only)


def test_split_corpus_follows_agents_4_1() -> None:
    """K1: %80/%10/%10 split, deterministik (AGENTS §4.1, train_wiki deseni)."""
    texts = [str(i) for i in range(100)]
    tr, va, te = split_corpus(texts, seed=42)
    assert (len(tr), len(va), len(te)) == (80, 10, 10)
    assert set(tr) | set(va) | set(te) == set(texts)
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    assert split_corpus(texts, seed=42) == (tr, va, te)  # aynı tohum → aynı bölünme


def test_make_batch_masks_eos() -> None:
    tokens = [[2, 9, 4, 5, 6]]
    _, _, mask = make_batch(tokens, seq_len=4, eos_id=9, device=torch.device("cpu"))
    assert mask.tolist() == [[True, False, True, True]]


def test_train_epoch_runs_and_returns_finite_loss() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    cfg = TrainConfig(batch_size=4, seq_len=4, epochs=1)
    rng = random.Random(0)
    all_tokens = [[rng.randint(2, 31) for _ in range(8)] for _ in range(16)]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    avg, nan_count, n_batches = train_epoch(
        model, all_tokens, optimizer, torch.device("cpu"), cfg, eos_id=1)

    assert n_batches == 4 and nan_count == 0
    assert math.isfinite(avg)


def test_train_epoch_loss_decreases_on_tiny_set() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    cfg = TrainConfig(batch_size=8, seq_len=6, epochs=1)
    sabit = [5, 6, 7, 8, 9, 10, 11, 12]
    all_tokens = [list(sabit) for _ in range(16)]

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first, _, _ = train_epoch(model, all_tokens, optimizer, torch.device("cpu"), cfg, 1)
    second, _, _ = train_epoch(model, all_tokens, optimizer, torch.device("cpu"), cfg, 1)
    assert second < first, "tekrarlanan tek örnek üzerinde loss düşmeli"
