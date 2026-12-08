"""R10 CloudLMWithMemory testleri (CPU, deterministik, tiny boyutlar).

Kapsam (brief maddeleri):
  (a) zero-init mem_inject → ilk forward baseline CloudLM ile bit-identical
  (b) state_dict farkı YALNIZ yeni anahtarlar (memory_bank.*, mem_inject.*);
      mevcut CloudLM ad/şekilleri değişmemiş (§3.1)
  (c) ego_trace state_dict'te YOK (persistent=False buffer)
  (d) mem_inject sıfır-olmayan hâlde logits değişir (sanity)
  (e) şekil sözleşmesi (B,T) → (B,vocab) + (B,D) + (B,T,D) korunmuş
Ayrıca: ego pending aktivasyon birikimi (train modu) ve eval'de birikmeme.
"""

import torch

from cloudlm import CloudLM
from cloudlm.model_memory import CloudLMWithMemory


def _dims() -> dict:
    """Tüm testlerde kullanılan tiny boyut Sözleşmesi."""
    return dict(
        vocab_size=32, d_model=16, d_cloud=12, d_cloud_dim=8,
        n_layers=1, nhead=4, max_pos_len=5, hidden=12,
        proj_hidden=12, point_hidden=8, pool="max",
        cloud_attn=False, cloud_attn_heads=2,
    )


def _batch():
    """Deterministik tiny batch: tokens (B,T), mask (B,T)."""
    torch.manual_seed(11)
    tokens = torch.tensor([[2, 3, 4, 0, 0], [5, 6, 7, 8, 0]])
    mask = tokens != 0
    return tokens, mask


def _pair(num_memory: int = 4, **mem_kwargs):
    """Aynı tohumla (base, memory-model) çifti; base ağırlıkları mem'e yüklenir.

    load_state_dict(strict=False): memory_bank.*/mem_inject.* anahtarları
    ckpt'de yok → kendi initleriyle kalır (mem_inject zero-init).
    """
    torch.manual_seed(0)
    base = CloudLM(**_dims())
    torch.manual_seed(0)
    mem = CloudLMWithMemory(num_memory=num_memory, **_dims(), **mem_kwargs)
    mem.load_state_dict(base.state_dict(), strict=False)
    return base, mem


# --- (a) zero-init → baseline bit-identical -----------------------------------

def test_zero_init_forward_is_bit_identical_to_baseline() -> None:
    base, mem = _pair()
    base.eval()
    mem.eval()
    tokens, mask = _batch()
    with torch.no_grad():
        b_logits, b_point, b_points = base(tokens, mask)
        m_logits, m_point, m_points = mem(tokens, mask)
    # mem_inject zero-init → cloud_state + 0 → üç çıktı da BIT-identical
    assert torch.equal(b_logits, m_logits)
    assert torch.equal(b_point, m_point)
    assert torch.equal(b_points, m_points)


def test_zero_init_bit_identical_with_ego_enabled() -> None:
    """ego_enabled=True iken de T=0 → init çıktıları baseline ile aynı."""
    base, mem = _pair(ego_enabled=True)
    base.eval()
    mem.eval()
    assert torch.count_nonzero(mem.memory_bank.ego_trace) == 0
    tokens, mask = _batch()
    with torch.no_grad():
        b_logits, _, _ = base(tokens, mask)
        m_logits, _, _ = mem(tokens, mask)
    assert torch.equal(b_logits, m_logits)


# --- (b) state_dict: yalnız yeni anahtarlar ------------------------------------

def test_state_dict_diff_is_only_new_keys() -> None:
    base, mem = _pair()
    base_keys = set(base.state_dict())
    mem_keys = set(mem.state_dict())
    new_keys = mem_keys - base_keys
    removed = base_keys - mem_keys
    # Mevcut CloudLM ana adları KORUNDU (§3.1)
    assert removed == set()
    # Yeni anahtarlar yalnız memory_bank.* / mem_inject.* önekli
    assert new_keys, "memory_bank/mem_inject anahtarları eklenmiş olmalı"
    assert all(k.startswith(("memory_bank.", "mem_inject.")) for k in new_keys)
    # Ortak anahtarların şekilleri birebir aynı
    mem_sd = mem.state_dict()
    base_sd = base.state_dict()
    for k in base_keys:
        assert mem_sd[k].shape == base_sd[k].shape, k
        assert torch.equal(mem_sd[k], base_sd[k]), k


def test_state_dict_keys_identical_ego_on_off() -> None:
    """ego bayrağı state_dict anahtar adlarını değiştirmez (R9 deseni)."""
    _, off = _pair(ego_enabled=False)
    _, on = _pair(ego_enabled=True)
    assert set(off.state_dict()) == set(on.state_dict())
    on.load_state_dict(off.state_dict())  # strict yükleme çalışmalı


# --- (c) ego_trace state_dict DIŞI ----------------------------------------------

def test_ego_trace_absent_from_state_dict() -> None:
    _, mem = _pair(ego_enabled=True)
    assert "ego_trace" not in mem.state_dict()
    assert not any("ego_trace" in k for k in mem.state_dict())
    # Buffer olarak mevcudiyeti (named_buffers) korunur
    assert "memory_bank.ego_trace" in dict(mem.named_buffers())
    assert not mem.memory_bank.ego_trace.requires_grad


# --- (d) mem_inject sıfır-olmayan → logits değişir (sanity) ---------------------

def test_nonzero_mem_inject_changes_logits() -> None:
    _, mem = _pair()
    mem.eval()
    tokens, mask = _batch()
    with torch.no_grad():
        before, _, _ = mem(tokens, mask)
        # Enjeksiyonu bilerek aç: rastgele ama küçük ağırlık
        torch.manual_seed(5)
        with torch.no_grad():
            mem.mem_inject.weight.normal_(0.0, 0.05)
            mem.mem_inject.bias.normal_(0.0, 0.05)
        after, _, _ = mem(tokens, mask)
    assert not torch.allclose(before, after)  # bellek okuma artık etkili


# --- (e) şekil sözleşmesi --------------------------------------------------------

def test_forward_shape_contract_preserved() -> None:
    _, mem = _pair(num_memory=4)
    mem.eval()
    tokens, mask = _batch()
    d = _dims()
    with torch.no_grad():
        logits, next_point, points = mem(tokens, mask)
    B, T = tokens.shape
    assert logits.shape == (B, d["vocab_size"])
    assert next_point.shape == (B, d["d_cloud_dim"])
    assert points.shape == (B, T, d["d_cloud_dim"])
    assert torch.isfinite(logits).all()
    # mask'sız çağrı da çalışır (CloudLM sözleşmesi)
    with torch.no_grad():
        logits2, _, _ = mem(tokens)
    assert logits2.shape == (B, d["vocab_size"])


# --- ego pending aktivasyon birikimi (train modu) ---------------------------------

def test_train_forward_accumulates_pending_activation() -> None:
    """Train modunda forward → write() pending biriktirir; şekil (num_memory, d_cloud)."""
    _, mem = _pair(num_memory=4, ego_enabled=True)
    mem.train()
    tokens, mask = _batch()
    mem.memory_bank.reset_pending_activation()
    with torch.no_grad():  # şekil/birikim testi; grad akışı ayrı testlerde
        mem(tokens, mask)
    assert mem.memory_bank.pending_activation is not None
    assert mem.memory_bank.pending_activation.shape == (4, 12)  # (num_memory, d_cloud)
    taken = mem.memory_bank.take_pending_activation()
    assert taken.shape == (4, 12)
    assert mem.memory_bank.pending_activation is None  # take sonrası sıfırlandı


def test_eval_forward_does_not_accumulate_pending() -> None:
    """Eval modunda write() çağrılmaz → pending aktivasyona sızma yok."""
    _, mem = _pair(num_memory=4, ego_enabled=True)
    mem.eval()
    tokens, mask = _batch()
    mem.memory_bank.reset_pending_activation()
    with torch.no_grad():
        for _ in range(3):
            mem(tokens, mask)
    assert mem.memory_bank.pending_activation is None


def test_ego_disabled_accumulates_nothing() -> None:
    """ego_enabled=False → train forward sonrası da pending birikmez."""
    _, mem = _pair(num_memory=4, ego_enabled=False)
    mem.train()
    tokens, mask = _batch()
    mem.memory_bank.reset_pending_activation()
    with torch.no_grad():
        mem(tokens, mask)
    assert mem.memory_bank.pending_activation is None


# --- (f) R10 teşhis düzeltmesi: ego_trace_cap pass-through --------------------

def test_ego_trace_cap_passes_through_to_bank() -> None:
    """CloudLMWithMemory(ego_trace_cap=ρ) → MemoryBank.ego_trace_cap == ρ."""
    _, mem = _pair(num_memory=4, ego_enabled=True, ego_trace_cap=0.5)
    assert mem.memory_bank.ego_trace_cap == 0.5
    _, mem_default = _pair(num_memory=4, ego_enabled=True)
    assert mem_default.memory_bank.ego_trace_cap is None  # R9 geriye uyumlu


def test_ego_trace_cap_bounds_forward_path_trace() -> None:
    """Model üzerinden uçtan uca: dev aktivasyon update'i T'yi cap'ler."""
    _, mem = _pair(num_memory=4, ego_enabled=True, ego_eta=0.1, ego_p=2.0,
                   ego_trace_cap=0.5)
    bank = mem.memory_bank
    cap = 0.5 * bank.memory.norm().item()
    A = torch.full((4, bank.dim), 100.0)
    bank.apply_trace_update(A, gate_value=1.0)
    assert bank.ego_trace.norm().item() <= cap + 1e-9
