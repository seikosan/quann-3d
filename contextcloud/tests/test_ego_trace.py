"""R9 EGO off-gradient trace-memory tests (CPU, deterministik, tiny dims).

Kapsam (brief maddeleri):
  (a) hata-geçidi eşik sınırı (ego_gate)
  (b) T güncelleme matematiği — elle hesaplanmış küçük örnek
  (c) enjeksiyon doğrusallığı (M_eff = M + alpha*T)
  (d) ego_trace buffer'ı state_dict'te YOK (§3.1)
  (e) bayraklar kapalıyken baseline bit-identical
Ayrıca: EgoErrorSignal EMA davranışı, yazma aktivasyonu birikimi ve
train_epoch ego uçtan-uca smoke.
"""

import torch

from contextcloud.train_memory_context import (
    EgoErrorSignal,
    MemoryBank,
    MemoryContextModel,
    ego_gate,
    train_epoch,
)


def _tiny_bank(**kwargs) -> MemoryBank:
    """Deterministik tiny MemoryBank (ego parametreleri kwargs'tan)."""
    torch.manual_seed(0)
    return MemoryBank(num_memory=4, dim=6, **kwargs)


# --- (a) gate threshold boundary -------------------------------------------

def test_gate_boundary_is_strict_greater_than() -> None:
    # ε == eşik → KAPALI (katı >); ε eşik üstü → AÇIK; altı → kapalı
    assert ego_gate(0.5, 0.5) == 0.0
    assert ego_gate(0.5 + 1e-9, 0.5) == 1.0
    assert ego_gate(0.4, 0.5) == 0.0
    assert ego_gate(1.0, 0.0) == 1.0
    assert ego_gate(0.0, 0.0) == 0.0  # ε==eşik==0 → kapalı


# --- EgoErrorSignal EMA -----------------------------------------------------

def test_ego_error_signal_first_call_zero_then_bounded() -> None:
    sig = EgoErrorSignal(momentum=0.5)
    assert sig.update(1.0) == 0.0  # ilk çağrı: baseline yok → ε=0
    # baseline=1.0, scale=1.0; loss=3.0 → dev=2.0 → ε=clip(2/1,0,1)=1.0
    assert sig.update(3.0) == 1.0
    # baseline güncellendi: mean=1.0+0.5*2=2.0, scale=1.0+0.5*(2-1)=1.5
    # loss=1.0 → dev=-1.0 → ε=clip(-1/1.5,0,1)=0.0
    assert sig.update(1.0) == 0.0
    # ε her zaman [0,1]
    for v in (100.0, 0.0, 2.5):
        e = sig.update(v)
        assert 0.0 <= e <= 1.0


def test_ego_error_signal_rejects_bad_momentum() -> None:
    for bad in (0.0, -0.1, 1.5):
        try:
            EgoErrorSignal(momentum=bad)
            raise AssertionError(f"momentum={bad} kabul edilmemeliydi")
        except ValueError:
            pass


# --- (b) update math: hand-computed small example ---------------------------

def test_trace_update_hand_computed() -> None:
    bank = _tiny_bank(ego_enabled=True, ego_eta=0.1, ego_p=2.0)
    # A (4x6): elle hesaplanabilir küçük değerler
    A = torch.zeros(4, 6)
    A[0, 0], A[0, 1], A[1, 0], A[3, 5] = 0.5, -2.0, 1.0, -0.25
    # S(ε)=1 iken ΔT = eta * sign(A) * |A|^p  (eta=0.1, p=2), T_0=0:
    #   0.5 → 0.1*1*0.25 = 0.025   |  -2.0 → 0.1*(-1)*4 = -0.4
    #   1.0 → 0.1*1*1   = 0.1      |  -0.25 → 0.1*(-1)*0.0625 = -0.00625
    # Diğer tüm hücreler 0 (sign(0)=0).
    expected = torch.zeros(4, 6)
    expected[0, 0], expected[0, 1], expected[1, 0], expected[3, 5] = \
        0.025, -0.4, 0.1, -0.00625
    bank.apply_trace_update(A, gate_value=1.0)
    assert torch.allclose(bank.ego_trace, expected, atol=1e-12)
    # S(ε)=0 → T değişmez
    bank.apply_trace_update(A, gate_value=0.0)
    assert torch.allclose(bank.ego_trace, expected, atol=1e-12)


def test_trace_update_decay_and_gate_interplay() -> None:
    bank = _tiny_bank(ego_enabled=True, ego_eta=1.0, ego_p=1.0, ego_decay=0.5)
    bank.ego_trace.copy_(torch.ones(4, 6))
    A = torch.zeros(4, 6)
    A[0, 0], A[0, 1], A[1, 0], A[3, 5] = 2.0, 0.0, -3.0, 0.0
    # decay önce: T=0.5 everywhere; sonra S=0 → sadece sönüm
    bank.apply_trace_update(A, gate_value=0.0)
    assert torch.allclose(bank.ego_trace, torch.full((4, 6), 0.5))
    # İkinci çağrı: decay HER adımda uygulanır → T yeniden 0.25; sonra
    # S=1 (eta=1, p=1): T = 0.25 + sign(A)*|A|
    #   A[0,0]=2 → 2.25 | A[1,0]=-3 → -2.75 | A[3,5]=0 → 0.25
    expected = torch.full((4, 6), 0.25)
    expected[0, 0], expected[1, 0], expected[3, 5] = 2.25, -2.75, 0.25
    bank.apply_trace_update(A, gate_value=1.0)
    assert torch.allclose(bank.ego_trace, expected, atol=1e-12)


def test_trace_update_not_in_optimizer_params() -> None:
    """T bir buffer → model.parameters() içinde değil, grad istemez."""
    bank = _tiny_bank(ego_enabled=True)
    names = {n for n, _ in bank.named_parameters()}
    assert "ego_trace" not in names
    assert not bank.ego_trace.requires_grad


# --- (b2) R10 teşhis düzeltmesi: ego_trace_cap ------------------------------

def test_trace_cap_rejects_nonpositive() -> None:
    for bad in (0.0, -0.5):
        try:
            _tiny_bank(ego_enabled=True, ego_trace_cap=bad)
            raise AssertionError(f"ego_trace_cap={bad} kabul edilmemeliydi")
        except ValueError:
            pass


def test_trace_cap_bounds_trace_norm() -> None:
    """Dev aktivasyonla T, cap*||M|| üzerine çıkamaz; yön korunur."""
    bank = _tiny_bank(ego_enabled=True, ego_eta=0.1, ego_p=2.0,
                      ego_trace_cap=0.5)
    cap = 0.5 * bank.memory.norm().item()
    A = torch.full((4, 6), 100.0)  # dev: cap'sız ‖T‖ ≈ 4900 olurdu
    bank.apply_trace_update(A, gate_value=1.0)
    t_norm = bank.ego_trace.norm().item()
    assert t_norm <= cap + 1e-9, f"||T||={t_norm} > cap={cap}"
    # Yön/sign korundu: tüm hücreler eşit ve pozitif (A>0 → ΔT>0 → cap
    # yalnız ölçek değiştirir, işaret/shape değiştirmez).
    assert torch.all(bank.ego_trace > 0)
    assert torch.allclose(bank.ego_trace, bank.ego_trace[0, 0].expand(4, 6),
                          atol=1e-9)


def test_trace_cap_inactive_below_bound() -> None:
    """Cap eşiğin ALTINDA kalan T'ye dokunmaz → ΔT formülü aynen korunur."""
    bank = _tiny_bank(ego_enabled=True, ego_eta=0.01, ego_p=2.0,
                      ego_trace_cap=0.5)
    cap = 0.5 * bank.memory.norm().item()
    A = torch.zeros(4, 6)
    A[0, 0], A[1, 0] = 0.5, 1.0  # ΔT = 0.0025, 0.01 (hand-computed deseni)
    bank.apply_trace_update(A, gate_value=1.0)
    expected = torch.zeros(4, 6)
    expected[0, 0], expected[1, 0] = 0.0025, 0.01
    assert bank.ego_trace.norm().item() < cap  # ön koşul: cap devre dışı
    assert torch.allclose(bank.ego_trace, expected, atol=1e-12)


def test_trace_cap_none_preserves_r9_behavior() -> None:
    """cap=None (varsayılan) → R9 sınırsız birikimi aynen (geriye uyumlu)."""
    bank = _tiny_bank(ego_enabled=True, ego_eta=0.1, ego_p=2.0)
    assert bank.ego_trace_cap is None
    A = torch.full((4, 6), 100.0)
    bank.apply_trace_update(A, gate_value=1.0)
    # cap olsaydı ‖T‖ ≈ 0.5*||M|| olurdu; R9'da ‖T‖ = eta*|A|^p*sqrt(24):
    assert torch.allclose(bank.ego_trace, torch.full((4, 6), 1000.0),
                          atol=1e-6)


# --- (c) injection linearity --------------------------------------------------

def test_effective_memory_linearity() -> None:
    bank = _tiny_bank(ego_enabled=True, ego_alpha=0.7)
    M = bank.memory.detach().clone()
    T = torch.randn(4, 6)
    bank.ego_trace.copy_(T)
    # M_eff = M + alpha*T (tam eşitlik)
    assert torch.equal(bank.effective_memory(), M + 0.7 * T)
    # Doğrusallık: T'yi c ile ölçekle → enjeksiyon da c ile ölçeklenir
    c = 3.0
    bank.ego_trace.copy_(c * T)
    eff_c = bank.effective_memory() - M
    assert torch.allclose(eff_c, c * (M + 0.7 * T - M), atol=1e-12)
    # Gradyan yalnız M üzerinden akar; T'ye akmez
    assert bank.memory.requires_grad
    assert not bank.ego_trace.requires_grad


def test_read_uses_effective_memory() -> None:
    """ego açıkken read() çıktısı, T=0 iken M-only sonuçtan farklıdır."""
    torch.manual_seed(0)
    bank_on = _tiny_bank(ego_enabled=True)
    bank_off = _tiny_bank(ego_enabled=False)
    bank_off.load_state_dict(bank_on.state_dict())
    query = torch.randn(3, 6)
    out_t0 = bank_on.read(query)
    bank_on.ego_trace.copy_(torch.randn(4, 6))
    out_t1 = bank_on.read(query)
    assert not torch.allclose(out_t0, out_t1)  # enjeksiyon çıktıyı değiştirir
    out_ref = bank_off.read(query)
    assert torch.allclose(out_t0, out_ref)  # T=0 → baseline ile aynı


# --- (d) buffer absent from state_dict ---------------------------------------

def test_ego_trace_absent_from_state_dict() -> None:
    bank = _tiny_bank(ego_enabled=True)
    assert "ego_trace" not in bank.state_dict()
    assert "ego_trace" in dict(bank.named_buffers())  # buffer olarak var
    model = MemoryContextModel(vocab_size=50, d_model=8, d_sentence=6,
                               max_tokens=4, num_chunks=2, num_memory=4,
                               dropout=0.0, ego_enabled=True)
    assert not any("ego_trace" in k for k in model.state_dict())


def test_state_dict_keys_identical_ego_on_off() -> None:
    """§3.1: ego bayrakları state_dict anahtar adlarını değiştirmez."""
    torch.manual_seed(1)
    off = MemoryBank(num_memory=4, dim=6)
    torch.manual_seed(1)
    on = MemoryBank(num_memory=4, dim=6, ego_enabled=True)
    assert set(off.state_dict().keys()) == set(on.state_dict().keys())
    # EGO kapalı modelin state_dict'i EGO açık modele strict yüklenabilir
    on.load_state_dict(off.state_dict())


# --- (e) flag-off identity ----------------------------------------------------

def test_effective_memory_is_parameter_when_disabled() -> None:
    bank = _tiny_bank(ego_enabled=False)
    bank.ego_trace.copy_(torch.randn(4, 6))  # T kanlı olsun ama yok sayılsın
    assert bank.effective_memory() is bank.memory  # AYNI nesne → bit-identical
    q = torch.randn(2, 6)
    out_dirty = bank.read(q)
    bank.ego_trace.zero_()
    out_clean = bank.read(q)
    assert torch.equal(out_dirty, out_clean)  # T içeriği ego kapalıyken etkisiz


def test_default_model_equals_explicit_baseline() -> None:
    """Varsayılan argümanlar = açık baseline: aynı seed → aynı ckpt + çıktı."""
    torch.manual_seed(7)
    base = MemoryContextModel(vocab_size=60, d_model=8, d_sentence=6,
                              max_tokens=4, num_chunks=2, num_memory=4,
                              dropout=0.0)
    torch.manual_seed(7)
    expl = MemoryContextModel(vocab_size=60, d_model=8, d_sentence=6,
                              max_tokens=4, num_chunks=2, num_memory=4,
                              dropout=0.0, ego_enabled=False, ego_alpha=2.0,
                              ego_eta=0.5, ego_p=2.5, ego_threshold=0.9,
                              ego_decay=0.5)
    base.eval(); expl.eval()
    assert set(base.state_dict()) == set(expl.state_dict())
    for (n1, p1), (n2, p2) in zip(base.state_dict().items(), expl.state_dict().items()):
        assert n1 == n2 and torch.equal(p1, p2)
    x = torch.randint(0, 60, (2, 2, 4))
    m = torch.ones(2, 2, 4, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(base(x, m), expl(x, m))


def test_write_activation_accumulation() -> None:
    """write() ego yolunda A = mean_b(gate ⊗ new_values) biriktirir."""
    bank = _tiny_bank(ego_enabled=True)
    torch.manual_seed(2)
    cs = torch.randn(3, 6)  # B=3
    bank.reset_pending_activation()
    mem = torch.zeros(3, 4, 6)
    bank.write(cs, mem)
    with torch.no_grad():
        gate = torch.sigmoid(bank.write_gate(cs))
        nv = bank.write_update(cs)
        expected = (gate.unsqueeze(-1) * nv.unsqueeze(1)).mean(0)
    assert bank._activation_chunks == 1
    assert torch.allclose(bank.pending_activation, expected, atol=1e-12)
    taken = bank.take_pending_activation()
    assert torch.allclose(taken, expected, atol=1e-12)
    assert bank.pending_activation is None and bank._activation_chunks == 0
    # ego kapalıyken write() biriktirmez
    bank_off = _tiny_bank(ego_enabled=False)
    bank_off.write(cs, mem)
    assert bank_off.pending_activation is None


# --- train_epoch ego smoke (uçtan uca, 1 batch) --------------------------------

def test_train_epoch_ego_smoke_first_gate_closed() -> None:
    """İlk batch'te ε=0 (baseline kuruluyor) → T sıfır kalır; hata yok."""
    torch.manual_seed(3)
    model = MemoryContextModel(vocab_size=60, d_model=8, d_sentence=6,
                               max_tokens=4, num_chunks=2, num_memory=4,
                               dropout=0.0, ego_enabled=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = torch.nn.CrossEntropyLoss()
    chunks = torch.randint(0, 60, (2, 2, 4))
    masks = torch.ones(2, 2, 4, dtype=torch.bool)
    loader = [(chunks, masks)]
    sig = EgoErrorSignal()
    train_epoch(model, loader, opt, crit, torch.device("cpu"),
                grad_clip=1.0, ego_signal=sig, ego_threshold=0.5)
    assert torch.count_nonzero(model.memory.ego_trace) == 0  # ε=0 → geçit kapalı
    # Baseline yol (ego_signal=None): trace hiç dokunulmaz, çalışma devam eder
    train_epoch(model, loader, opt, crit, torch.device("cpu"), grad_clip=1.0)
    assert torch.count_nonzero(model.memory.ego_trace) == 0
