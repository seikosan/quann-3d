"""R9 EGO off-gradient trace belleği — saf mekanizma modülü (nötr).

Bu modül ``train_memory_context.py``'den taşınmış mekanik çekirdeği taşır:
``ego_gate``, ``EgoErrorSignal`` ve ``MemoryBank``. Bilinçli olarak:

- dataset / task_utils import YOK (saf mekanizma; bağımsız test edilebilir),
- ``logging.basicConfig`` yan etkisi YOK (kütüphane modülü gibi davranır),
- davranış taşınmadan ÖNCEKİ ile bit-identical (kod bloğu aynen kopyalandı).

``train_memory_context.py`` bu modülden import eder ve geriye uyumluluk
için aynı adları paket seviyesinde yeniden dışa aktarır; mevcut testler
(``contextcloud/tests/test_ego_trace.py``) ``train_memory_context``'den
import etmeye devam eder.

Tasarım özeti (R9): öğrenilmiş slot matrisi M'ye off-gradient, hata-geçitli,
aktivasyon-ağırlıklı bir iz belleği T additif enjekte edilir
(M_eff = M + alpha*T). T, M ile aynı şekildedir (num_memory, dim) ve
``persistent=False`` buffer'dır → state_dict'e GİRMEZ (§3.1 dondurulmuş
anahtar adları korunur).
"""

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def ego_gate(epsilon: float, threshold: float) -> float:
    """Ayrık EGO hata-geçidi S(ε): ε > eşik ise 1.0, değilse 0.0.

    Eşık sınırı katı (strict) ``>`` ile değerlendirilir: ε == eşik iken
    geçit KAPALI (0.0) kalır.
    """
    return 1.0 if epsilon > threshold else 0.0


class EgoErrorSignal:
    """Running-baz normalize batch-loss hata sinyali ε_t (skaler EMA, gradsız).

    Gerekçe (EMA neden, pencere-min değil): eğitim boyunca loss seviyesi
    sürüklenerek düşer. Mutlak loss'u sabit eşikle kıyaslamak yerine running
    baseline kullanılır: ε, o batch'in running ortalamanın KAÇ katı ölçek
    kadar üzerinde olduğunu ölçer; böylece geçit eğitim fazlarına göre
    kendiliğinden kalibre olur. EMA ayrıca O(1) bellek tutar ve tek bir
    şanssız düşük-loss batch'ine karşı pencere-min'e göre daha stabildir.

    Formül: ε = clip((loss_t − ema_mean) / ema_scale, 0, 1).
    ema_mean: loss'un EMA'sı; ema_scale: |loss − ema_mean| sapmalarının EMA'sı.
    Ölçek tabanı (floor) sıfıra bölünmeyi önler. Güncel loss önce ε'ya
    sokulur, SONRA baseline'a katlanır: skor, güncellenmiş tabana değil
    mevcut tabana göre hesaplanır.
    """

    def __init__(self, momentum: float = 0.1, scale_floor: float = 1e-8) -> None:
        """Momentum ∈ (0,1] EMA katsayısı; scale_floor bölünme tabanı."""
        if not 0.0 < momentum <= 1.0:
            raise ValueError(f"momentum must be in (0, 1], got {momentum}")
        self.momentum = momentum
        self.scale_floor = scale_floor
        self.ema_mean: Optional[float] = None
        self.ema_scale: float = 1.0

    def update(self, loss_value: float) -> float:
        """Bu batch'in ε'sını döndür ve loss'u running baseline'a katla.

        İlk çağrıda baseline yok → ε=0 döner (geçit kapalı), baseline
        kurulur. Sonraki çağrılarda ε ∈ [0, 1].
        """
        if self.ema_mean is None:
            self.ema_mean = loss_value
            return 0.0
        deviation = loss_value - self.ema_mean
        scale = max(self.ema_scale, self.scale_floor)
        epsilon = min(max(deviation / scale, 0.0), 1.0)
        self.ema_mean += self.momentum * (loss_value - self.ema_mean)
        self.ema_scale += self.momentum * (abs(deviation) - self.ema_scale)
        return epsilon


class MemoryBank(nn.Module):
    """Explicit memory bank for long-range dependency.

    R9 EGO varyantı (opsiyonel, varsayılan KAPALI): öğrenilmiş slot matrisi
    M'ye off-gradient, hata-geçitli, aktivasyon-ağırlıklı bir iz belleği
    T additif enjekte edilir (M_eff = M + alpha*T). T, M ile aynı şekildedir
    (num_memory, dim) ve ``persistent=False`` buffer'dır → state_dict'e
    GİRMEZ (§3.1 dondurulmuş anahtar adları korunur). T yalnızca
    apply_trace_update() ile, optimizer.step() SONRASI, no_grad içinde
    güncellenir; gradyan asla T'ye akmaz. ego_enabled=False iken tüm EGO
    yolları atlanır ve effective_memory() parametrenin kendisini döndürür
    → baseline bit-seviyesinde birebir korunur.
    """

    def __init__(
        self,
        num_memory: int = 64,
        dim: int = 256,
        ego_enabled: bool = False,
        ego_alpha: float = 1.0,
        ego_eta: float = 0.05,
        ego_p: float = 2.0,
        ego_threshold: float = 0.5,
        ego_decay: Optional[float] = None,
        ego_trace_cap: Optional[float] = None,
    ) -> None:
        super().__init__()
        # Learnable memory slots
        self.memory = nn.Parameter(torch.randn(num_memory, dim) * 0.02)
        self.num_memory = num_memory
        self.dim = dim

        # Read: query → memory attention
        self.read_q = nn.Linear(dim, dim)
        self.read_k = nn.Linear(dim, dim)
        self.read_v = nn.Linear(dim, dim)

        # Write: chunk state → memory update
        self.write_gate = nn.Linear(dim, num_memory)
        self.write_update = nn.Linear(dim, dim)

        # --- R9 EGO off-gradient trace config + buffer -----------------------
        self.ego_enabled = ego_enabled
        self.ego_alpha = ego_alpha
        self.ego_eta = ego_eta
        self.ego_p = ego_p
        self.ego_threshold = ego_threshold
        self.ego_decay = ego_decay
        # R10 teşhis düzeltmesi: T büyüklüğü üst sınırı (ρ). apply_trace_update
        # sonunda ||T|| > ρ·||M|| ise T yeniden ölçeklenir → M_eff = M + αT
        # enjekte her zaman M'nin sınırlı bir pertürbasyonu olarak kalır.
        # None = sınır yok (R9 davranışı; geriye uyumlu).
        if ego_trace_cap is not None and ego_trace_cap <= 0.0:
            raise ValueError(f"ego_trace_cap must be > 0 or None, got {ego_trace_cap}")
        self.ego_trace_cap = ego_trace_cap
        # İz tamponu T: slot matrisiyle aynı şekil; persistent=False →
        # state_dict dışı, checkpoint anahtar adları değişmez (§3.1).
        self.register_buffer("ego_trace", torch.zeros(num_memory, dim), persistent=False)
        # Eğitim döngüsü için ara durum: bu epoch/batch boyunca biriken
        # yazma aktivasyonu (NC chunk'ın toplamı). Her batch başında
        # reset'lenir; optimizer.step() sonrası take_pending_activation()
        # ile chunk-ortalaması alınır. Buffer değil → optimizer'da yok.
        self.pending_activation: Optional[torch.Tensor] = None
        self._activation_chunks: int = 0

    def read(self, query: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Read from memory using query vector.

        EGO enjeksiyonu: okuma, M_eff = M + alpha*T üzerinden yapılır.
        ego kapalıyken effective_memory() parametrenin Kendisini döndürür
        (aynı nesne) → baseline bit-identical.

        ``memory`` (çalışan bellek, (B, NumMemory, Dim)) eğitim döngüsünden
        geçirilir: write() çalışan belleği chunk chunk günceller; read bu
        güncellemeyi GÖRMELİ ki write_gate/write_update gradyan alsın.
        Düzeltme (denetim K6): önceden read her zaman statik slot matrisini
        okuyor, write()'ın döndürdüğü çalışan bellek hiçbir okumaya girmiyordu
        → yazma yolu gradyansız (ölü mekanizma). ``None`` verilirse (eski
        çağrı deseni / testler) statik M_eff okunur → davranış değişmez.
        """
        memory_eff = self.effective_memory() if memory is None else memory
        # Compute attention over memory slots
        q = self.read_q(query)  # (B, Dim)
        if memory_eff.dim() == 2:
            # Statik slot matrisi (NumMemory, Dim) — orijinal yol
            k = self.read_k(memory_eff)  # (NumMemory, Dim)
            v = self.read_v(memory_eff)  # (NumMemory, Dim)

            # Attention scores
            scores = q @ k.T  # (B, NumMemory)
            attn = torch.softmax(scores, dim=-1)

            # Read weighted memory
            return attn @ v  # (B, Dim)

        # Çalışan bellek (B, NumMemory, Dim) — örnek-başı batched attention
        k = self.read_k(memory_eff).transpose(-1, -2)  # (B, Dim, NumMemory)
        v = self.read_v(memory_eff)  # (B, NumMemory, Dim)

        scores = (q.unsqueeze(1) @ k).squeeze(1)  # (B, NumMemory)
        attn = torch.softmax(scores, dim=-1)  # (B, NumMemory)

        # Read weighted memory
        return (attn.unsqueeze(1) @ v).squeeze(1)  # (B, Dim)

    def write(self, chunk_state, memory):
        """Write chunk state to memory."""
        # Compute write gate (which memory slots to update)
        gate = torch.sigmoid(self.write_gate(chunk_state))  # (B, NumMemory)

        # Compute new memory values
        new_values = self.write_update(chunk_state)  # (B, Dim)

        # EGO: bu chunk'ın yazma aktivasyonunu biriktir (off-gradient;
        # gate/new_values zaten hesaplandı → yeniden hesap yok).
        if self.ego_enabled:
            self._accumulate_activation(self._mean_activation(gate.detach(), new_values.detach()))

        # Update memory: memory = (1 - gate) * memory + gate * new_values
        # Expand for batch
        gate_exp = gate.unsqueeze(-1)  # (B, NumMemory, 1)
        new_values_exp = new_values.unsqueeze(1)  # (B, 1, Dim)

        updated_memory = (1 - gate_exp) * memory + gate_exp * new_values_exp

        return updated_memory

    # --- R9 EGO off-gradient trace methods ----------------------------------

    def effective_memory(self) -> torch.Tensor:
        """Enjekte edilmiş bellek M_eff = M + ego_alpha * T döndür.

        ego_enabled=False iken EGO yolu yoktur: parametrenin kendisi
        (aynı nesne) döndürülür → bundan sonraki tüm işlemler baseline ile
        bit-identical olur. Gradyan yalnız M üzerinden akar; T bir buffer'dır
        (requires_grad=False), optimizer'da değildir → enjeksiyon
        off-gradient kanaldır.
        """
        if not self.ego_enabled:
            return self.memory
        return self.memory + self.ego_alpha * self.ego_trace

    @staticmethod
    def _mean_activation(gate: torch.Tensor, new_values: torch.Tensor) -> torch.Tensor:
        """A = mean_b( gate[b] ⊗ new_values[b] ) → (num_memory, dim)."""
        return (gate.unsqueeze(-1) * new_values.unsqueeze(1)).mean(dim=0)

    def compute_write_activation(self, chunk_state: torch.Tensor) -> torch.Tensor:
        """Bu batch'in yazma aktivasyonlarını (num_memory, dim) olarak özetle.

        Tasarım kararı (brief'teki "A = yazma aktivasyonları" için): T, slot
        matrisiyle aynı şekilde (num_memory, dim) olduğundan, yazma
        aktivasyonu da bu şekle indirgenmelidir. write() yolunun iki
        aktivasyonu gate (B, num_memory) ve new_values (B, dim)'dir;
        slot-başına-boyut-başına yazma niyeti bunların dış çarpımıdır.
        write() bunu kendi içinde biriktirir; bu metod bağımsız/yeniden
        hesaplayan sürümdür (test ve teşhis için). Gradyan yok
        (no_grad + detach): T off-gradient'tir.
        """
        with torch.no_grad():
            gate = torch.sigmoid(self.write_gate(chunk_state.detach()))  # (B, NumMemory)
            new_values = self.write_update(chunk_state.detach())  # (B, Dim)
            return self._mean_activation(gate, new_values)

    def _accumulate_activation(self, activation: torch.Tensor) -> None:
        """Chunk'ın aktivasyonunu biriktir (write() ego yolundan çağrılır)."""
        if self.pending_activation is None:
            self.pending_activation = activation
        else:
            self.pending_activation = self.pending_activation + activation
        self._activation_chunks += 1

    def reset_pending_activation(self) -> None:
        """Batch başında birikimi sıfırla (ego kapalıyken çağrılmaz)."""
        self.pending_activation = None
        self._activation_chunks = 0

    def take_pending_activation(self) -> Optional[torch.Tensor]:
        """Biriken aktivasyonu chunk-ortalaması olarak döndür ve sıfırla.

        Eğitim döngüsü bunu optimizer.step() SONRASI, apply_trace_update()'e
        girdi olarak kullanır. Birikim yoksa None döner.
        """
        if self.pending_activation is None or self._activation_chunks == 0:
            return None
        activation = self.pending_activation / self._activation_chunks
        self.reset_pending_activation()
        return activation

    def apply_trace_update(
        self, activation: torch.Tensor, gate_value: float
    ) -> None:
        """T'yi optimizer.step() SONRASI, no_grad içinde yerinde güncelle.

        ΔT = ego_eta * S(ε) * sign(A) * |A|^ego_p  (S(ε) ∈ {0,1} ayrık geçit)
        ego_decay verilmişse her adımda önce T *= ego_decay (sönüm), sonra
        geçit açıksa additif enjeksiyon eklenir. Tüm işlemler standart
        tensor op'ları → MPS uyumlu (CPU-only op yok).

        R10 teşhis düzeltmesi (ego_trace_cap): ΔT formülü DEĞİŞMEZ; güncelleme
        SONRASI ||T|| > ego_trace_cap * ||M|| ise T, capnorm'a yeniden
        ölçeklenir. Gerekçe: decay'siz birikimde T sınırsız büyür (20K/5ep
        replikasyonda |T|max 0→494, logs/run_r10_ego_diag.log) ve 200K/50ep'de
        forward overflow → NaN (logs/run_r10_combined_s42.log:33843). Cap ile
        M_eff = M + αT enjeksiyonu her zaman M'nin sınırlı pertürbasyonu
        olarak kalır (‖M_eff‖ ≤ (1+α·ρ)·‖M‖) → aktivasyon-geri-besleme
        döngüsü matematiksel olarak sınırlı. cap=None → R9 davranışı aynen.
        """
        with torch.no_grad():
            if self.ego_decay is not None:
                self.ego_trace.mul_(self.ego_decay)
            if gate_value > 0.0:
                delta = (
                    self.ego_eta
                    * gate_value
                    * torch.sign(activation)
                    * activation.abs().pow(self.ego_p)
                )
                self.ego_trace.add_(delta)
            if self.ego_trace_cap is not None:
                cap_norm = self.ego_trace_cap * self.memory.norm()
                t_norm = self.ego_trace.norm()
                if t_norm > cap_norm:
                    self.ego_trace.mul_(cap_norm / t_norm)
