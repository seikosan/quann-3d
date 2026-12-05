#!/usr/bin/env python3
"""
Train ContextCloudLM with Memory Network for long texts.

Key Idea:
- Explicit memory bank that stores information across chunks
- Read operation: retrieve relevant info from memory
- Write operation: update memory with new chunk info
- Allows long-range dependency learning through memory

Architecture:
  Chunk 1 → Read Memory → Encode → Write Memory → Chunk 2 → ...
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from contextcloud.dataset import ChunkedVocabDataset, collate_chunks
from contextcloud.task_utils import shift_target_3d, split_sentences

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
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
        # İz tamponu T: slot matrisiyle aynı şekil; persistent=False →
        # state_dict dışı, checkpoint anahtar adları değişmez (§3.1).
        self.register_buffer("ego_trace", torch.zeros(num_memory, dim), persistent=False)
        # Eğitim döngüsü için ara durum: bu epoch/batch boyunca biriken
        # yazma aktivasyonu (NC chunk'ın toplamı). Her batch başında
        # reset'lenir; optimizer.step() sonrası take_pending_activation()
        # ile chunk-ortalaması alınır. Buffer değil → optimizer'da yok.
        self.pending_activation: Optional[torch.Tensor] = None
        self._activation_chunks: int = 0
    
    def read(self, query: torch.Tensor) -> torch.Tensor:
        """Read from memory using query vector."""
        # EGO enjeksiyonu: okuma, M_eff = M + alpha*T üzerinden yapılır.
        # ego kapalıyken effective_memory() parametrenin Kendisini döndürür
        # (aynı nesne) → baseline bit-identical.
        memory_eff = self.effective_memory()
        # Compute attention over memory slots
        q = self.read_q(query)  # (B, Dim)
        k = self.read_k(memory_eff)  # (NumMemory, Dim)
        v = self.read_v(memory_eff)  # (NumMemory, Dim)
        
        # Attention scores
        scores = q @ k.T  # (B, NumMemory)
        attn = torch.softmax(scores, dim=-1)
        
        # Read weighted memory
        memory_read = attn @ v  # (B, Dim)
        return memory_read
    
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


class SimpleCloudEncoder(nn.Module):
    """Simple chunk encoder (standalone) with moderate regularization."""
    
    def __init__(self, vocab_size, d_model=128, d_cloud=256, max_tokens=256,
                 nhead=4, n_layers=2, dropout=0.2,
                 masked_pool: bool = False, unshared_encoder: bool = False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = nn.Parameter(torch.zeros(1, max_tokens, d_model))
        # R6 katkı bayrakları: varsayılanlar MEVCUT davranışı birebir korur.
        # masked_pool=False → padding'li ortalama (R5 davranışı)
        # unshared_encoder=False → tek instance n_layers kez paylaşılan stack (R5)
        self.masked_pool = masked_pool

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*2,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model*2, dropout=dropout, batch_first=True
        )
        if unshared_encoder:
            # Bağımsız katmanlar; state_dict ana adları aynı kalır (§3.1):
            # encoder_stack.0.* / encoder_stack.1.* (paylaşımlıda aynı tensörün iki yolu)
            self.encoder_stack = nn.Sequential(*[
                nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dim_feedforward=d_model*2,
                    dropout=dropout, batch_first=True
                )
                for _ in range(n_layers)
            ])
        else:
            self.encoder_stack = nn.Sequential(*[encoder_layer for _ in range(n_layers)])
        
        self.cloud_proj = nn.Sequential(
            nn.Linear(d_model, d_cloud),
            nn.Dropout(dropout)
        )
    
    def forward(self, tokens, mask=None):
        x = self.embedding(tokens)
        x = x + self.pos_enc[:, :tokens.size(1), :]
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0)
        x = self.encoder_stack(x)
        h = self.cloud_proj(x)
        if mask is not None and self.masked_pool:
            # Yalnız geçerli tokenlar üzerinde ortalama (padding payı yok)
            m = mask.unsqueeze(-1).to(h.dtype)
            cloud_state = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            cloud_state = h.mean(dim=1)  # (B, Dim)
        return cloud_state


class MemoryContextModel(nn.Module):
    """
    Context model with Memory Network + Model Küçültme.
    Processes chunks sequentially, reading/writing to memory.
    """
    
    def __init__(self, vocab_size, d_model=128, d_sentence=256, max_tokens=256,
                 num_chunks=4, num_memory=64, dropout=0.2,
                 masked_pool: bool = False, unshared_encoder: bool = False,
                 ego_enabled: bool = False, ego_alpha: float = 1.0,
                 ego_eta: float = 0.05, ego_p: float = 2.0,
                 ego_threshold: float = 0.5,
                 ego_decay: Optional[float] = None):
        super().__init__()
        self.num_chunks = num_chunks
        
        # Chunk encoder
        self.chunk_encoder = SimpleCloudEncoder(
            vocab_size, d_model=d_model, d_cloud=d_sentence, max_tokens=max_tokens,
            dropout=dropout, masked_pool=masked_pool, unshared_encoder=unshared_encoder
        )
        
        # Memory bank (ego parametreleri varsayılan kapalı → baseline bit-identical)
        self.memory = MemoryBank(
            num_memory=num_memory, dim=d_sentence,
            ego_enabled=ego_enabled, ego_alpha=ego_alpha, ego_eta=ego_eta,
            ego_p=ego_p, ego_threshold=ego_threshold, ego_decay=ego_decay,
        )
        
        # Final prediction head with dropout
        self.final_head = nn.Sequential(
            nn.Linear(d_sentence * 2, d_sentence),  # chunk_state + memory_read
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(d_sentence, vocab_size)
        )
    
    def forward(self, chunk_tokens, chunk_masks):
        """
        Process chunks sequentially with memory.
        
        Args:
            chunk_tokens: (B, NumChunks, MaxTokens)
            chunk_masks: (B, NumChunks, MaxTokens)
        
        Returns:
            logits: (B, Vocab)
        """
        B, NC, MT = chunk_tokens.shape
        
        # Initialize memory (clone for each batch)
        # EGO enjeksiyonu: başlangıç tohumlaması da M_eff üzerinden; ego
        # kapalıyken effective_memory() parametrenin Kendisidir → bit-identical.
        memory = self.memory.effective_memory().unsqueeze(0).expand(B, -1, -1).clone()
        
        final_states = []
        
        for c in range(NC):
            chunk = chunk_tokens[:, c, :]  # (B, MaxTokens)
            mask = chunk_masks[:, c, :]
            
            # Encode chunk
            chunk_state = self.chunk_encoder(chunk, mask)  # (B, Dim)
            
            # Read from memory
            memory_read = self.memory.read(chunk_state)  # (B, Dim)
            
            # Combine chunk state and memory read
            combined = torch.cat([chunk_state, memory_read], dim=-1)  # (B, 2*Dim)
            final_states.append(combined)
            
            # Write to memory
            memory = self.memory.write(chunk_state, memory)  # (B, NumMemory, Dim)
        
        # Use last chunk's combined state for prediction
        final_state = final_states[-1]  # (B, 2*Dim)
        return self.final_head(final_state)


def train_epoch(model, dataloader, optimizer, criterion, device, grad_clip=1.0,
                ego_signal: Optional[EgoErrorSignal] = None,
                ego_threshold: float = 0.5):
    """Bir epoch eğitim.

    ego_signal=None → baseline yol: EGO ile ilgili hiçbir iş yapılır,
    davranış önceki sürümden birebir aynıdır. ego_signal verilirse (R9
    EGO varyantı): normalize batch-loss ε sinyali running-EMA tabanından
    hesaplanır (ayrntı için EgoErrorSignal docstring), geçit S(ε) ile
    çarpılıp T güncellemesi optimizer.step() SONRASI, no_grad içinde
    uygulanır. Gradyan T'ye asla akmaz (buffer + no_grad).
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, (chunks, masks) in enumerate(dataloader):
        chunks = chunks.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        chunks, masks, target = shift_target_3d(chunks, masks)
        ego_on = ego_signal is not None
        if ego_on:
            model.memory.reset_pending_activation()
        logits = model(chunks, masks)

        loss = criterion(logits, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        gate_value = 0.0
        if ego_on:
            epsilon = ego_signal.update(loss.item())
            gate_value = ego_gate(epsilon, ego_threshold)
        optimizer.step()
        if ego_on:
            activation = model.memory.take_pending_activation()
            if activation is not None:
                model.memory.apply_trace_update(activation, gate_value)
        
        total_loss += loss.item()
        num_batches += 1
        
        if batch_idx % 50 == 0:
            logger.info("Batch %d/%d | Loss: %.4f", batch_idx, len(dataloader), loss.item())
    
    return total_loss / num_batches


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for chunks, masks in dataloader:
            chunks = chunks.to(device)
            masks = masks.to(device)
            
            chunks, masks, target = shift_target_3d(chunks, masks)
            logits = model(chunks, masks)

            loss = criterion(logits, target)
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Memory-context eğitimi")
    parser.add_argument("--vocab-size", type=int, default=0,
                        help="Vocab sınırı (0 = sınırsız); stable ile kontrollü kıyas için 10000")
    parser.add_argument("--ckpt-name", default="context_memory_best.pt")
    parser.add_argument("--d-model", type=int, default=64,
                        help="Gömme boyutu; stable boyut kontrolü için 128")
    parser.add_argument("--d-sentence", type=int, default=128,
                        help="Cümle boyutu; stable boyut kontrolü için 256")
    parser.add_argument("--seed", type=int, default=None,
                        help="torch RNG seedi (model init + shuffle); None = tohumlanmamış "
                             "(R5 orijinal davranışıyla birebir)")
    parser.add_argument("--masked-pool", action="store_true",
                        help="Chunk havuzlamada yalnız geçerli tokenların ortalaması "
                             "(varsayılan kapalı = R5 padding'li ortalama davranışı)")
    parser.add_argument("--unshared-encoder", action="store_true",
                        help="encoder_stack katmanları bağımsız ağırlıklı olsun "
                             "(varsayılan kapalı = R5 tek instance paylaşımlı stack)")
    # --- R9 EGO off-gradient trace bayrakları (tümü varsayılan KAPALI/nötr) ---
    parser.add_argument("--ego-trace", action="store_true",
                        help="R9 EGO: öğrenilmiş slotlara off-gradient, hata-geçitli, "
                             "aktivasyon-ağırlıklı iz belleği additif enjekte et "
                             "(M_eff = M + alpha*T); varsayılan kapalı = baseline")
    parser.add_argument("--ego-alpha", type=float, default=1.0,
                        help="EGO enjeksiyon katsayısı alpha (M_eff = M + alpha*T); varsayılan 1.0")
    parser.add_argument("--ego-eta", type=float, default=0.05,
                        help="EGO güncelleme adım büyüklüğü eta; varsayılan 0.05")
    parser.add_argument("--ego-p", type=float, default=2.0,
                        help="EGO aktivasyon üssü p (|A|^p); varsayılan 2.0 "
                             "(patent aralığı 1.5 < p <= 3.0)")
    parser.add_argument("--ego-threshold", type=float, default=0.5,
                        help="EGO hata geçidi eşiği: yalnız ε > eşik iken geçit açılır; "
                             "varsayılan 0.5")
    parser.add_argument("--ego-decay", type=float, default=None,
                        help="EGO iz sönümü lambda (her adımda T *= lambda); "
                             "varsayılan kapalı (sönüm yok)")
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    DATA_FILE = "data/turkish_sentences.txt"
    OUTPUT_DIR = "contextcloud/checkpoints"
    CHUNK_SIZE = 5
    MAX_TOKENS = 256
    NUM_CHUNKS = 4
    NUM_MEMORY = 32  # 64 → 32 (model küçültme)
    BATCH_SIZE = 16
    LEARNING_RATE = 5e-4  # 1e-3 → 5e-4 (daha stabil)
    EPOCHS = 30
    PATIENCE = 5
    DROPOUT = 0.2  # 0.4 → 0.2 (moderate)
    WEIGHT_DECAY = 0.02  # 0.1 → 0.02 (moderate L2)
    GRAD_CLIP = 1.0
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info("Using device: %s", device)
    logger.info("=== MODEL KÜÇÜLTME STRATEJİSİ ===")
    logger.info("Memory: %d, Dropout: %.2f, Weight Decay: %.2f, LR: %.5f", NUM_MEMORY, DROPOUT, WEIGHT_DECAY, LEARNING_RATE)
    logger.info("Torch seed: %s | ckpt: %s | veri bölme seed=42 sabit (AGENTS §4.1)",
                args.seed, args.ckpt_name)
    logger.info("R6 katkı bayrakları: masked_pool=%s unshared_encoder=%s",
                args.masked_pool, args.unshared_encoder)
    if args.ego_trace:
        logger.info("R9 EGO AÇIK: alpha=%.3f eta=%.4f p=%.2f threshold=%.2f decay=%s",
                    args.ego_alpha, args.ego_eta, args.ego_p, args.ego_threshold,
                    args.ego_decay)
    else:
        logger.info("R9 EGO kapalı (baseline)")
    
    if not os.path.exists(DATA_FILE):
        logger.error("Data file not found: %s", DATA_FILE)
        return
    
    # Ayrık 80/10/10 bölme (AGENTS §4.1, seed=42); vocab yalnız train'den
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    train_lines, val_lines, test_lines = split_sentences(lines)
    logger.info("Split: train %d / val %d / test %d (seed=42)",
                len(train_lines), len(val_lines), len(test_lines))

    dataset = ChunkedVocabDataset(train_lines, chunk_size=CHUNK_SIZE, max_tokens=MAX_TOKENS, num_chunks=NUM_CHUNKS,
                                   vocab_size=args.vocab_size or None)
    val_dataset = ChunkedVocabDataset(val_lines, chunk_size=CHUNK_SIZE, max_tokens=MAX_TOKENS, num_chunks=NUM_CHUNKS, vocab=dataset.vocab)
    test_dataset = ChunkedVocabDataset(test_lines, chunk_size=CHUNK_SIZE, max_tokens=MAX_TOKENS, num_chunks=NUM_CHUNKS, vocab=dataset.vocab)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_chunks)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_chunks)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_chunks)
    
    vocab_size = len(dataset.vocab)
    logger.info("Vocab size: %d", vocab_size)
    
    model = MemoryContextModel(
        vocab_size=vocab_size,
        d_model=args.d_model,  # varsayılan 64 (küçültme); kontrollü koşuda 128
        d_sentence=args.d_sentence,  # varsayılan 128 (küçültme); kontrollü koşuda 256
        max_tokens=MAX_TOKENS,
        num_chunks=NUM_CHUNKS,
        num_memory=NUM_MEMORY,
        dropout=DROPOUT,
        masked_pool=args.masked_pool,
        unshared_encoder=args.unshared_encoder,
        ego_enabled=args.ego_trace,
        ego_alpha=args.ego_alpha,
        ego_eta=args.ego_eta,
        ego_p=args.ego_p,
        ego_threshold=args.ego_threshold,
        ego_decay=args.ego_decay,
    )
    model = model.to(device)
    logger.info("Model parameters: %d", sum(p.numel() for p in model.parameters()))
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    # EGO hata sinyali: yalnız varyant koşusunda kurulur; baseline'da None →
    # train_epoch eski yoluyla birebir çalışır.
    ego_signal = EgoErrorSignal() if args.ego_trace else None
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_val_loss = float("inf")
    patience_counter = 0
    
    for epoch in range(1, EPOCHS + 1):
        logger.info("\n=== Epoch %d/%d ===", epoch, EPOCHS)
        
        train_loss = train_epoch(model, dataloader, optimizer, criterion, device, grad_clip=GRAD_CLIP,
                                 ego_signal=ego_signal, ego_threshold=args.ego_threshold)
        val_loss = evaluate(model, val_loader, criterion, device)
        
        logger.info("Epoch %d | Train Loss: %.4f | Val Loss: %.4f", epoch, train_loss, val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            checkpoint_path = os.path.join(OUTPUT_DIR, args.ckpt_name)
            payload = {
                "model_state_dict": model.state_dict(),
                "vocab_size": vocab_size,
                "epoch": epoch,
                "val_loss": val_loss,
                "num_memory": NUM_MEMORY
            }
            if args.ego_trace:
                # T persistent=False → state_dict'te değil; final test öncesi
                # reload'da kaybolmamak için checkpoint payload'ına YENİ anahtar
                # olarak eklenir (§3.1: mevcut anahtar adları değişmez, yalnızca
                # yeni anahtar eklenir). Baseline ckpt yapısı aynı kalır.
                payload["ego_trace"] = model.memory.ego_trace.detach().cpu().clone()
            torch.save(payload, checkpoint_path)
            logger.info("Saved best checkpoint (val_loss=%.4f)", val_loss)
        else:
            patience_counter += 1
            logger.info("Patience: %d/%d", patience_counter, PATIENCE)
        
        if patience_counter >= PATIENCE:
            logger.info("Early stopping triggered")
            break
    
    logger.info("\n=== TRAINING COMPLETE ===")
    logger.info("Best val loss: %.4f", best_val_loss)

    checkpoint_path = os.path.join(OUTPUT_DIR, args.ckpt_name)
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if args.ego_trace and "ego_trace" in ckpt:
            model.memory.ego_trace.copy_(ckpt["ego_trace"].to(device))
            logger.info("EGO trace checkpoint'ten geri yüklendi (final test için)")
    test_loss = evaluate(model, test_loader, criterion, device)
    logger.info("TEST loss (best ckpt, ayrık holdout): %.4f", test_loss)


if __name__ == "__main__":
    main()
