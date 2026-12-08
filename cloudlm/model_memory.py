"""
CloudLMWithMemory — CloudLM + R9 MemoryBank/ego-trace birleşimi (R10)
======================================================================
CloudLM'in (``cloudlm/model.py``) davranışı DEĞİŞTİRİLMEDEN korunarak,
``word_head``/``point_head`` öncesi bulut durumuna bellek-okuma enjeksiyonu
ekler:

    points = to_nd(x)
    cloud_state = cloud(points, mask)                       # (B, d_cloud)
    memory      = memory_bank.effective_memory() → (B, num_memory, d_cloud) tohum
    memory_read = memory_bank.read(query=cloud_state)       # (B, d_cloud)
    cloud_state = cloud_state + mem_inject(memory_read)     # mem_inject ZERO-INIT
    logits, next_point = word_head(cloud_state), point_head(cloud_state)

Garantiler (test: ``cloudlm/tests/test_model_memory.py``):
- ``mem_inject`` zero-init → init anında logits/next_point/points baseline
  CloudLM ile BIT-IDENTICAL (cloud_state + 0 = cloud_state).
- state_dict: yalnız YENİ adlar eklenir (``memory_bank.*``, ``mem_inject.*``);
  mevcut CloudLM ana adları (embedding/pos_enc/encoder/norm/to_nd/cloud/
  word_head/point_head) değişmez (§3.1).
- ``ego_trace`` persistent=False buffer → state_dict DIŞI; checkpoint'e
  ayrı ``ego_trace`` payload anahtarı olarak yazılır/okunur (R9 deseni).

Ego döngüsü (eğitim tarafı, ``training/train_wiki.py``): ε SADECE word-CE
bileşeninden hesaplanır; gate = ego_gate(ε, threshold); optimizer.step()
SONRASI no_grad içinde take_pending_activation + apply_trace_update.
"""

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from contextcloud.memory_bank import MemoryBank
from cloudlm.model import CloudLM


class CloudLMWithMemory(CloudLM):
    """CloudLM + açık bellek bankası (MemoryBank) + zero-init enjeksiyon.

    Ek state_dict anahtarları YALNIZCA ``memory_bank.*`` ve ``mem_inject.*``
    (§3.1: mevcut ana adlar sabit, yalnız yeni anahtar eklenir).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        d_cloud: int = 512,
        d_cloud_dim: int = 16,
        n_layers: int = 8,
        nhead: Optional[int] = None,
        max_pos_len: int = 2048,
        hidden: int = 256,
        proj_hidden: Optional[int] = None,
        point_hidden: int = 128,
        pool: str = "max",
        cloud_attn: bool = False,
        cloud_attn_heads: int = 8,
        attn_scale_init: float = 1.0,
        num_memory: int = 32,
        ego_enabled: bool = False,
        ego_alpha: float = 1.0,
        ego_eta: float = 0.05,
        ego_p: float = 2.0,
        ego_threshold: float = 0.5,
        ego_decay: Optional[float] = None,
        ego_trace_cap: Optional[float] = None,
    ) -> None:
        """CloudLM argümanları birebir aynı; eklenenler:

        num_memory:   bellek slotu sayısı (R10 kollarında 32)
        ego_enabled:  R9 EGO yolları (kapalıyken baseline bit-identical)
        ego_alpha/eta/p/threshold/decay: MemoryBank ego parametreleri (R9 vars.)
        ego_trace_cap: T büyüklüğü sınırı ρ (‖T‖ ≤ ρ·‖M‖); None = R9 davranışı
        """
        super().__init__(
            vocab_size,
            d_model=d_model,
            d_cloud=d_cloud,
            d_cloud_dim=d_cloud_dim,
            n_layers=n_layers,
            nhead=nhead,
            max_pos_len=max_pos_len,
            hidden=hidden,
            proj_hidden=proj_hidden,
            point_hidden=point_hidden,
            pool=pool,
            cloud_attn=cloud_attn,
            cloud_attn_heads=cloud_attn_heads,
            attn_scale_init=attn_scale_init,
        )
        # Bellek bankası: dim = d_cloud (bulut durumu ile aynı uzay).
        self.memory_bank = MemoryBank(
            num_memory=num_memory,
            dim=d_cloud,
            ego_enabled=ego_enabled,
            ego_alpha=ego_alpha,
            ego_eta=ego_eta,
            ego_p=ego_p,
            ego_threshold=ego_threshold,
            ego_decay=ego_decay,
            ego_trace_cap=ego_trace_cap,
        )
        # Zero-init enjeksiyon: init anında mem_inject(memory_read) ≡ 0 →
        # cloud_state değişmez → ilk forward baseline CloudLM ile bit-identical.
        self.mem_inject = nn.Linear(d_cloud, d_cloud)
        nn.init.zeros_(self.mem_inject.weight)
        nn.init.zeros_(self.mem_inject.bias)

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """CloudLM.forward ile aynı yol + bellek enjeksiyonu.

        Çıktılar (değişmez): word_logits (B, vocab), next_point (B, D),
        points (B, T, D). Tek "chunk" deseni: write() sonucu atılır, yalnız
        ego pending aktivasyon birikimi için çağrılır (MemoryContextModel
        deseni: read → birleştir → write).

        NOT: write() yalnız ``self.training`` iken çağrılır. Eval'de write
        sonucu zaten atıldığı için çıktılar etkilenmez; birikim çağrısı
        eval batch'lerinin pending aktivasyona sızmasını önler.
        """
        # --- CloudLM.forward'un birebir taklidi (anahtar yol) ----------------
        x = self.embedding(tokens) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_enc(x)
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0)
        x = self.encoder(x, src_key_padding_mask=~mask if mask is not None else None)
        x = self.norm(x)
        points = self.to_nd(x)
        cloud_state = self.cloud(points, mask)

        # --- R10 bellek enjeksiyonu ------------------------------------------
        B = tokens.size(0)
        # Başlangıç tohumlaması M_eff üzerinden (R9 deseni); ego kapalıyken
        # effective_memory() parametrenin Kendisidir → bit-identical.
        memory = self.memory_bank.effective_memory().unsqueeze(0).expand(B, -1, -1).clone()
        memory_read = self.memory_bank.read(cloud_state)  # (B, d_cloud)
        cloud_state = cloud_state + self.mem_inject(memory_read)  # zero-init → +0
        if self.training:
            # Tek chunk: sonuç atılır; ego_enabled ise write() pending
            # aktivasyon biriktirir (A = mean_b(gate ⊗ new_values), SEMANTİK
            # korunur — MemoryBank.write iç birikimi).
            _ = self.memory_bank.write(cloud_state, memory)

        return self.word_head(cloud_state), self.point_head(cloud_state), points


# --- Ego checkpoint yardımcıları (R9 deseni: train_memory_context :616-622,
# --- :639-641) — payload'a AYRI ``ego_trace`` anahtarı; §3.1 gereği mevcut
# --- anahtar adları değişmez, yalnız yeni anahtar eklenir. -------------------


def save_ego_trace(payload: Dict[str, Any], model: CloudLMWithMemory) -> Dict[str, Any]:
    """Ego açıksa checkpoint payload'ına ``ego_trace`` anahtarı ekle ve döndür.

    ego kapalıyken payload unchanged döner → baseline ckpt yapısı aynı kalır.
    """
    if model.memory_bank.ego_enabled:
        payload["ego_trace"] = model.memory_bank.ego_trace.detach().cpu().clone()
    return payload


def load_ego_trace(payload: Dict[str, Any], model: CloudLMWithMemory) -> bool:
    """Payload'daki ``ego_trace``'i modele geri yükle (final test öncesi).

    Anahtar yoksa (baseline ckpt veya ego kapalı run) hiçbir şey yapmaz ve
    False döner. Gerçek donanım cihazına kopyalama ``copy_`` ile yapılır.
    """
    if "ego_trace" in payload:
        model.memory_bank.ego_trace.copy_(payload["ego_trace"])
        return True
    return False
