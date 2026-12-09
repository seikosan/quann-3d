"""hybridgate — CloudLM + entropi kapısı + eğitimsiz indeks (R11 hibrit kol).

Hipotez: R10 s42 combined+cap CloudLM emin olmadığında (yüksek entropi)
eğitimsiz indeks-retrieval dağılımı görece daha iyidir. Kapı:
H(p_cloud) > τ ise p = (1−λ)·p_cloud + λ·p_index, değilse p = p_cloud.

CPU-ONLY: MPS'te R10 kuyruğu koşar; bu paket hiçbir torch çağrısında
device='mps' KULLANMAZ (bkz. common.DEVICE ve README.md).

Dondurulmuş kaynaklar SADECE import edilir (değiştirilmez):
  - cloudlm/model.py + cloudlm/model_memory.py (state_dict anahtarları sabit)
  - genmetrics/metrics.py (ölçüm tanımı tek kaynak — import, kopya değil)
indexscale/jump.py + indexscale/common.py mekanizma REFERANSIDIR:
import edilmez, gate.py içinde BPE-vocab uzayına adapte edilir.
"""
