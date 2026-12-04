# prototype_v2 — Geometric Convergence Neural System (v2 patent) prototipi

`patentson/v2/patent_v2.md` spec'inin (DETAILED DESCRIPTION A–E, claim 1/21/25)
birebir mekanizmasının minimal, kendi kendine yeten implementasyonu + SST-2
üzerinde "Prototype Validation" bölümü için GERÇEK enablement sayıları üretmek
için eğitim/değerlendirme pipeline'ı.

## Dosya haritası

| Dosya | İçerik |
|---|---|
| `config.py` | Tüm hiperparametreler (spec referanslı, frozen dataclass) |
| `geometry.py` | Saf geometri fonksiyonları: reader [0099–0113], karar [0112], güven [0187], OOD [0188], geometric query [0195–0204] |
| `model.py` | Encoder 110, Point Projection 112, Evolution Operator 116, Attractor Store 120, tam sistem, geometric loss [0145–0156], softmax baseline |
| `data.py` | SST-2 yükleme, 80/10/10 split (seed 42, AGENTS.md §4.1), word tokenizer, OOD bozulumları |
| `metrics.py` | accuracy, AUROC, ECE |
| `train.py` | Adam backprop + val-accuracy early stopping, log + checkpoint |
| `evaluate.py` | 4 metrik grubu → `results/*.json` |
| `smoke_test.py` | 500 örnek / 1 epoch uçtan uca doğrulama |
| `tests/` | Çekirdek geometri + model + data testleri (sentetik, hızlı) |
| `checkpoints/` | `<run_tag>_best.pt` / `_last.pt` (repo adlandırma kuralı) |
| `results/` | `test_accuracy.json`, `ood_auroc.json`, `ece.json`, `geometric_query.json`, `summary.json` |

## Mimari (tam)

- **Encoder:** eğitilebilir transformer — d_model=128, 2 katman, 4 head,
  d_ff=512, max_len=32, GELU, pre-LN, positional embedding (position-aware
  embodiment [0066]). Vocab: 20K content word + `<pad>`/`<unk>` (word-level,
  BPE yok).
- **Point Projection:** MLP 128→64→16, tanh [0063]. D=16.
- **Evolution Operator:** paylaşımlı (F_1=…=F_T [0092], claim 3), T=5 adım.
  Adım başına: pair geometry [0068–0074] → w_ij = softmax(−‖p_i−p_j‖/τ), τ=1.0
  [0081] → ağırlıklı komşu ortalaması n_i [0084] → Δp_i = MLP([p_i; n_i;
  ‖p_i−n_i‖]) (33→64→16, GELU) [0086] → p_i' = p_i + η·Δp_i, η=0.1 [0089].
- **Attractor Store:** K=2 öğrenilebilir attractor, uniform [−1,1]^D init [0121].
- **Karar:** k* = argmin_k ‖c(P_T) − A_k‖ [0112]. **Güven:** conf = 1 − d_k*/max_k d_k
  [0187]. **OOD:** σ > σ_thr veya d_min > d_thr [0188]; eşikler = val
  kümesinin 95. persantili (spec eşik değerini vermiyor — sapma, bkz. aşağı).
- **Loss:** L = ‖c(P_T)−A_y‖² + 0.1·σ²(P_T) + 0.05·max(0, 1−(d_k'−d_k*))
  [0146–0157]. Standart backprop (Adam, lr=1e-3, wd=0.01, grad clip 1.0).
- **Baseline:** AYNI encoder + mean-pool + Linear(128→2) softmax head,
  cross-entropy, aynı bütçe.

## Çalıştırma (repo kökünden)

```bash
# testler
python3 -m pytest prototype_v2/tests/ -v
# smoke test (500 örnek, 1 epoch, uçtan uca)
python3 prototype_v2/smoke_test.py
# TAM eğitim (experiment agent'ı koşar; ~10 epoch, early stopping patience=3)
python3 prototype_v2/train.py --model geo
python3 prototype_v2/train.py --model baseline
# metrik üretimi (eğitimden sonra)
python3 prototype_v2/evaluate.py --model geo
python3 prototype_v2/evaluate.py --model baseline
```

Log: `logs/run_prototype_v2_sst2.log` (append-only).
Checkpoint: `prototype_v2/checkpoints/prototype_v2_sst2_d16t5k2{,_baseline}/`.

## Spec'ten sapmalar (dokümante)

1. **Encoder:** spec Experiment 1 BERT-base diyor [0285]; görev kısıtı küçük
   eğitilebilir transformer (d_model=128/2L/4H). Claim'ler mimariden bağımsız
   ("context encoder"); prototype bölümü sonra gerçek mimariyle güncellenecek.
2. **Tokenizer:** word-level (BPE yok) — spec'te tokenizer tanımı yok.
3. **OOD skoru:** spec binary flag tanımlar [0188]; AUROC için sürekli uzantı
   `max(σ/σ_thr, d_min/d_thr)` kullanıldı (score>1 ⇔ flag True).
4. **OOD eşikleri:** spec eşik değerini vermiyor; val kümesinin 95. persantili
   seçildi.
5. **δ_conf:** spec [0204] değer vermiyor; 0.05 seçildi (δ_var=0.05 spec
   Experiment 3'ten [0287]).
6. **Position-aware encoder:** [0066]'daki iki embodiment'dan position-aware
   seçildi (SST-2'de söz sırası önemli); evrim operatörü kendisi
   permütasyon-variant (set). Geometric query spec'teki gibi P_0'dan NOKTA
   kaldırır (yeniden encode yok) [0197–0199].
7. **evo_hidden=64, proj_hidden=64:** spec gizli genişlik vermiyor.
