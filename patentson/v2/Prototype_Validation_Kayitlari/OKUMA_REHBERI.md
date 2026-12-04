# Prototype Validation Kayıtları — okuma rehberi

Bu klasör, `patent_v2.md` bölümleri [0284]–[0289]'daki sayıların
**ham kayıtlarıdır**. Eğitim log'ları ve sonuç JSON'ları, eğitim
koştuktan sonra otomatik olarak üretilmiştir (append-only log kuralı:
her koşu yeni dosya).

## Kaynak dosyalar

| Dosya | İçerik | İlgili paragraf |
|---|---|---|
| `train_prototype_v2_sst2_d16t5k2.json` | SST-2 geo modeli eğitim kaydı (config, n_params, epoch geçmişi) | [0284], [0285] |
| `train_prototype_v2_sst2_d16t5k2_baseline.json` | SST-2 baseline (softmax head) eğitim kaydı | [0284], [0285] |
| `train_prototype_v2_wiki2_d16t5c256.json` | WikiText-2 geo modeli eğitim kaydı (config, n_params=5,570,706, 3 faz geçmişi) | [0286] |
| `train_prototype_v2_wiki2_d16t5c256_baseline.json` | WikiText-2 baseline eğitim kaydı (n_params=5,545,506) | [0286] |
| `summary.json` | İki deneyin özet skoru (doğruluk, OOD, ECE, query) | [0285]–[0287] |
| `test_accuracy.json` | SST-2 test doğruluğu (geo 85.45% / baseline 86.30%) | [0285] |
| `ood_auroc.json` | SST-2 OOD AUROC + 5 varyant + eşikler (geo 0.583 / energy 0.620) | [0285] |
| `ece.json` | SST-2 güven kalibrasyonu (geo 0.052 / baseline 0.090) | [0285] |
| `lm_test_ppl.json` | WikiText-2 PPL (geo 343.18 / baseline 318.89, ortak word head) | [0286] |
| `lm_geometric_accuracy.json` | WikiText-2 geometric-lookup top-1 doğruluğu (geo 0.87% / baseline 17.57%) | [0286] |
| `lm_ood_auroc.json` | WikiText-2 OOD AUROC + 5 varyant (geo 0.716 / energy 0.643) | [0286] |
| `lm_ece.json` | WikiText-2 güven kalibrasyonu (geo 0.937 / baseline 0.011) | [0286] |
| `lm_head_params.json` | Head parametre sayıları (point 6,224 / word 2,580,258 / store 324,128) | [0286] |
| `geometric_query.json` | Nokta-kaldırma sorgusu (flip %0.50/removal, güven düşüşü %1.91) | [0287] |

## Eğitim log'ları

- `logs/run_prototype_v2_sst2.log` — SST-2 koşuları: smoke (500 örnek),
  evaluate, final geo (test_acc 0.8545, epoch 10) + baseline (0.8630,
  epoch 6) — [0285] sayıları bu final koşudan
- `logs/run_prototype_v2_wiki2.log` — WikiText-2 koşuları: baseline, geo
  (3 faz: point-head pretrain → KMeans store init → finetune), tekrar
  baseline ([0286])

## Tanı çıktıları

- `lm_lookup_diag.json` — [0286]'daki lookup yoğunlaşma tanısı: 196,245
  pozisyonluk test örneklemi; lookup 709 farklı kelime üretiyor (20,002'den),
  en yaygın kelime tek başına %14,0. Bu sayılar [0286]'daki "predicted
  next-points concentrate" cümlesinin kaynağıdır.
- `diag_lookup_out_20261204.txt` — aynı yoğunlaşmanın 3,024 pozisyonluk
  küçük örneklemdeki tanısı: lookup yalnız 151 farklı kelime üretiyor;
  gerçek kelime yalnız %1.1 pozisyonda en yakın attractor (rank medyanı
  3900). Bu küçük örneklem tanısı [0286]'ya **ek** bilgidir; metindeki
  tam-örneklem sayıları `lm_lookup_diag.json`'dan (196,245 pozisyon / 709
  kelime / %14.0).

## Not

- JSON'lar eğitim scripti (`prototype_v2/train.py`) tarafından yazılır;
  metindeki sayılar bu dosyalardan kopyalanmıştır.
- `lm_head_params.json` yalnızca point/word head ve store'u sayar;
  toplam model parametreleri `train_*.json` içindeki `n_params` alanındadır
  (word head eğitim-only, çıkarımda kaldırılır — claim 20).
