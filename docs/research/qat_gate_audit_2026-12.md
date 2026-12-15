# i1 QAT gate denetimi — 2026-12-13 (salt-okunur)

> Durum: denetim notu — YENİ KOŞTURULMADI; tüm sayılar mevcut artefaktlardan (dosya:satır).
> Tetik: görev listesi i1 ("QAT gate incelemesi (edge_eval.py): düzeltmeli modelde kaç maliyetli").
> Yöntem: delegated alt-ajan inceleme + ana oturum bağımsız doğrulama (grep/sed, 2026-12-13).
> Aşağıda [D] = ana oturum tarafından doğrulandı, [A] = alt-ajan raporundan aktarıldı (bağımsız doğrulanmadı).

## Karar özeti

**QAT gate, düzeltmeli modelde muhtemelen gereksiz — ama koşulmuş bir gate sonucu YOK (çıkarım).**
Önkoşullar bozuk: CKPT_IN eski checkpoint'e sabit, eşik artefaktı eski model sha'sına bağlı,
split protokolü değişmiş. Karar seçenekleri: (A) atla (önerilen — beklenen kazanç ~0),
(B) düzelt + koş (~5-8 dk CPU, ölçümli teyit). Karar kullanıcıda.

## Bulgular

1. **edge_eval.py'de QAT gate YOKTUR** [D: grep -i qat → 0 hit]. `fraud/src/edge_eval.py` yalnız
   INT8 fake-quant proxy primitifleri içerir (_fq_quantize :91-95, _QuantLinear :105-120,
   _calibrate :132-149 [A]); :21-22'deki "gate" QAT değil, hedef cihazda latency yeniden koşusudur [A].
2. **Gerçek gate: `fraud/scripts/run_qat_gate_fixed.py`** [D: dosya var, 20 KB].
   Karar kuralı (:347-349) [D]: `qat_pass = (qat_val_int8.fp <= base.fp AND
   qat_val_int8.auc_roc >= base.auc_roc AND qat_val_int8.tp >= base.tp)` —
   QAT-INT8, baseline-INT8'e göre VAL koherens üçlüsünde gerilememeli; test metrikleri yalnız referans [A: K4/O10].
   QAT eğitimi: EPOCHS=4, BATCH=256, CALIBRATION_N=50000 (:46-48) [A], AdamW lr=2e-5 (:295) [A].
3. **Tek gate kaydı ESKİ:** `fraud/results/qat_gate.json` — date **2026-10-21** [D:2],
   source_checkpoint `quann_online_neutralized.pt` = ESKİ model [D:4], threshold 0.9969438910484314 [D:6]
   (düzeltmeli script'in kaldırdığı placeholder; eski arşiv script'inde sabit: `_archive/refactor_2026_11_21/fraud/results/run_qat_gate.py:27` [A]);
   `gate_val` anahtarı YOK [D: count=0] → eski dairesel-eşik protokolünün ürünü.
   Eski sonuç [A]: baseline INT8-ch test ROC 0.9389 / FP 10856 → QAT 0.9424 / FP 3834;
   log `fraud/logs/run_qat_gate.log:1-14` (06:27:10→06:35:06 = 476 s duvar, CPU, test 4.7M satır).
4. **Düzeltmeli modelde HİÇ koşulmadı:** düzeltmeli model = `quann_hybrid_full.pt`
   (yeniden eğitim 2026-12-11; `fraud/results/deploy_v2/manifest.json`). 11 Ara sonrası QAT artefakt/log yok [A];
   `run_qat_gate_fixed.py:49` `CKPT_IN = "fraud/results/quann_online_neutralized.pt"` — hâlâ ESKİ ckpt'ye sabit [D]
   → mevcut haliyle düzeltmeli modeli değerlendiremez (kaynak düzenleme şart).
5. **Düzeltmeli modelde INT8 açığı zaten ~0:** `fraud/results/edge_eval_full_scale.json:63-65` [D]:
   FP32 0.9519624 / INT8-tensor 0.9520187 (+5.6e-5) / INT8-channel 0.9519728 (+1.0e-5), test n=2,372,258.
   Gerçek ONNX INT8: static val AUC 0.94947 vs FP32 0.94971 (`edge_bench_real_int8.json` [A]);
   deploy_v2 zaten `model_int8_static.onnx` (190.7KB) + `model_int8_dynamic.onnx` (175.5KB) içeriyor [A].
   → **QAT kazancı beklentisi ~0 (ÇIKARIM — mevcut JSON'lardan türetildi, koşulmuş gate sonucu değil).**
   Eski log'daki QAT kazancı (ROC +0.0035, FP −7022) eski modelin Ölçek-saturasyonlu INT8 davranışından;
   düzeltmeli modele taşınmaz [A].

## Önkoşullar / blokajlar (koşulacaksa)

- (i) `run_qat_gate_fixed.py:49` CKPT_IN → `quann_hybrid_full.pt` (kaynak düzenleme; salt-okunur görevde yapılmadı) [D].
- (ii) **Eşik-model uyuşmazlığı [D]:** `kara_kutu/artifacts/esik_fraud.json` — esik 0.8566042,
  `model_sha256: f0251f9d...` (Eski deploy ONNX; `fraud/results/deploy/manifest.json`), oluşturma 2026-11-22;
  `fraud/results/deploy_v2/manifest.json` sha = **1c585871...** → eşik güncel modele sabitli DEĞİL.
  Sebep doğrulanmadı (§13.4). Kara Kutu ekseni için de karar-notu: eşik deploy_v2'de yeniden kalibre edilmeli mi?
- (iii) Split protokolü 2026-12-10'da 80/10/10'e değişti (`fraud/src/train_quann.py:87-95` [A]) → Eki sayıları karşılaştırılabilir değil.
- Maliyet tahmini (mevcut log'dan ekstrapolasyon, ÖLÇÜLMEDİ [A]): tek tam koşu ~476 s CPU (4.7M test)
  → düzeltmeli 2.37M testte ~yarıya iner (~4-8 dk); CPU-only 4 thread (:198) → MPS/R12 ile çakışma yok;
  depo +~651KB .pt + ~4.5KB JSON.

## Belirsizlikler / doğrulanmayanlar

- Görev maddesi "QAT gate (edge_eval.py)" diyordu — edge_eval'de gate yok; gerçek yer `run_qat_gate_fixed.py` [D].
- "Düzeltmeli modelde QAT gerekmez" hükmü DEPO'DE YOK bir çıkarım (ΔAUC ~1e-5'ten); koşulmuş gate sonucu değil.
- LOO vs SHAP ablation fraud verisinde koşmadı; e5_stability karşılaştırması AML verisinde ölçüldü
  (`final_v3/TARIFNAME.md:15-16` [A]) — fraud'a genellenemez.
- Satır-başı değerlendirme süresi ölçülmedi; süre ekstrapolasyonu Eki koşusundan.
- Dış referanslar bu denetimde kullanılmadı (yalnız iç artefaktlar).

## Ölçüm künyesi

| Sayı | Kaynak | Durum |
|---|---|---|
| FP32 0.9519624 / INT8-ch 0.9519728 / INT8-tensor 0.9520187 | `fraud/results/edge_eval_full_scale.json:63-65` | [D] |
| qat_gate.json date/source/threshold, gate_val=0 | `fraud/results/qat_gate.json:2,4,6` | [D] |
| Karar kuralı + CKPT_IN sabiti | `fraud/scripts/run_qat_gate_fixed.py:347-349, :49` | [D] |
| edge_eval.py'de QAT 0 hit | grep, 2026-12-13 | [D] |
| Eşik sha uyuşmazlığı | `kara_kutu/artifacts/esik_fraud.json` vs `deploy{,_v2}/manifest.json` | [D] |
| Eski gate sonuçları + süre | `qat_gate.json:63-65,103-105`; `run_qat_gate.log:1-14` | [A] |

Bu denetimde eğitim/değerlendirme/quantization KOŞTURULMADI; MPS'e dokunulmadı; commit yok.