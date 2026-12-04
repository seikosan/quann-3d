# RESEARCH.md — Quann-3D Tek Durum Kaynağı

> Her oturum başında okunur. Ağır log/checkpoint/kod incelemesi alan agent'larında kalır.
> Güncelleme protokolü: `AGENTS.md` §5. Dosya bütçesi: en çok 150 satır.
> Son güncelleme: 2026-12-05 01:30 — patent v2.1 (vekil geri bildirimi düzeltmeleri + prototype kayıtları + zip); [0286] lookup tanısı kalıcı kayıtla yeniden koştu (`prototype_v2/results/lm_lookup_diag.json`); canlı run yok

## Bir Cümle

CloudLM, metni uzaydaki nokta bulutlarıyla temsil eder; QUANN-Cloud aynı yaklaşımı
gradyan geri yayılımı olmadan eğitmeyi araştırır.

## Canlı Runlar

| Run | Durum / PID | Başlangıç | Plan / beklenen süre | Log |
|---|---|---|---|---|
| — canlı run yok — | | | | |

## Son Deneyler

| Tarih | Run | Tek satır sonuç | Ders | Log |
|---|---|---|---|---|
| 2026-12-04 | prototype_v2 patent prototipi (SST-2 20K/5K/2K + WikiText-2, seed=42, 80/10/10) | SST-2: geo test_acc 0.8545 vs base 0.8630 (`prototype_v2/results/summary.json:4,9`); OOD AUROC 0.583 vs 0.620 (`prototype_v2/results/ood_auroc.json:2,17`); ECE 0.052 vs 0.090 (`summary.json:45,50`). WikiText-2: PPL 343.18 vs 318.89 (`prototype_v2/results/lm_test_ppl.json:3,7`); geo-lookup top-1 0.87% vs 17.57% (`lm_geometric_accuracy.json:3,8`); OOD 0.716 vs 0.643 (`lm_ood_auroc.json:2,16`); ECE 0.937 vs 0.011 (`lm_ece.json:3,8`). | Geometrik lookup dejener: tam test 196.245 pozisyonda 709 distinct kelime / 20.002, en sık çıkan kelime tüm pozisyonların %14,0'ı (`prototype_v2/results/lm_lookup_diag.json`); OOD sinyali native + rekabetçi; inference head 330,352 vs 2,580,258 param (~7.8x, `lm_head_params.json:3-5`). Patent v2 [0284]–[0289] gerçek sayılarla yeniden yazıldı (28 sayfa PDF). 5 Ara: v2.1 (vekil geri bildirimi düzeltmeleri, 29 sayfa, `patentson/v2/DUZELTME_NOTU_vekil_geribildirimu.md`).| `prototype_v2/results/` |
| 2026-11-19 | R8 QUANN pair/freeze vs kontrol (20K cümle, 10 epoch, seed=42, split 80/10/10; `logs/run_r8_quann_pair.log:30`, `logs/run_r8_pair_freeze_only.log:12`) | heldout_PPL: kontrol 19770.644 (`logs/run_r8_quann_pair.log:30`) — vocab 20000 uniform referansının hemen altında (`logs/run_r8_quann_pair.log:27`); pair-freeze 5233.4086 (`logs/run_r8_pair_freeze_only.log:12`), pair-kanalı 86080 parametre seçili (`logs/run_r8_pair_freeze_only.log:11`). delta_cand iki kolda da ~1e-8 mertebesinde: 6.787478e-08 (`logs/run_r8_quann_pair.log:30`), -6.8909588e-09 (`logs/run_r8_pair_freeze_only.log:12`). | Kontrol kolu uniform (~vocab) seviyede; varyant belirgin altında — tek seed, tek kol tekrarı, tekrar gerektirir. delta_cand PPL farkını yansıtmadı; sebep doğrulanmadı. Kontrol kolu sonucundan sonra `Killed: 9` aldı (sebep doğrulanmadı); varyant ayrı kuyrukla koştu, protokoller argüman düzeyinde birebir (`training/shell/run_r8_quann_pair.sh:37,43`; tester 6/6 ✓). | `logs/run_r8_quann_pair.log`; `logs/run_r8_pair_freeze_only.log` |
| 2026-11-18 | R7 cloud-attn held-out (eval-only, protokol `logs/run_r7_cloud_attn_heldout.log:11`) | R4 kontrolleri heldout_PPL: D32 69.7113 (`logs/run_r7_cloud_attn_heldout.log:14`), D64 69.1251 (`logs/run_r7_cloud_attn_heldout.log:17`); R2_attn kolları 61438.8713 (`logs/run_r7_cloud_attn_heldout.log:19`), 110738.9649 (`logs/run_r7_cloud_attn_heldout.log:21`), 991073.3084 (`logs/run_r7_cloud_attn_heldout.log:23`) — üçünden de önce legacy pos_enc remap uyarısı (`logs/run_r7_cloud_attn_heldout.log:18`). | Değerlendirme hattı sağlam: R4 kontrolleri aynı protokolün orijinal duel koşusuyla aynı mertebede — D32 61.94 (`logs/run_r4_resume.log:67`), D64 61.19 (`logs/run_r4_resume.log:70`). R2 attention sayıları bu kıyas için GEÇERSİZ: legacy forward uyumsuzluğu (`cloudlm/model.py:267-285`; bkz. yukarıda 814a468 notu); sapmanın kesin nedeni doğrulanmadı. | `logs/run_r7_cloud_attn_heldout.log` |
| 2026-11-18 | R6 pool/encoder katkıları, seed=43 (queue HEAD `7e13dae`, `logs/run_r6_pool_enc.log:2`; masked_pool / unshared flags `logs/run_r6_maskpool_s43.log:5`, `logs/run_r6_unshared_s43.log:5`, `logs/run_r6_both_s43.log:5`) | Held-out TEST: maskpool 3.6431 (Δ+0.0095), unshared 3.6363 (Δ+0.0027), both 3.6762 (Δ+0.0426), kontrol 3.6336 (`logs/run_r6_maskpool_s43.log:588`; `logs/run_r6_unshared_s43.log:456`; `logs/run_r6_both_s43.log:412`; kontrol `logs/run_r5_seed2_memory_stablesz_s43.log:631`; Δ hesapları bu TEST değerlerinden). | Üç varyant da kontrolün gerisinde; tek seedde katkı negatif/yararsız, neden doğrulanmadı. | `logs/run_r6_maskpool_s43.log`; `logs/run_r6_unshared_s43.log`; `logs/run_r6_both_s43.log` |

## Ölçülmüş Bulgular

- Eşleşmiş wiki holdout duel'inde eski kodda D64 held-out PPL 71.09 (`logs/run_d32_wiki200k.log:14`),
  D32 73.27 (`logs/run_d32_wiki200k.log:11`) — eski kodda (0df8af5 worktree) birebir
  yeniden üretildi (`logs/run_r1_duel_oldcode.log:1,2`); bu eski-kod sonucu güncel
  mimarideki R4 duel'iyle ayrıca sınandı (`logs/run_r4_resume.log:71`).
- R1 duel token farkının kökü bulundu: commit e429df6 `BPETokenizer.encode`
  sonuna `<eos>` eklemeye başladı; token 5149 (`logs/run_d32_wiki200k.log:14`) →
  5354 (`logs/run_d32_wiki200k.log:19`).
- Eski D32/D64 checkpoint'leri güncel forward'la sadık değerlendirilemez (814a468
  mimari drift; pair_mlp girdi formülü `cloudlm/model.py:61`); güncel kodla ölçülen
  holdout PPL D32 26372.36 (`logs/run_r1_duel_repro2.log:3`) /
  D64 137.78 (`logs/run_r1_duel_repro2.log:6`).
- 2026-11-16 düzeltme: memory vocab'ü 280151 — `logs/run_r4_contextcloud_memory.log:4`
  ; best val loss 9.4801 — `logs/run_r4_contextcloud_memory.log:550`
  ; ln(vocab)=12.5431 olduğundan 9.4801 kendi rastgele seviyesinin altındadır
  → memory öğreniyor; ancak bu val değerleri held-out performansını doğrulamaz.
- 2026-11-16 düzeltme: Stable vocab 10000 (`logs/run_r4_contextcloud_stable.log:3`),
  memory vocab 280151 (`logs/run_r4_contextcloud_memory.log:4`); görev/vocab farklı
  olduğundan stable-memory loss'ları doğrudan kıyaslanamaz.
- 2026-11-16: CC global yeniden koşusu durdu — son epoch 22/30
  (`logs/run_r4_contextcloud_global2.log:2190`); Early stopping tetiklendi
  (`logs/run_r4_contextcloud_global2.log:2293`); best val loss —
  `logs/run_r4_contextcloud_global2.log:2296` satırında 7.7961; vocab —
  `logs/run_r4_contextcloud_global2.log:2` satırında 280151.
  ln(vocab)=12.5431 (hesap bu oturumda) — global loss kendi rastgele-seviye
  referansının altında. R4'ün üç CC varyantı tamamlandı; vocab'ler farklı,
  loss'lar doğrudan kıyaslanamaz: stable vocab —
  `logs/run_r4_contextcloud_stable.log:3` satırında 10000; val —
  `logs/run_r4_contextcloud_stable.log:1532` satırında 3.1327; memory vocab —
  `logs/run_r4_contextcloud_memory.log:4` satırında 280151; val —
  `logs/run_r4_contextcloud_memory.log:550` satırında 9.4801; global val —
  `logs/run_r4_contextcloud_global2.log:2296` satırında 7.7961.
- Contextcloud memory/stable validation değerleri gerçek held-out değildir:
  “val” aynı train dataloader üzerinden hesaplanıyor
  (`contextcloud/train_memory_context.py:340`; `contextcloud/train_stable.py:191`).
- Kanıtsız katkı adayları: memory encoder'daki padding-pool ve paylaşılan
  `encoder_layer`; etkileri henüz ölçülmedi
  (`contextcloud/train_memory_context.py:93`; `contextcloud/train_memory_context.py:108`).
- Contextcloud global ilk denemesi MPS `aten::_nested_tensor_from_mask_left_aligned`
  eksikliğiyle sonlandı; yeniden koşu için `enable_nested_tensor=False` ayarı
  kullanıldı (`logs/run_r4_contextcloud_global.log`; `contextcloud/train_global_context.py:34`).
- R3 20K karşılaştırmasında MAX PPL 315.99 / ATTN PPL 334.89 (`quann_cloud/REVISION.md:56`).
- R3 200K karşılaştırmasında MAX PPL 61.91 / ATTN PPL 66.85 (`quann_cloud/REVISION.md:57`).
- R2 cloud-attention logunda PPL: D32 58.88 (`logs/run_r2_cloud_attn_200k_d32.log:26`),
  D64 57.04 (`logs/run_r2_cloud_attn_200k_d64.log:26`), D128 58.55 (`logs/run_r2_cloud_attn_200k_d128.log:26`).
- Nokta sayısı varyantı logunda PPL 37.63 (`logs/run_r2_cloud_attn_200k_d64_n20.log:26`); satır held-out olarak etiketlenmediğinden held-out sonucu sayılmamalıdır.
- Fraud doğal testinde FP32 AUC-ROC 0.9451 / INT8-channel 0.9367 (`fraud/logs/run_full_scale_edge_eval.log:52-54`).
- Deploy kutusu (18 Kas ONNX) mimari-port sürümü: aynı ckpt + aynı satırlarda 19 Eki kodu maks p 1,0 / 693 alarm sayarken kutu 0,9909 / 0 alarm veriyor; eşik 0,9969 kutuda geçersiz — karar bekliyor (`docs/KARA_KUTU_PLAN.md` §9, `kara_kutu/tools/port_kaniti.py`).
- Stable train-loss sıçramaları: seed=43 Epoch 3 5.6595, Epoch 5 15.2557; orijinal Epoch 4 8.1102. Her iki koşuda best checkpoint Epoch 1'de seçildi; sıçramalar TEST'e yansımadı (best-ckpt TEST 3.2131/3.2318); sebebi doğrulanmadı (`logs/run_r5_seed2_cc_stable_s43.log:211,619,1027,1237`; `logs/run_r5_cc_stable.log:211,822,1236`).
- R5 memory mekanizma farkı iki bağımsız örneğe dayanır: orijinal tohumlanmamış, seed=43 ayrı örnek olup aynı-seed tekrarı değildir (`logs/run_r5_ablate_stable_on_memorytask.log:1332`; `logs/run_r5_seed2_ablate_s43.log:982`).

Detay: `quann_cloud/REVISION.md`.

## Hipotezler ve Durum

- Kapasite: R4 duel'i güncel mimaride D64 lehine sonuçlandı; held-out farkı
  küçüktür (`logs/run_r4_resume.log:71`).
- Cloud attention: boyut varyantlarının kaydedilen PPL'leri birbirine yakındır;
  sonuçlar held-out diye sunulmamıştır.
- Attention-weighted pooling: REVISION.md iki korpustaki karşılaştırmayı MAX
  lehine raporlar; attention-pool bu nedenle reddedilmiştir.
- QUANN arama yönünü pair-kanalına taşıma: beklemede
  (`quann_cloud/REVISION.md`).
- Metodoloji kararı (2026-11-21, refactor C5): `training/train_wiki.py` AGENTS §4.1
  uyarınca bölünür — eğitim %80, best seçimi %10 validation-PPL, %10 test yalnız
  `step_test`'te; checkpoint `ppl` = seçim metriği, `train_ppl`/`val_ppl` ayrı alanlar.
  C5 öncesi checkpoint'lar %100 corpus ile eğitildi ve train-PPL ile seçildi.

## Sıradaki Aksiyonlar

- Tamamlandı (4 Ara): prototype_v2 — patent v2 [0284]–[0289] gerçek sonuçlarla yeniden
  yazıldı (SST-2 + WikiText-2 + geometric query); `patent_v2.pdf`/`.docx` yeniden üretildi
  (28 sayfa), avukat zip'i + düzeltme notu güncellendi
  (`patentson/Quann_CloudLM_Patent_Basvurulari_v1_v2.zip`).
- Tamamlandı (5 Ara): patent v2.1 — vekil geri bildirimi (4 nokta) düzeltildi: QUANN
  → türevsiz aday-kabul (kod `qcloud_quann.py:207-234`), Tablo 1 illüstratif +
  512→256 point head, [0224] max_dist + olasılık cümlesi, CROSS-REFERENCE yer
  tutucuları kaldırıldı, prototype kayıtları zip'e eklendi; 29 sayfa PDF,
  `patentson/v2/DUZELTME_NOTU_vekil_geribildirimu.md` + vekil yanıt taslağı
  (`patentson/vekil_yanit_taslak.md`, gönderim bekliyor).
- Geometrik lookup araştırma sorusu: 16 boyutlu uzayda 20K kelime için top-1 0.87%
  (dejener: 709 distinct kelime, tam test — `prototype_v2/results/lm_lookup_diag.json`). Adaylar: D artırma, lookup/loss değişikliği — kullanıcı kararı.
- Kara Kutu P1: kutu eşiği kararı (A/B/C, `docs/KARA_KUTU_PLAN.md` §9) bekliyor.
- Kullanıcı D=128'i önceliklendirirse kapasite adayı olarak ayrıca dene.

## Alt-Projeler

- `quann_cloud/`: teşhis ve deney adayları `REVISION.md`, deney kaydı `EXPERIMENTS.md`.
- `fraud/`: sonuç ve dağıtım kanıtları `results/` altında. Kara Kutu P0: `kara_kutu/`
  eval-only hattı fraud adapter ile açıldı; parity toleransı 1.6e-06 (`kara_kutu/tests/test_parity.py:21`)
  dayandığı manifest değeri 1.2814998626708984e-06 (`fraud/results/deploy/manifest.json:28`);
  plan şartı 1e-6 (`docs/KARA_KUTU_PLAN.md:79`) ile çelişki — kaynak hakemdir.
- `aml/`, `maintenance/`: deney sonuçları kendi `results/`, `figures/` ve README
  dosyalarında tutulur; burada sayısal özet verilmemiştir.

## Pazar ve Patent

- Dikey öncelikler ve kazanma mantığı (açıklanabilirlik + uyum hızı + boyut):
  `docs/market_priorities.md`.
- Patent: evrensel çekirdek `docs/patent/evrensel/geometry_dual_use_core_v1.md`
  (dual-use geometri); dil ve tabular embodiment'ları `docs/patent/` altında.
- Vekil taslağı kullanici onayıyla üretiliyor → `docs/patent/vekil_v1/` (18 Kas);
  final_v3 dosyaları ve `son_draft.zip` dokunulmaz.
- Patent v2 (geometrik konverjans): `patentson/v2/` — 4 Ara'da [0284]–[0289] gerçek
  prototip sayılarıyla güncellendi; 5 Ara'da v2.1 (vekil geri bildirimi düzeltmeleri,
  `patentson/v2/NOTLAR.md`); kaynak `prototype_v2/results/`.

## Alt-Proje Kanıt Pointer'ları

- `fraud/`: tam ölçek hybrid + duels + deploy paketi `fraud/results/` altında
  (`full_scale_hybrid.json`, `edge_eval_full_scale.json`, `deploy/`,
  `explain_pilot.json`).
- `complaints/`: ölçek kararlılığı `complaints/results/complaints_scale_stability.json`.
- `aml/`: açıklanabilirlik probe'u `aml/results/e2_explain.json`; bölge haritası
  figürleri `aml/figures/` altında.

## Dondurulmuş Kurallar

`AGENTS.md` §3'e bak: state_dict ana adları, checkpoint adlandırması,
`logs/` append-only ve `_archive/` yolu.

## Yedek Altyapısı

Yedek alma/geri yükleme yönergeleri `scripts/backup_ssd.sh` ve ilgili README'dedir.
