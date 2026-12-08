# RESEARCH.md — Quann-3D Tek Durum Kaynağı

> Her oturum başında okunur. Ağır log/checkpoint/kod incelemesi alan agent'larında kalır.
> Güncelleme protokolü: `AGENTS.md` §5. Dosya bütçesi: en çok 150 satır.
> Son güncelleme: 2026-12-08 04:40 — R10 kol3 NaN SEBEBİ DOĞRULANDI (decay'siz T birikimi sınırsız büyüdü: |T|max 0→494, `logs/run_r10_ego_diag.log:6551`) + cap düzeltmesi (commit `0ddcf3c`, 20K/5ep doğrulama: |T|≤0.217, val 1377.80 vs kontrol 1396.48) → kol3 rerun 200K/50ep ÇALIŞIYOR (PID 10198, `logs/run_r10_combined_cap_s42.log`)

## Bir Cümle

CloudLM, metni uzaydaki nokta bulutlarıyla temsil eder; QUANN-Cloud aynı yaklaşımı
gradyan geri yayılımı olmadan eğitmeyi araştırır.

## Canlı Runlar

| Run | Durum / PID | Başlangıç | Plan / beklenen süre | Log |
|---|---|---|---|---|
| R10 kol3 rerun: combined+cap (200K/50ep seed=42, `--ego-trace-cap 0.5`) | PID 10198 (python 10253); pin: pytest 42 passed (`logs/run_r10_cloudlm_memory_rerun.log`) | 2026-12-08 04:29 | ~13 saat (@~930 s/ep, kol2 emsali) → bugün ~17:30 + test | `logs/run_r10_combined_cap_s42.log`; kuyruk: `logs/run_r10_cloudlm_memory_rerun.log` |

## Son Deneyler

| Tarih | Run | Tek satır sonuç | Ders | Log |
|---|---|---|---|---|
| 2026-12-08 | R10 CloudLM+MemoryBank+ego 3 kol (200K/50ep seed42, aynı split/BPE; kuyruk `logs/run_r10_cloudlm_memory.log`) | Held-out TEST PPL: baseline 85.41 (`logs/run_r10_baseline_s42.log:99`; best val 85.26 @ep18, süre 43458 s = 12,07 saat) vs memory 86.53 (`logs/run_r10_memory_s42.log:81`; best val 86.00 @ep21, süre 49156 s = 13,65 saat) → Δ+1.12 baseline lehine. combined (ego) orijinal koşu BAŞARISIZ: epoch-1 ortalaması 8.7e19 → NaN (`logs/run_r10_combined_s42.log:33843`). **Sebep doğrulandı**: decay'siz T birikimi sınırsız büyüdü (|T|max 0→494, `logs/run_r10_ego_diag.log:6551`) + geri besleme (|A| 1.67→2.73, gate ~35% batch'te açık); val monoton kötüleşti 1426→2371 (`:1328-5279`). Düzeltme: `--ego-trace-cap 0.5` (commit `0ddcf3c`; ‖T‖≤ρ·‖M‖, patent formu korunur). 20K/5ep doğrulama: |T|max 0.217, best val 1377.80 vs memory-only kontrol 1396.48 (`logs/run_r10_ego_cap_diag.log`). Rerun çalışıyor. | Memory tek başına kazanç yok (R4/R5 "kanıtlanamadı" tablosuyla tutarlı, tek seed). İki kolda da val ~ep20'de dibe vurup 130'e çıktı (overfit; best-ckpt protokolü korudu). Ego dersi: T-üst-sınırı olmadan CloudLM-512 ölçeğinde T sınırsız büyüdü (R9 sequence modelinde aynı formül çalıştı — aktivasyon ölçeği farkı HİPOTEZ, doğrulanmadı); cap döngüyı kapattı. 20K/5ep'te ego+cap ≈ kontrol (1377.80 vs 1396.48, Δ−18.68 — gürültü mertebesi) → zarar sinyâl yok; asıl cevap rerun tablosunda. | `logs/run_r10_*.log` |
| 2026-12-05 | R9b seed=44 ego-trace A/B tekrarı (R9 argümanları birebir, tek fark seed=44; split seed=42; her kol early-stop) | TEST loss (best ckpt, ayrık holdout; CrossEntropyLoss — PPL DEĞİL): ego 3.5870 (`logs/run_r9b_ego_s44.log:810`) vs baseline 3.6791 (`logs/run_r9b_baseline_s44.log:325`), Δ=−0.0921 ego lehine; best val: ego 3.5182 @ep13 (`:583,808`) vs baseline 3.5931 @ep2 (`:99,324`), Δ=−0.0749; early-stop ep7 (`:321`) / ep18 (`:805`); süreler baseline 704 s = 0,196 saat, ego 1678 s = 0,466 saat (log başı↔TEST satırı damgaları). | Δ iki seed'de de ego lehine (s43 −0.0382: `logs/run_r9_ego_s43.log:590`/`run_r9_baseline_s43.log:589`; s44 −0.0921) → "tutarlı sinyâl", HENÜZ "kanıtlandı" değil (2 seed, anlamlılık testi yok); seed'ler arası oynaklık baseline 0.0384 > ego 0.0155. | `logs/run_r9b_seed44_ego_trace_memory.log`; kol logları |
| 2026-12-05 | R9 ego-trace memory A/B (baseline vs `--ego-trace` α=1.0 η=0.05 p=2.0 thr=0.5; seed=43, split seed=42, d128/d256/vocab 10000; her kol 13 epoch'ta early-stop) | TEST loss (best ckpt, ayrık holdout; CrossEntropyLoss — PPL DEĞİL): ego 3.6025 (`logs/run_r9_ego_s43.log:590`) vs baseline 3.6407 (`logs/run_r9_baseline_s43.log:589`), Δ=−0.0382 ego lehine; best val loss: ego 3.5256 (`logs/run_r9_ego_s43.log:588`) vs baseline 3.5626 (`logs/run_r9_baseline_s43.log:588`), Δ=−0.0370. Süreler: baseline 1219 s = 0,34 saat (`logs/run_r9_baseline_s43.log:1,589`), ego 1228 s = 0,34 saat (`logs/run_r9_ego_s43.log:1,590`). | ego kolu val+test'te sayısal olarak önde ve train loss dalgalanması daha az (epoch 10-13'te baseline ~3.75 sıçramaları, ego ~3.64 sabit: `logs/run_r9_baseline_s43.log:451,539,583`; `logs/run_r9_ego_s43.log:451,539,583`); TEK seed/tek koşu — fark tekrar ile sınadan geçmeden katkı iddiası kurulamaz (R6 emsali: ~0.01-0.04 farklar tek seedde kalıcı olmadı). | `logs/run_r9_ego_trace_memory.log`; kol logları |
| 2026-11-19 | R8 QUANN pair/freeze vs kontrol (20K cümle, 10 epoch, seed=42, split 80/10/10; `logs/run_r8_quann_pair.log:30`, `logs/run_r8_pair_freeze_only.log:12`) | heldout_PPL: kontrol 19770.644 (`logs/run_r8_quann_pair.log:30`) — vocab 20000 uniform referansının hemen altında (`logs/run_r8_quann_pair.log:27`); pair-freeze 5233.4086 (`logs/run_r8_pair_freeze_only.log:12`), pair-kanalı 86080 parametre seçili (`logs/run_r8_pair_freeze_only.log:11`). delta_cand iki kolda da ~1e-8 mertebesinde: 6.787478e-08 (`logs/run_r8_quann_pair.log:30`), -6.8909588e-09 (`logs/run_r8_pair_freeze_only.log:12`). | Kontrol kolu uniform (~vocab) seviyede; varyant belirgin altında — tek seed, tek kol tekrarı, tekrar gerektirir. delta_cand PPL farkını yansıtmadı; sebep doğrulanmadı. Kontrol kolu sonucundan sonra `Killed: 9` aldı (sebep doğrulanmadı); varyant ayrı kuyrukla koştu, protokoller argüman düzeyinde birebir (`training/shell/run_r8_quann_pair.sh:37,43`; tester 6/6 ✓). | `logs/run_r8_quann_pair.log`; `logs/run_r8_pair_freeze_only.log` |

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

- R10 kol3 rerun ÇALIŞIYOR (PID 10198, 04:29 başlangıç; `logs/run_r10_combined_cap_s42.log`): ~13 saat
  (@~930 s/ep, kol2 emsali) → ~17:30 + test → üç kol tablosu (baseline 85.41 / memory 86.53 /
  combined+cap ?). Bitince: tester doğrulaması → 4 bölümlü rapor. Tek seed → ≥3 seed olmadan
  hüküm yok (R9 emsali). Teşhis zinciri kapandı: replikasyon (`run_r10_ego_diag.sh`) → cap
  düzeltmesi (`0ddcf3c`) → doğrulama (`run_r10_ego_cap_diag.sh`) → rerun (`run_r10_combined_rerun.sh`).
- R9/R9b iki seedlı: TEST loss Δ ego lehine her iki seed'de (s43 −0.0382, s44 −0.0921) → "tutarlı sinyâl"
  kurulabilir; "kanıtlandı" için ≥3. seed ve/veya anlamlılık testi gerekiyor — kullanıcı kararı.
- Tamamlandı: patent v2 + v2.1 (vekil geri bildirimi düzeltmeleri, 29 sayfa;
  `patentson/v2/NOTLAR.md`, `patentson/vekil_yanit_taslak.md` gönderim bekliyor).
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
