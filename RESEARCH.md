# RESEARCH.md — Quann-3D Tek Durum Kaynağı

> Her oturum başında okunur. Ağır log/checkpoint/kod incelemesi alan agent'larında kalır.
> Güncelleme protokolü: `AGENTS.md` §5. Dosya bütçesi: en çok 150 satır.
> Son güncelleme: 2026-12-13 07:50 — R10 SEÇENEK B TAMAM (tester 10✓/0✗): aynı-seed 3 kol TEST PPL baseline **83,51** / memory **85,95** / combined **83,06** → pozitif kol sinyali yok (combined −0,45 seed bandı 0,47 içinde; memory +2,44 bandedeğil ama kötü yönde) → tam kol-rerun gerekçesiz; ağırlık hybridgate+fraud'a (Sıradaki Aksiyonlar). Hybridgate s44 (3. seed) değerlendirmesi tetiklendi (07:42, CPU-only). Önceki: 2026-12-12 01:55 — belirsizlik-kapısı ekseni KAPANDI (8/8 kart); 2026-12-12 00:16 — R10 SEÇENEK B BAŞLADI; 2026-12-11 21:55 — baseline s44_fixed 83,51; int8-edge-bench T1–T6; fraud yeniden eğitim + paper sync (0,9520).

## Bir Cümle

CloudLM, metni uzaydaki nokta bulutlarıyla temsil eder; QUANN-Cloud aynı yaklaşımı
gradyan geri yayılımı olmadan eğitmeyi araştırır.

## Canlı Runlar

MPS'de koşu yok (R10 Seçenek B kuyruğu 2026-12-13 07:41:33'te bitti: `logs/run_r10_s44_fixed.log:94` "COMPLETE (2/2)"; 3-kol kıyası → Son Deneyler + Sıradaki Aksiyonlar). Not: hybridgate s44 (3. seed) CPU değerlendirmesi 07:42'de tetiklendi (diğer oturumun `hybridgate/shell/wait_s44_and_eval.sh`'i; MPS'e dokunmaz) — `logs/run_hybridgate_s44_driver.log`.

## Son Deneyler

| Tarih | Run | Tek satır sonuç | Ders | Log |
|---|---|---|---|---|
| 2026-12-13 | R10 SEÇENEK B aynı-seed 3 kol TAMAM (memory s44_fixed 58245 s = 16,18 saat + combined_cap s44_fixed 54498 s = 15,14 saat; düzeltmeli protokol, seed 44, aynı split 158885/19865/19986; tester 10✓/0✗; kuyruk `logs/run_r10_s44_fixed.log:94` 07:41:33) | TEST PPL: baseline **83,51** (`logs/run_r10_baseline_s44_fixed.log:83`) / memory **85,95** (`logs/run_r10_memory_s44_fixed.log:81`) / combined **83,06** (`logs/run_r10_combined_cap_s44_fixed.log:82`); best val 83,84 / 86,29 / 83,43 (:69/:68/:68); non-finite 0. Δ baseline'a göre: combined −0,45 (seed bandı 0,47 İÇİNDE → sonuçsuz), memory +2,44 (bandedeğil → kötüleşme sinyali; best-val farkı da 2,45). | **Pozitif kol sinyali yok:** temiz karşılaştırmada memory kötü, combined gürültü içinde → çekirdek soru (backprop'suz eğitim iyileştiriyor mu) pozitif cevaplanmadı; tam kol-rerun onaylanacak sinyâl olmadığı için gerekçesiz. Seed bandı clip'siz baseline'lardan proxy (s42↔s43) — düzeltmeli protokol bandı ölçülmedi (tek baseline koşusu). Ağırlık → hybridgate (−%20 iki seed; s44 3. seed eval tetiklendi) + fraud (0,9520). | `logs/run_r10_*_s44_fixed.log` |
| 2026-12-12 | Belirsizlik-kapısı ekseni: A2/A3 entropi kapısı (CPU inference-only, ckpt `checkpoints/r10_200k_d64/combined_cap_s42/wiki_cloud_best.pt`, τ=5,85 nat=VAL q=.75, λ=0,3) + B2 RAG testbed (TF-IDF/2000 belge) + C2 fraud belirsizlik triage | B2 TEST (256 cloze): kapılı **72/256 EM = retrieval'sız 72/256**; retrieval 65/256 (%25,4); token-op 10.334 vs always 32.558 (−%68; `results/rag_gate_compare.json`). A3 üç kol: kapısız 72 / kapılı 73 / oracle 74; maske eşit değil → hükmü **SONUÇSUZ**, tasarruf %74,61 (`experiments/adaptive_retrieval_gate/results/ENERGY_REPORT.md`). C2 doğal test: belirsizlik lift 3,302–3,692× vs P(fraud) 4,592–67,650× (kuyruk %1–20; `fraud/results/uncertainty_triage.json:232-237`). | Retrieval tasarrufu mekanik olarak gerçek; "aynı kalitede" cloze'da maske farkı, fraud'da P(fraud) baskınlığı nedeniyle kurulamadı. Ortak `uncertainty_gate` modülü erken (`docs/research/uncertainty_gate_bridge.md`). Takip G1'de kapandı: kalibrasyon nötr, denetleyici sinyali gerçek ama deployable değil (sayılar "Sıradaki Aksiyonlar"'da). | `experiments/adaptive_retrieval_gate/`, `experiments/rag_gate_testbed/`, `fraud/results/uncertainty_triage.*` |
| 2026-12-11 | R10 baseline s44_fixed — düzeltmeli protokol (clip 0.5 backward-sonrası `training/train_wiki.py:322`, split-tohumu=44=model-tohumu `:200`; 200K/50ep MPS; 49253 s = 13,7 saat) | TEST PPL **83.51** (`logs/run_r10_baseline_s44_fixed.log:83`); best val 83.84 (:69); non-finite 0. Kıyas: clip'siz s42 85.41 (`logs/run_r10_baseline_s42.log:99`) / s43 84.94 (`logs/run_r10_baseline_s43.log:81`) → 1,43-1,90 PPL İYİ, baseline seed bandının (0,47) DIŞINDA. | Endpoint ölçümü cevaplandı: düzeltmeli protokol clip'siz baseline'dan ayrışıyor; sebep ayrıştırılmadı (clip etkisi + seed 44 birlikte değişti; probe de clip dinamiğini değiştirmiş: `logs/run_o1_probe_s44.log`). 3-seed tablosu protokol karışık → geçerli değil; KARAR NOKTASI (Sıradaki Aksiyonlar). | `logs/run_r10_baseline_s44_fixed.log` |
| 2026-12-11 | Fraud full-scale yeniden eğitim (denetim-düzeltmeleri sonrası: split 80/10/10 + month_zero_based + val-kalibrasyon + eval düzeltmeleri; CPU-only 02:00-02:53, train_sec 2948) | NATURAL TEST (2,372,258 satır, fraud=3150): FP32 AUC-ROC **0.9520** / INT8-tensor 0.9520 / INT8-channel 0.9520 (`fraud/results/edge_eval_full_scale.json`; `calibrated_on: val split n=10000` — test hiç kullanılmadı, K3 aktif). Hybrid test: auc_roc 0.9544 / recall 0.7615 / precision 0.0538 / f1 0.1005. Eski sayılar bayat (17 Eki koşusu: FP32 0.9451 / INT8-ch 0.9367, `fraud/logs/run_full_scale_edge_eval.log:52-54`). | INT8 sadakati sıçradı: ΔAUC(ch−fp32) ≈ +1e-5 (eski −8.4e-3) — sebep atfedilmedi (split + month + eval düzeltmeleri birlikte indi; hangisinin INT8'yi kurtardığı ayrıştırılmadı). Tek koşu → sinyâl; deploy paketi yeniden export EDİLDİ (`fraud/results/deploy_v2/`; gerçek-INT8 artefaktları + benchmark: DEVIR int8-edge-bench girdisi). | `fraud/logs/run_full_scale_edge_eval.log` |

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
- R4 dönemi Contextcloud memory/stable "val" değerleri gerçek held-out değildi
  (aynı train dataloader'da hesaplanıyordu); R5'te kalktı (`24b131f` leak-free
  split): güncel kodda ayrı val_loader var (`contextcloud/train_stable.py:117,125`;
  `contextcloud/train_memory_context.py:326,335`). R4 val sayıları train-val'dir.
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
- Fraud doğal testi — 17 Eki koşusu BAYAT (denetim-düzeltmeleri öncesi): FP32 AUC-ROC 0.9451 / INT8-channel 0.9367 (`fraud/logs/run_full_scale_edge_eval.log:52-54`). Düzeltme-sonrası yeniden koşu (2026-12-11): FP32 0.9520 / INT8-ch 0.9520 (`fraud/results/edge_eval_full_scale.json`) — "Son Deneyler" fraud satırı.
- Deploy kutusu (18 Kas ONNX) mimari-port sürümü: aynı ckpt + aynı satırlarda 19 Eki kodu maks p 1,0 / 693 alarm sayarken kutu 0,9909 / 0 alarm veriyor; eşik 0,9969 kutuda geçersiz — karar bekliyor (`docs/KARA_KUTU_PLAN.md` §9, `kara_kutu/tools/port_kaniti.py`).
- Stable train-loss sıçramaları: seed=43 Epoch 3 5.6595, Epoch 5 15.2557; orijinal Epoch 4 8.1102. Her iki koşuda best checkpoint Epoch 1'de seçildi; sıçramalar TEST'e yansımadı (best-ckpt TEST 3.2131/3.2318); sebebi doğrulanmadı (`logs/run_r5_seed2_cc_stable_s43.log:211,619,1027,1237`; `logs/run_r5_cc_stable.log:211,822,1236`).
- R5 memory mekanizma farkı iki bağımsız örneğe dayanır: orijinal tohumlanmamış, seed=43 ayrı örnek olup aynı-seed tekrarı değildir (`logs/run_r5_ablate_stable_on_memorytask.log:1332`; `logs/run_r5_seed2_ablate_s43.log:982`).

Detay: `quann_cloud/REVISION.md`.

## Hipotezler ve Durum

- Kapasite: R4 duel'i güncel mimaride D64 lehine sonuçlandı; held-out farkı
  küçüktür (`logs/run_r4_resume.log:71`).
- Cloud attention: boyut varyantlarının kaydedilen PPL'leri birbirine yakındır;
  sonuçlar held-out diye sunulmamıştır.
- Yeni kol adayı (2026-12-08, kullanıcı kararı): "indeks+zıplama LM" — corpus cümleleri nokta
  bulutu olarak indekslenir, çıkarımda cümleler arası zıplayarak sonraki kelime tahmin edilir (R11: ilk sonuç aşağıda).
- Attention-weighted pooling: REVISION.md iki korpustaki karşılaştırmayı MAX
  lehine raporlar; attention-pool bu nedenle reddedilmiştir.
- QUANN arama yönünü pair-kanalına taşıma: beklemede
  (`quann_cloud/REVISION.md`).
- Metodoloji kararı (2026-11-21, refactor C5): `training/train_wiki.py` AGENTS §4.1
  uyarınca bölünür — eğitim %80, best seçimi %10 validation-PPL, %10 test yalnız
  `step_test`'te; checkpoint `ppl` = seçim metriği, `train_ppl`/`val_ppl` ayrı alanlar.
  C5 öncesi checkpoint'lar %100 corpus ile eğitildi ve train-PPL ile seçildi.

## Sıradaki Aksiyonlar

- **Belirsizlik-kapısı ekseni KAPANDI (2026-12-12, 8/8 kart, tester onaylı):** kapı cloze/RAG testbed'de kalite-nötr tasarruf gösterdi (B2: 72/256 EM birebir, %25,4 frekans, `results/rag_gate_compare.json`; A3: "aynı kalite" maskesi kurulamadı → SONUÇSUZ, `experiments/adaptive_retrieval_gate/results/ENERGY_REPORT.md`), fraud'da belirsizlik P(fraud) sıralamasının altında kaldı (C2: lift 3,3–3,7× vs 67,7×), ortak `uncertainty_gate` modülü çıkarmak erken (C3: `docs/research/uncertainty_gate_bridge.md`). Takip G1 TAMAM (2026-12-12 07:57, tester onaylı — `experiments/gate_recalibration/VERIFICATION.md`): τ/λ TF-IDF yeniden kalibrasyonu nötrlüğü doğruladı — donmuş TEST 72/256 EM ama 131 çağrı vs A2'nin 65'i; gold-bağımsız denetleyici (12 inference-zamanı özellik, VAL'de donmuş; TEST etiketi seçimde kullanılmadı, `test_used_for_selection=false`) AUROC 0.8011, CI [0.7311, 0.8647], %32,8 bayrak → %41,8 hata yakalama → deployable safety-net hükmü KURULMADI; zararlı flip 0 (`experiments/gate_recalibration/results/gate_recalibration.json`). Kalan aday: free-form QA vekili — ertelendi: QA kaynağı döngüselliği (değerlendirilen LM soruları üretir) + çok-token tasarım gerekir; kullanıcı kararı.
- **R10 SEÇENEK B TAMAM (2026-12-13 07:41, tester 10✓/0✗):** aynı-seed 3 kol (seed 44; split 158885/19865/19986): TEST PPL
  baseline **83,51** (`logs/run_r10_baseline_s44_fixed.log:83`) / memory **85,95** (`logs/run_r10_memory_s44_fixed.log:81`) /
  combined **83,06** (`logs/run_r10_combined_cap_s44_fixed.log:82`). **Karar kuralı uygulandı:** combined −0,45 seed bandında
  (0,47 — clip'siz s42↔s43 proxy; düzeltmeli protokol bandı ölçülmedi) → pozitif sinyal yok; memory +2,44 bandedeğil ama
  kötü yönde (best val 86,29 vs 83,84; tek seed). **HÜKM:** onaylanacak pozitif sinyâl yok → tam kol-rerun gerekmiyor;
  ağırlık hybridgate (−%20 iki seed; s44 3. seed eval 07:42'de tetiklendi) + fraud (0,9520)'a kayıyor. Ölü baseline s44 (`baseline_s44/`) kanıt.
- R11 FAZ 4 TAMAM (confounder kapandı): öğrenilmiş gömme kendi geometrisine ayarlı.en iyile test 1353.19 (`logs/metrics_indexlm_phase4.json:339`) vs aynı ızgarayla random 655.68 (`:526`, faz2 yeniden üretildi) — "rastgele gömme kök neden" VE "ayarlar geometriye uymadı" hipotezleri de çürütüldü; tester tur5: 10✓/2✗ (✗'ler satır atfı). **Kapanış:** dört eksen de 655 tabanını aşmadı → kol KAPATILDI (kullanıcı kararı); commit `8bf06f4` ile `_archive/indexlm/`'ye alındı (9 Ara'da push edildi), ders bu satırda kalıcı. R11b genmetrics ölçüm katmanı TAMAM: greedy çöküşü artık ölçülebilir — faz3 rep-4 0.9259/maxrun 30, faz4 0.8657/29, faz2 0.8333/1 (`genmetrics/results/baseline_samples.json:39-40,59-60,19-20`); tester tur6 5✓/2✗ → iki ✗ düzeltildi + mini tur 5✓/1✗ (✗: DEVIR satır-sayma artifact'i, dosya newline'sız bitiyor); sayı çekirdeği + düzeltmeler bağımsız doğrulandı. Kıyas noktası hazır; kullanıcı onayı 2026-12-09 → ② `indexscale/` ölçekleme eğrisi TAMAM (50K/200K/1200k; 1.2M = §4.1 tavanı — 1.5M sızdırırdı, gerekçe `indexscale/README.md:44-49`): TEST PPL 913.30→1752.88→2462.80 monoton kötüleşti (`logs/metrics_indexscale_1200k.json:36`; tester 7✓/0✗/1 kısmi-kanıtsız) → "indeks büyüdükçe iyileşir" varsayımı çürütüldü (ders "Son Deneyler" R11c satırı). Sıradaki: kullanıcı kararı 2026-12-09 22:45 → hibrit kol seçildi; **R11d hybridgate TAMAM (23:13):** pure 84.39 → gated 73.67 (50K) → **68.03** (tam-train), tester 10✓/0✗ (ders "Son Deneyler" R11d). Sıradaki: **R11e s43 tekrarı TAMAM (2026-12-10; tester 11✓/0✗):** pure 85.03 → gated-full 67.98 (−%20.1; s42'nin −%19.4'ü ikinci seed'de tekrarlandı; ilk koşu split-tohumu kontamineti → `--split-seed` düzeltmesi `f55a54f`, ders: split tohumu = modelin eğitim tohumu; detay "Son Deneyler" R11e satırı). Kalan: (b) ③ kopya mekanizması; (c) kapı-ağır harman retrain bekliyor.
- R9/R9b iki seedlı: TEST loss Δ ego lehine her iki seed'de (s43 −0.0382, s44 −0.0921) → "tutarlı sinyâl" kurulabilir; "kanıtlandı" için ≥3. seed ve/veya anlamlılık testi gerekiyor — kullanıcı kararı.
- Tamamlandı: patent v2 + v2.1 (vekil geri bildirimi düzeltmeleri, 29 sayfa; `patentson/v2/NOTLAR.md`, `patentson/vekil_yanit_taslak.md` gönderim bekliyor).
- Geometrik lookup araştırma sorusu: 16 boyutlu uzayda 20K kelime için top-1 0.87%
  (dejener: 709 distinct kelime, tam test — `prototype_v2/results/lm_lookup_diag.json:6`). Adaylar: D artırma, lookup/loss değişikliği — kullanıcı kararı.
- Kara Kutu: kutu eşiği kararı ÇÖZÜLDÜ (kullanıcı 2026-11-22: (A) kutu-yerel eşik; A1 kapanışı `docs/KARA_KUTU_PLAN.md` §10 — final eşik 0,8566, te işletim noktası artefaktta; eski "bekliyor" satırı bayattı, düzeltildi). Bekleyen: P1 web UI (FastAPI + tek sayfa) + fraud-dışı referans tablosu + `--etiket-kolon` semantiği (CPU işi, MPS beklemez); D=128 önceliklenirse geometrik lookup kapasite adayı (aşağıdaki madde).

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

`AGENTS.md` §3'e bak: state_dict ana adları, checkpoint adlandırması, `logs/` append-only ve `_archive/` yolu.

## Yedek Altyapısı

Yedek alma/geri yükleme yönergeleri `scripts/backup_ssd.sh` ve ilgili README'dedir.
