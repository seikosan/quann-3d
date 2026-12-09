# RESEARCH.md — Quann-3D Tek Durum Kaynağı

> Her oturum başında okunur. Ağır log/checkpoint/kod incelemesi alan agent'larında kalır.
> Güncelleme protokolü: `AGENTS.md` §5. Dosya bütçesi: en çok 150 satır.
> Son güncelleme: 2026-12-09 23:30 — R11d hybridgate TAMAM + tester 10✓/0✗: pure 84.39 → gated-full **68.03** (−%19.4; `logs/metrics_hybridgate_gated_full.json:289`) — retrieval ekseninin ilk pozitif sinyâli; sıradaki: s43 ckpt tekrarı (eğitiliyor) + kullanıcı kararı. R11c ② indexscale çürütüldü (913→2463). R10 seed kuyruğu koşuyor (3/6).

## Bir Cümle

CloudLM, metni uzaydaki nokta bulutlarıyla temsil eder; QUANN-Cloud aynı yaklaşımı
gradyan geri yayılımı olmadan eğitmeyi araştırır.

## Canlı Runlar

| Run | Durum / PID | Başlangıç | Plan / beklenen süre | Log |
|---|---|---|---|---|
| R10 seed tekrarları (3 kol × s43/s44, 6 koşu MPS sıralı) | koşuyor / PID 74504 | 2026-12-08 19:30 | ~3.5-4 gün (s42 süreleri 12.07-14.26 saat/koşu, "Son Deneyler" R10 satırı) | `logs/run_r10_seeds4344.log` + `run_r10_<kol>_s<seed>.log` |

## Son Deneyler

| Tarih | Run | Tek satır sonuç | Ders | Log |
|---|---|---|---|---|
| 2026-12-09 | R11d hybridgate: CloudLM+entropi kapısı+indeks (CPU-only değerlendirme; R10 s42 combined+cap ckpt ep18; τ/λ yalnız VAL'de seçildi, test tek koşu; indeks yalnız train split — sızıntı kontrolü tester ✓ kod-düzeyi) | TEST PPL: pure **84.39** (`logs/metrics_hybridgate_pure_r10s42.json:68`) → gated-50K **73.67** (τ=2.0 λ=0.3, `..._gated_50k.json:289`) → gated-full-train **68.03** (τ=1.5 λ=0.3, `..._gated_full.json:289`); Δ=−16.36 (−%19.4). Aynı test (285774 örnek; split 159888/19986/19986 seed=42); gate_rate 0.765/0.801; GREEDY rep-4 0.486→0.340→0.312 (tekrar da düştü). Tester: **10✓/0✗/0 kanıtsız**. 84.39 vs R10 84.38 = belgeli değerlendirme sapması (shuffle tohumu; `hybridgate/README.md:65-67`) — aynı ölçüm DEĞİL, makalede ayrı atıflanır. | Retrieval ekseninin İLK pozitif sinyâli: ②'de "büyük indeks kötü" (913→2463) kapı altında tersine döndü (68.03 < 73.67) → retrieval tek başına değil, LM'nin emin olmadığı yerde harmanlanınca kazançlı. Tek seed/tek ckpt → "sinyâl", "kanıtlandı" değil; tekrarı: combined_cap_s43 ckpt şu an eğitiliyor (PID 3770) → bitince aynı değerlendirme CPU'da tekrarlanabilir. | `logs/run_hybridgate_driver.log` |
| 2026-12-09 | R11c indexscale ölçekleme eğrisi (indeks 50K→200K→1200k, CPU-only, seed=42, 80/10/10; 1.2M = §4.1 tavanı, gerekçe `indexscale/README.md:44-49`) | TEST PPL (aynı test: 150000 cümle/2115684 token, üç koşuda birebir split — `run_indexscale_*.log:2,25`): 50K **913.30** (`logs/metrics_indexscale_50k.json:36`) → 200K **1752.88** (`..._200k.json:36`) → 1200k **2462.80** (`..._1200k.json:36`) — monoton KÖTÜLEŞİYOR (×2.70); vocab 49786→138144→478301 (`:32`), süre 576.53/1343.25/4076.32 s (`:49`). SAMPLE distinct-2 0.863→0.9342→0.9518, rep-4 0.0081→0.0→0.0 (`:70-71`); GREEDY rep-4 0.9496/0.9306/0.9167, maxrun 30 üçünde (`:62,64`). Tester: 7✓/0✗/1 kısmi-kanıtsız ("kuyruk bitti" echo satırı log'a düşmemiş; 20:38 bitiş + süreç yok ayrı doğrulandı). | "İndeks büyüdükçe PPL iyileşir" varsayımı bu mekanizmayla (bölge-retrieval + Laplace-takipçi harman) ÇÜRÜTÜLDÜ: indeks 24 kat, PPL 2,7 kat kötü. SAMPLE üretimi sağlıklı ama teacher-force PPL kötü — iki gözlem zıt yönde; sebep DOĞRULANMADI (vocab ve çift sayısı birlikte büyüdü, ayrıştırılmadı). 200K noktası kapalı kolun 655.68'iyle kıyaslanamaz (farklı corpus). | `logs/run_indexscale_*.log` |
| 2026-12-08 | R11 indexlm "indeks+zıplama LM" Faz 0/1 (CPU-only, 200K cümle, seed=42, split 159888/19986/19986, EĞİTİMSİZ saf indeks) | Held-out TEST PPL: uniform 94897.0 / unigram 7359.90 / bigram 771.37 / trigram 689.58 (`logs/metrics_indexlm_phase0.json:16,18,19,20`; faz0 val-taraması da alpha=50 seçti, test değerleri birebir aynı `logs/metrics_indexlm_phase0_val.json:25-27`) / zıplama-faz1 **655.82** (`logs/metrics_indexlm_phase1_val.json:27`) — trigramı %4,90 geçti (Δ=33.76 PPL; tester aritmetik ✓). Hiperparametre seçimi artık kodda TAM val'de (`select_alpha`/`select_params`; SELECT satırları `logs/run_indexlm_phase{0,1}_val.log:8-12`/`:22-40`, test seçimden sonra tek koşu — tester kod-düzeyi ✓). İlk koşudaki 681.48'in seçimi test 20K alt kümesinde yapılmıştı (sızıntı; `logs/metrics_indexlm_phase1.json:25`, düzeltme notu `_archive/indexlm/README.md:53-60`). Tester turları: 8✓/1✗ → 6✓/2✗ (✗'ler atıf detayı: olmayan 20:21:48 damgası + "son satırlar değişmedi" cümlesi; sayılar etkilenmedi). Örnek üretim: gramer taklidi var, anlam kopuk (`_archive/indexlm/results/phase1_samples.txt:2`). Faz 2 (zengin zıplama: V1 konum+IDF, V2 bölge-katmanı, V3 cümle-eşiği; 16 aday TAM val): seçilen v2/top_r=8 test PPL 655.68 (`logs/metrics_indexlm_phase2.json:155`) — faz1 ile fiilen aynı (−%0,02), trigram marjı %4,92; V3 thr≥0,5 çöktü (2230.55/3901.76, `logs/run_indexlm_phase2.log:36-37`); greedy <unk> döngüsü (`_archive/indexlm/results/phase2_samples.txt`). Tester tur3: 8✓/1✗/1 kanıtsız (✗=README atıf satırı :47-50; kanıtsız=V3 nedensel atıf). Faz 3 (kök-neden testi: öğrenilmiş BPE-LM gömme, d=64, CPU; yalnız top_r tarandı, T=0.1/f_alpha/uni_mix sabit `phase3_jump.py:95-98`): test PPL **1568.25** (`logs/metrics_indexlm_phase3.json:65`) — faz2'ye +%139 (912.57 PPL), KÖTÜLEŞTİ; seçim top_r=2 val 1559.49 (`run_indexlm_phase3.log:30,33`). Probe'lar: 10-epoch loss 4. epoch'tan sonra düz (6.1654→6.1560 `:47,53`), öğrenilmiş uzay kalabalık (mean_cos 0.2035 vs rastgele −0.0005 `:42-43`), morfolojik örtüşme yok (top1 %3.70 vs %3.87) → "az eğitim" ve "parça örtüşmesi" açıklandı; greedy döngü sürdü ("ve ve ve" 8/8, `phase3_samples.txt`), desen faz2'den farklı. Tester tur4: 8✓/0✗/1 kanıtsız (kanıtsız="kalabalık uzayda softmax davranışı farklı" yorumu — ölçülmedi). Faz 4 (confounder-kapama: 17 adaylık ızgara HER İKİ gömmede birlikte; yolda payda-hatası düzeltildi — ilk koşu geçersiz, log'da `=== start` başlıklarıyla ayrık, `run_indexlm_phase4.log:26,79`; prob faz3'ü bit birebir 1559.4941 üretti `:86`): learned test **1353.19** (`metrics_indexlm_phase4.json:339`; seçim top_r=8 T=0.05 val 1345.28 `run_indexlm_phase4.log:102`) vs random test **655.68** (`:526`; faz2 yeniden üretildi, Δ=0.0027 — sebep doğrulanmadı, ölçek aynı) → learned rastgele'nin 2,06 katı kötü (+%106,4; trigramdan +%96,2); greedy döngü 8/8 sürüyor (`phase4_samples.txt`). Tester tur5: 10✓/2✗ (✗'ler satır atfı, değerler doğru). | Eğitimsiz indeks trigram tabanını %4,9 geçti (niş sinyâl, tek koşu); DÖRT eksen de 655 tabanını aşamadı: kural zenginleştirme (faz2≈faz1), gömme değişimi (faz3 +%139), birlikte seçim (faz4 learned +%106); "rastgele gömme = kök neden" VE "ayarlar geometriye uymadı" hipotezleri de çürütüldü → bu mimaride zıplama-zenginleştirme ekseni PPL kazandırmıyor; kol kapatma/commit kararı kullanıcıda. | `logs/run_indexlm_phase*.log` |
| 2026-12-08 | R10 CloudLM+MemoryBank+ego 3 kol (200K/50ep seed42, aynı split/BPE; kuyruk `logs/run_r10_cloudlm_memory.log` + rerun `run_r10_cloudlm_memory_rerun.log`) | Held-out TEST PPL: baseline 85.41 (`logs/run_r10_baseline_s42.log:99`; best val 85.26 @ep18, 43458 s = 12,07 saat) / memory 86.53 (`logs/run_r10_memory_s42.log:81`; best val 86.00 @ep21, 49156 s = 13,65 saat) / combined+cap **84.38** (`logs/run_r10_combined_cap_s42.log:82`; best val 83.76 @ep18 `:34,68`, 51319 s = 14,26 saat, 0 non-finite). combined+cap Δ−1.03 baseline, Δ−2.15 memory lehine. Orijinal kol3 ep1'de çökmüştü (loss 8.7e19→NaN, `run_r10_combined_s42.log:33843`); **sebep doğrulandı**: decay'siz T birikimi sınırsız büyüdü (|T|max 0→494, `run_r10_ego_diag.log:6551`) + geri besleme (|A| 1.67→2.73, gate ~35% batch). Düzeltme: `--ego-trace-cap 0.5` (commit `0ddcf3c`; ‖T‖≤ρ·‖M‖, patent formu korunur); 20K/5ep doğrulama: |T|max 0.217, val 1377.80 vs kontrol 1396.48 (`run_r10_ego_cap_diag.log`). | Memory tek başına kazanç yok (R4/R5 ile tutarlı, tek seed). combined+cap üç kolun önde geçti — ilk kez ego-kolu rakamları masaya katıldı; TEK seed → "sinyâl", ≥3 seed olmadan hüküm yok. Ego dersi: T-üst-sınırı olmadan CloudLM-512 ölçeğinde T sınırsız büyüdü (R9 seq modelinde aynı formül çalıştı — aktivasyon ölçeği farkı HİPOTEZ); cap döngüyü kapattı; rerun'da tek non-finite uyarı yok (0). Üç kolda da val ~ep18-21'de dibe vurdu (overfit; best-ckpt protokolü korudu). | `logs/run_r10_*.log` |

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

- R10 seed kuyruğu KOŞUYOR (`logs/run_r10_seeds4344.log:9`): 6 koşu — 3 kol × iki seed;
  s43/s44 (`training/shell/run_r10_seeds4344.sh:1`); pytest kapısı 42 passed (`logs/run_r10_seeds4344.log:7`).
  s42 sinyâli: combined+cap 84.38 üç kolun önde (`logs/run_r10_combined_cap_s42.log:82`) — tek
  seed → sinyâl; kuyruk üç seed'e taşır, ardından anlamlılık testi (R9 emsali).
  Cap düzeltmesi `0ddcf3c` (`training/shell/run_r10_seeds4344.sh:9`); epoch yarıya indirme adayı duruyor (kuyruk bitince karar).
- R11 FAZ 4 TAMAM (confounder kapandı): öğrenilmiş gömme kendi geometrisine ayarlı.en iyile test 1353.19 (`logs/metrics_indexlm_phase4.json:339`) vs aynı ızgarayla random 655.68 (`:526`, faz2 yeniden üretildi) — "rastgele gömme kök neden" VE "ayarlar geometriye uymadı" hipotezleri de çürütüldü; tester tur5: 10✓/2✗ (✗'ler satır atfı). **Kapanış:** dört eksen de 655 tabanını aşmadı → kol KAPATILDI (kullanıcı kararı); commit `8bf06f4` ile `_archive/indexlm/`'ye alındı (9 Ara'da push edildi), ders bu satırda kalıcı. R11b genmetrics ölçüm katmanı TAMAM: greedy çöküşü artık ölçülebilir — faz3 rep-4 0.9259/maxrun 30, faz4 0.8657/29, faz2 0.8333/1 (`genmetrics/results/baseline_samples.json:39-40,59-60,19-20`); tester tur6 5✓/2✗ → iki ✗ düzeltildi + mini tur 5✓/1✗ (✗: DEVIR satır-sayma artifact'i, dosya newline'sız bitiyor); sayı çekirdeği + düzeltmeler bağımsız doğrulandı. Kıyas noktası hazır; kullanıcı onayı 2026-12-09 → ② `indexscale/` ölçekleme eğrisi TAMAM (50K/200K/1200k; 1.2M = §4.1 tavanı — 1.5M sızdırırdı, gerekçe `indexscale/README.md:44-49`): TEST PPL 913.30→1752.88→2462.80 monoton kötüleşti (`logs/metrics_indexscale_1200k.json:36`; tester 7✓/0✗/1 kısmi-kanıtsız) → "indeks büyüdükçe iyileşir" varsayımı çürütüldü (ders "Son Deneyler" R11c satırı). Sıradaki: kullanıcı kararı 2026-12-09 22:45 → hibrit kol seçildi; **R11d hybridgate TAMAM (23:13):** pure 84.39 → gated 73.67 (50K) → **68.03** (tam-train), tester 10✓/0✗ (ders "Son Deneyler" R11d). Sıradaki: kullanıcı kararı 2026-12-09 → (a) s43 tekrarı SEÇİLDİ: `hybridgate/shell/wait_s43_and_eval.sh` bekleyicisi planlı (s43 "TEST TAMAM" olunca pure/gated-50K/gated-full CPU değerlendirmesini kendisi koşar; MPS'e dokunmaz, kuyrukla paralel); (b) ③ kopya mekanizması; (c) kapı-ağır harman retrain bekliyor.
- R9/R9b iki seedlı: TEST loss Δ ego lehine her iki seed'de (s43 −0.0382, s44 −0.0921) → "tutarlı sinyâl" kurulabilir; "kanıtlandı" için ≥3. seed ve/veya anlamlılık testi gerekiyor — kullanıcı kararı.
- Tamamlandı: patent v2 + v2.1 (vekil geri bildirimi düzeltmeleri, 29 sayfa; `patentson/v2/NOTLAR.md`, `patentson/vekil_yanit_taslak.md` gönderim bekliyor).
- Geometrik lookup araştırma sorusu: 16 boyutlu uzayda 20K kelime için top-1 0.87%
  (dejener: 709 distinct kelime, tam test — `prototype_v2/results/lm_lookup_diag.json:6`). Adaylar: D artırma, lookup/loss değişikliği — kullanıcı kararı.
- Kara Kutu P1: kutu eşiği kararı (A/B/C, `docs/KARA_KUTU_PLAN.md` §9) bekliyor; kullanıcı D=128'i önceliklendirirse kapasite adayı olarak ayrıca dene.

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
