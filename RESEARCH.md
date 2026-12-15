# RESEARCH.md — Quann-3D Tek Durum Kaynağı

> Her oturum başında okunur. Ağır log/checkpoint/kod incelemesi alan agent'larında kalır.
> Güncelleme protokolü: `AGENTS.md` §5. Dosya bütçesi: en çok 150 satır.
> Son güncelleme: 2026-12-16 00:2x — **patent v2.2 YAZILDI+built** (31 claim/5 bağımsız; [0001]=PCT/TR2026/051780, **09 Ara 2026** — makbuz esas, V2_1 notundaki "13 Ara" anlatısı düzeltildi/sebep doğrulanmadı; [0039]+abstract "100×"→16×/~1.770× açık türetimli; claim 31 (sistem) sona eklendi, numaralar kaymadı; claim 7 KORUNDU + OTDP/TD notu vekilde; C5 "bağımsız" listesi düzeltmesi; kanıt `docs/patent/DOSYALAMA_KAYDI.md` (sha256+limit tablosu: yayım 09 Haz 2028, ulusal faz 09 Haz 2029, EP 09 Tem 2029, TR geç 09 Eyl 2029); PDF 30 sayfa build_pdf.py/soffice 26.8.3.1 ile yeniden üretildi (LibreOffice reinstall tamam; Word export ön-doğrulaması birebir aynı), zip güncel; tester 10✓/0✗ (DOGRULAMA_RAPORU_v2.2.md) + bağımsız vekil-göz turu (VEKIL_GOZU_DEGERLENDIRME.md: ÖNCE DÜZELT) → 6 mekanik kusur düzeltildi (K1–K4/O1–O2; claim 31 + paragraf 289 sabit, abstract 249→139 kelime), O3/O4 vekil kararı; artık vekile gönderilebilir; patent skill'i v1.1.0 (PCT sürme + §101/Desjardins/SMED + icatçılık + ODP referansları). Önceki: 2026-12-15 23:05 — v2.2 yazım hazırlık paketi yazıldı (`docs/patent/V2_2_HAZIRLIK.md`: 5 düzeltme C1–C5 + 4 karar D1–D4 + build/doğrulama hattı; vekile gidecek sürüm v2.2, v2.1 değil); 15 Ara oturum commit'leri tamam (f0daf9b→99ad1f7, 6 commit: R12 significance, headroom rerun, esik kalibrasyon+QAT, edge latency, patent değerlendirmeleri, paper+senkron). Önceki: 10:45 — "hepsini sırayla yap" (5 karar) durumu: (1) blend-headroom — **13 Ara'da paralel oturum koşmuş ve commit'lemiş (a816b78)**: kapı hipotezi doğrulandı (entropi-dekil kazancı −0.06→+0.39 monoton), seçim tavani ~20.2-20.7 PPL, kapı vs sabit-harmanlama marjı +0.46…+0.53 VAL PPL; benim yeniden koşum s42/s43 birebir eşleşti ✓; eski "sabit-λ ablation KOŞULMADI" iddiası GERİ ÇEKİLDİ (ENTROPI §3 + Ölçülmüş Bulgular). (2) R13 homojen — **paralel oturum kuyruğu 13 Ara 13:15'ten beri koşuyor** (run_r13_s42s43_fixed.sh; R12 işaretçisini bekledi; s42 epoch 7-8/50, 08:11:40 başlangıç; s43 sırada; ~16 Ara bitişi); significance birleştirmesi = benim bekleme kuyruğum (run_r13_significance_wait.sh → significance_6seed_homogeneous.json, ~16 Ara akşamı). (4) QAT ATLANDI kayıtlı. (5) esik deploy_v2 kalibrasyonu TAMAM (esik_fraud_deploy_v2.json; sha 1c585871 bağlı; train-bütçe kuantili adayı 0.5958; te OKUNMADI — A1 final eşik + adapter geçişi = kullanıcı kararı). (3) paper TAMAM: §6.9 + §2.8 + abstract cümlesi (docs/paper_draft.md 473 satır; child çıktı doğrulandı; iki düzeltme işlendi — p-aralığı + canlı kuyruk log atfı). Önceki: 2026-12-15 08:20 — **R12 TAMAM (08:11): 6-seed significance → 6/6 işaret, seed-level Wilcoxon p=0,03125 exact(n=6), mean ΔPPL −15,96 CI95 [−16,60;−15,16] → İLK KEZ p<0,05** (`hybridgate/results/significance_6seed.json`; protokol-karışık uyarısı sürüyor — homojen düzeltmeli alt-küme 4/4; kuyruk rc:1 = JSON yazımı sonrası kozmetik print hatası, kanıt sağlam; script :355/:289 düzeltildi). Önceki: 2026-12-13 09:45 — i1 QAT denetimi + fraud patent değerlendirmesi TAMAM (Sıradaki'de; fraud adayı DİZME — aile içi claim'li); R12 1. koşu Metal crash ile DÜŞTÜ (08:59:03 başladı; 09:02-09:22 arası öldü tespit; sebep doğrulanmadı; ckpt yok → veri kaybı yok), MPS sağlık kapısı eklenip 2. koşu BAŞLADI (09:27:21; gate OK op=321.618; pytest 42✓): combined_cap s45/s46/47 düzeltmeli protokol + hybridgate eval + 6-seed significance (~48-54 saat; `logs/run_r12_seeds454647.log`; hedef: seed-level p<0.05 İLK kez ulaşılabilir — n=6 exact alt-sınır 0.031). (b) patent değerlendirmesi TAMAM → retrieval ekseni yeni başvuru DİZME (prior-art yoğun: kNN-LM+Drozdov2022+TARG/L-RAG/EDAR+Lookaside; `docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md`; 12-12 "en yüksek getirili" önerisi taramadan ÖNCEDİ → geri çevrildi §13.7). Önceki: 2026-12-13 08:45 — R10 SEÇENEK B TAMAM (tester 10✓/0✗): aynı-seed 3 kol TEST PPL baseline **83,51** / memory **85,95** / combined **83,06** → pozitif kol sinyali yok (combined −0,45 seed bandı 0,47 içinde; memory +2,44 bandedeğil ama kötü yönde) → tam kol-rerun gerekçesiz; ağırlık hybridgate+fraud'a (Sıradaki Aksiyonlar). Hybridgate s44 (3. seed) TAMAM (07:58): gated-full 67.03 (−%19.3) + 3-seed significance (3/3 işaret; per-example p 1e-53…1e-96; seed-level p=0.25, n=3'te p<0.05 imkânsız) — UYARI: 3-seed protokol-karışık (s42/s43 clip'siz eski protokol, s44_fixed düzeltmeli) → seed-eşdeğerliği sınırlı; etki (−%19-20) protokoller arası tutarlı. Önceki: 2026-12-12 01:55 — belirsizlik-kapısı ekseni KAPANDI (8/8 kart); 2026-12-12 00:16 — R10 SEÇENEK B BAŞLADI; 2026-12-11 21:55 — baseline s44_fixed 83,51; int8-edge-bench T1–T6; fraud yeniden eğitim + paper sync (0,9520).

## Bir Cümle

CloudLM, metni uzaydaki nokta bulutlarıyla temsil eder; QUANN-Cloud aynı yaklaşımı
gradyan geri yayılımı olmadan eğitmeyi araştırır.

## Canlı Runlar

(15 Ara 10:45 — 3 süreç: (a) **R13 paralel kuyruk s42_fixed eğitimi** (`run_r13_s42s43_fixed.sh` — 13 Ara 13:15, paralel oturum; MPS tek; epoch 7-8/50 @ 7628s, başlangıç 08:11:40 = R12 bitişinden 34 sn sonra; epoch 8 ~5 dk gecikti — süreç CPU %45 canlı, CPU-churn hipotezi, **sebep doğrulanmadı**; s43 sırada; ~16 Ara bitişi + eval). (b) **R13-SIG bekleme kuyruğu** (`run_r13_significance_wait.sh` — 10:41 başlangıç; "R13 SONU" işaretçisi + 4 r13 metrics beklenir → `significance_6seed_homogeneous.json`; idempotent; CPU-only). (c) **headroom yeniden koşum** — s42 ✓ birebir, s43 ✓ (310s), s44 koşuyor. esik kalibrasyonu BİTTİ (Ölçülmüş Bulgular). Not: benim `run_r13_homogeneous_s4243.sh` cobalt scriptti — MPS kapısı reddetti (kayıt: `logs/run_r13_homogeneous_s4243.log`), sonra silindi; paralel kuyruk muadeli kapsıyor.)

## Son Deneyler

| Tarih | Run | Tek satır sonuç | Ders | Log |
|---|---|---|---|---|
| 2026-12-15 | **R12 n=6 significance TAMAM** (s45/46/47 düzeltmeli protokol eğitim 13-15 Ara + hybridgate eval; kuyruk `logs/run_r12_seeds454647.log`; 2. koşu 13 Ara 09:27 → 15 Ara 08:11 ≈47 saat) | **6/6 seed gated↓:** ΔPPL −16,36/−17,04/−16,03/−16,50/−15,69/−14,14 (−%19,4/−%20,0/−%19,3/−%19,3/−%19,1/−%17,7); mean ΔPPL **−15,96** CI95 [−16,60;−15,16] (seed-bootstrap); **seed-level Wilcoxon p=0,03125 exact(n=6), stat 0,0 → proje tarihinde İLK kez p<0,05**; per-example p 6,6e-53…5,8e-198 (en zayıf s43 → en güçlü s47 z=−30,0; n≈222-230k/seed); gate_rate 0,787-0,807; τ=1,5 λ=0,3 (6/6); index 159888 (6/6); sanity 6/6 match; s47 best-val 80,77 (seed'ların en iyisi); (`hybridgate/results/significance_6seed.json` 08:11) | **Protokol-karışık uyarısı SÜRÜYOR:** s42/s43 eski protokol (ckpt'ler clip-fix b76ffe8'ten ÖNCE: 12-08/12-10), s44-47 düzeltmeli → homojen alt-küme 4/4 (n=4'te p<0,05 imkânsız; alt-sınır 0,125); tamamen homojen n=6 = OPSİYONEL s42/s43 rerun (+30-36 sa, kullanıcı kararı). Wilcoxon exact-branch düzeltmesi (2·min(geq,leq)) geçerli — p=0,03125 = 2/2^6 birim testiyle uyumlu. Kuyruk rc:1 = JSON yazımINDAN SONRA kozmetik print hatası (`relative_to` göreli/mutlak, :355) — JSON sağlam, script düzeltildi. Etki↔pure-baseline ters görünüyor (s47 pure 79,88 en iyi, Δ en küçük −14,14) — tavan etkisi yorumu ÇIKARIM (6 nokta). §13.6 bağımsız doğrulayıcı: **ONAYLI 8/8** (deleg_d3807b7a, 15 Ara 08:23 — wilcoxon exact kolunu 6 delta ile CANLI çağrıyla yeniden koşuldu → (0.0, 0.03125, 'exact(n=6)'); ckpt mtime'ları + `git show -s b76ffe8` protokol-karışıklığı teyitli; tek düzeltme: s43/s44 gated metrics adlarında 'r10' ön eki YOK — değerler birebir eşleşti). | `hybridgate/results/significance_6seed.json`; `logs/run_r12_*` |
| 2026-12-13 | R10 SEÇENEK B aynı-seed 3 kol TAMAM (memory s44_fixed 58245 s = 16,18 saat + combined_cap s44_fixed 54498 s = 15,14 saat; düzeltmeli protokol, seed 44, aynı split 158885/19865/19986; tester 10✓/0✗; kuyruk `logs/run_r10_s44_fixed.log:94` 07:41:33) | TEST PPL: baseline **83,51** (`logs/run_r10_baseline_s44_fixed.log:83`) / memory **85,95** (`logs/run_r10_memory_s44_fixed.log:81`) / combined **83,06** (`logs/run_r10_combined_cap_s44_fixed.log:82`); best val 83,84 / 86,29 / 83,43 (:69/:68/:68); non-finite 0. Δ baseline'a göre: combined −0,45 (seed bandı 0,47 İÇİNDE → sonuçsuz), memory +2,44 (bandedeğil → kötüleşme sinyali; best-val farkı da 2,45). | **Pozitif kol sinyali yok:** temiz karşılaştırmada memory kötü, combined gürültü içinde → çekirdek soru (backprop'suz eğitim iyileştiriyor mu) pozitif cevaplanmadı; tam kol-rerun onaylanacak sinyâl olmadığı için gerekçesiz. Seed bandı clip'siz baseline'lardan proxy (s42↔s43) — düzeltmeli protokol bandı ölçülmedi (tek baseline koşusu). Ağırlık → hybridgate (−%20 iki seed; s44 3. seed eval tetiklendi) + fraud (0,9520). | `logs/run_r10_*_s44_fixed.log` |
| 2026-12-12 | Belirsizlik-kapısı ekseni: A2/A3 entropi kapısı (CPU inference-only, ckpt `checkpoints/r10_200k_d64/combined_cap_s42/wiki_cloud_best.pt`, τ=5,85 nat=VAL q=.75, λ=0,3) + B2 RAG testbed (TF-IDF/2000 belge) + C2 fraud belirsizlik triage | B2 TEST (256 cloze): kapılı **72/256 EM = retrieval'sız 72/256**; retrieval 65/256 (%25,4); token-op 10.334 vs always 32.558 (−%68; `results/rag_gate_compare.json`). A3 üç kol: kapısız 72 / kapılı 73 / oracle 74; maske eşit değil → hükmü **SONUÇSUZ**, tasarruf %74,61 (`experiments/adaptive_retrieval_gate/results/ENERGY_REPORT.md`). C2 doğal test: belirsizlik lift 3,302–3,692× vs P(fraud) 4,592–67,650× (kuyruk %1–20; `fraud/results/uncertainty_triage.json:232-237`). | Retrieval tasarrufu mekanik olarak gerçek; "aynı kalitede" cloze'da maske farkı, fraud'da P(fraud) baskınlığı nedeniyle kurulamadı. Ortak `uncertainty_gate` modülü erken (`docs/research/uncertainty_gate_bridge.md`). Takip G1'de kapandı: kalibrasyon nötr, denetleyici sinyali gerçek ama deployable değil (sayılar "Sıradaki Aksiyonlar"'da). | `experiments/adaptive_retrieval_gate/`, `experiments/rag_gate_testbed/`, `fraud/results/uncertainty_triage.*` |
| 2026-12-11 | R10 baseline s44_fixed — düzeltmeli protokol (clip 0.5 backward-sonrası `training/train_wiki.py:322`, split-tohumu=44=model-tohumu `:200`; 200K/50ep MPS; 49253 s = 13,7 saat) | TEST PPL **83.51** (`logs/run_r10_baseline_s44_fixed.log:83`); best val 83.84 (:69); non-finite 0. Kıyas: clip'siz s42 85.41 (`logs/run_r10_baseline_s42.log:99`) / s43 84.94 (`logs/run_r10_baseline_s43.log:81`) → 1,43-1,90 PPL İYİ, baseline seed bandının (0,47) DIŞINDA. | Endpoint ölçümü cevaplandı: düzeltmeli protokol clip'siz baseline'dan ayrışıyor; sebep ayrıştırılmadı (clip etkisi + seed 44 birlikte değişti; probe de clip dinamiğini değiştirmiş: `logs/run_o1_probe_s44.log`). 3-seed tablosu protokol karışık → geçerli değil; KARAR NOKTASI (Sıradaki Aksiyonlar). | `logs/run_r10_baseline_s44_fixed.log` |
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
- Fraud doğal testi — 17 Eki koşusu BAYAT (denetim-düzeltmeleri öncesi): FP32 AUC-ROC 0.9451 / INT8-channel 0.9367 (`fraud/logs/run_full_scale_edge_eval.log:52-54`). Düzeltme-sonrası yeniden koşu (2026-12-11): FP32 0.9520 / INT8-ch 0.9520 (`fraud/results/edge_eval_full_scale.json`); hybrid test auc_roc 0.9544 / recall 0.7615 / precision 0.0538 / f1 0.1005; deploy paketi `fraud/results/deploy_v2/` (gerçek-INT8 artefaktları + benchmark; int8-edge-bench DEVIR girdisi). ΔAUC(ch−fp32) ≈ +1e-5 sıçramanın sebebi ayrıştırılmadı (split+month+eval birlikte indi; tek koşu → sinyâl).
- Deploy kutusu (18 Kas ONNX) mimari-port sürümü: aynı ckpt + aynı satırlarda 19 Eki kodu maks p 1,0 / 693 alarm sayarken kutu 0,9909 / 0 alarm veriyor; eşik 0,9969 kutuda geçersiz — karar bekliyor (`docs/KARA_KUTU_PLAN.md` §9, `kara_kutu/tools/port_kaniti.py`).
- Stable train-loss sıçramaları: seed=43 Epoch 3 5.6595, Epoch 5 15.2557; orijinal Epoch 4 8.1102. Her iki koşuda best checkpoint Epoch 1'de seçildi; sıçramalar TEST'e yansımadı (best-ckpt TEST 3.2131/3.2318); sebebi doğrulanmadı (`logs/run_r5_seed2_cc_stable_s43.log:211,619,1027,1237`; `logs/run_r5_cc_stable.log:211,822,1236`).
- R5 memory mekanizma farkı iki bağımsız örneğe dayanır: orijinal tohumlanmamış, seed=43 ayrı örnek olup aynı-seed tekrarı değildir (`logs/run_r5_ablate_stable_on_memorytask.log:1332`; `logs/run_r5_seed2_ablate_s43.log:982`).

- Hybridgate headroom (13 Ara, commit a816b78; VAL-only, TEST okunmadı; 15 Ara yeniden koşum: s42/s43 birebir eşleşti — deterministik): oracle-λ tavanı 47.6-48.5 vs sabit-harmanlama (λ=0.3) 67.8-69.2 vs pure 83.4-86.2 → seçim tavani ~20.2-20.7 PPL; kapı (τ=1.5) vs sabit-harmanlama marjı +0.46…+0.53 VAL PPL; ince λ-grid tepesi 0.3 (3/3); entropi-dekil: harmanlama kazancı entropiyle monoton (−0.06→+0.39; kurtarma %1.7→%42.6) → **kapı hipotezi doğrulandı**; "adaptif-λ ölü yol" = paralel oturum commit hükmü (aktarım) (`hybridgate/results/headroom_s42/43/44.json`).
- Fraud eşik deploy_v2 yeniden kalibrasyonu (2026-12-15; YALNIZ train-fold, te okunmadı): `kara_kutu/artifacts/esik_fraud_deploy_v2.json` — sha 1c585871 bağlı (f0251f9d uyuşmazlığı çözüldü); best-F2 tanı 0.9609 (A1: reddedildi kuralı); train-bütçe kuantili adayı 0.5958 (k=17757) — **BÜTÇE KAYNAĞI DOĞRULANDI: `false_alarm_audit.json` 12 Ara 00:16'da yenilenmiş (commit 63b7fa9, fraud yeniden koşumları); içerik artık düzeltmeli modelin denetimi (42125/2372258 = %1.78; eşik 0.5999 best-F2-grid), Ekim politika bütçesi (11784/4700000 = %0.25) DOSYADA YOK → aday 0.5958 yeni-denetim bütçesi kuantili; A1 kararı önce "politika bütçesi hangisi" demeli: %0.25 → k≈2507, eşik ~0.96-0.97 bandı (0.9609'da alarm 2601≈k — yaklaşık); %1.78 → 0.5958**; kalibrasyon-fold precision 0.191/recall 0.420/alarm 2601 vs eski model 0.054/0.475/10424 (düzeltmeli model 4× az yanlış alarm); eski artefakt (0.8566, f0251f9d) DEĞİŞMEDİ (`kara_kutu/runs/esik_kalibre_20261215-073313/ozet.json`).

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

- **R12 TAMAM (2026-12-15 08:11) → retrieval ekseni ilk kez istatistiksel anlamlı:** 6/6 işaret, seed-level p=0,03125, mean ΔPPL −15,96 CI95 [−16,60;−15,16] (Son Deneyler 2026-12-15 satırı; `hybridgate/results/significance_6seed.json`). Karar noktalarının durumu (2026-12-15 "hepsini sırayla yap" → UYGULANIYOR): (1) homojenleştirme — **KOŞUYOR** (paralel oturum kuyruğu 13 Ara'dan beri; benim bekleme kuyruğum significance birleştirmesini yapacak; ~16 Ara akşamı significance_6seed_homogeneous.json); (2) paper — **TAMAM** (docs/paper_draft.md §6.9:380 + §2.8:97 + 6 ref + abstract cümlesi; 473 satır; doğrulandı — p-aralığı + log atfı düzeltmeleri işlendi; homojen rerun "pending" notuyla); (3) blend-headroom — **13 Ara'da zaten ÖLÇÜLMÜŞ** (a816b78): kapı hipotezi doğrulandı, seçim tavani ~20 PPL, kapı marjı +0.5 VAL PPL — eski "sabit-λ ablation KOŞULMADI" iddiası geri çekildi (ENTROPI §3). Kullanıcı kararları kalan: A1 final eşik + esik adapter geçişi; QAT — atlandı (kayıtlı).
- **(b) Patent değerlendirmesi TAMAM (2026-12-13) → retrieval ekseni yeni başvuru DİZME:** prior-art yoğun — kNN-LM (1911.00172: formül+öz-korpus+val-tuning), Drozdov 2022 (adaptive λq), TARG/L-RAG/EDAR (entropi>τ kapısı), Lookaside-LM (açık kaynak entropi kapısı); gate_rate ~0.80 → etki büyük ölçüde harmanlamadan (sabit-λ ablation KOŞULMADI — çıkarım; **2026-12-15 DÜZELTME: headroom ile ÖLÇÜLDÜ (a816b78) — kapı marjı +0.46…+0.53 VAL PPL, harmanlama headroom'un ~%43-45'i → "ana kaynak harmanlama" artık çıkarım değil ölçüm; kapı hipotezi (entropi-dekil) doğrulandı**). Belge: `docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md` (12-12 "en yüksek getirili" önerisi taramadan ÖNCEDİ → geri çevrildi, §13.7). Başvuru yine istenirse: C2/C3 + vekil incelemesi zorunlu. Fraud açıklanabilirliği değerlendirmesi TAMAM (2026-12-13): **DİZME** — LOO v2.1 ailesinde zaten claim'li (patent_v2.md claim 25/27 + [0138]/[0144] + [0024](j); evrensel çekirdek; tabular) → yeni başvuru çift-patent çakışması, kapsam katkısı sıfır; `docs/patent/FRAUD_EXPLAIN_PATENT_DEGERLENDIRME.md` (ADIM 0'da öldü). Bu belgenin eski "v2.1 metninde YOK" iddiası DÜZELTİLDİ (ENTROPI §4.3 geri-çekme, §13.7). Kalan: aile kapsamının vekile teyidi (kullanıcı).
- **i1 QAT gate denetimi TAMAM (2026-12-13, salt-okunur; ayrıntı `docs/research/qat_gate_audit_2026-12.md`):** gate `run_qat_gate_fixed.py`'de (edge_eval'de YOK — QAT 0 hit); tek kayıt 2026-10-21 eski model + dairesel eşik; düzeltmeli modelde HİÇ koşulmamış (CKPT_IN eski ckpt'ye sabit :49). Düzeltmeli INT8-channel ΔAUC zaten +1.0e-5 → QAT kazancı beklentisi ~0 (**çıkarım** — ölçülmüş gate koşusu değil). Önkoşullar bozuk: (i) CKPT_IN sabiti, (ii) **esik_fraud.json eşiği eski sha f0251f9d'ye sabitli — deploy_v2 sha 1c585871 (eşik-model uyuşmazlığı, sebep doğrulanmadı)**, (iii) split değişimi 12-10. Karar (2026-12-15, kullanıcı "hepsini sırayla yap"): **ATLANDI** — önerilen seçenek uygulandı; düzeltmeli modelde QAT koşusu YOK (önkoşullar bozuk kaldı; ölçülmüş teyit istenirse düzelt+koş yolu açık, ~4-8 dk CPU).
- **Belirsizlik-kapısı ekseni KAPANDI (2026-12-12, 8/8 kart, tester onaylı):** kapı cloze/RAG testbed'de kalite-nötr tasarruf gösterdi (B2: 72/256 EM birebir, %25,4 frekans, `results/rag_gate_compare.json`; A3: "aynı kalite" maskesi kurulamadı → SONUÇSUZ, `experiments/adaptive_retrieval_gate/results/ENERGY_REPORT.md`), fraud'da belirsizlik P(fraud) sıralamasının altında kaldı (C2: lift 3,3–3,7× vs 67,7×), ortak `uncertainty_gate` modülü çıkarmak erken (C3: `docs/research/uncertainty_gate_bridge.md`). Takip G1 TAMAM (2026-12-12 07:57, tester onaylı — `experiments/gate_recalibration/VERIFICATION.md`): τ/λ TF-IDF yeniden kalibrasyonu nötrlüğü doğruladı — donmuş TEST 72/256 EM ama 131 çağrı vs A2'nin 65'i; gold-bağımsız denetleyici (12 inference-zamanı özellik, VAL'de donmuş; TEST etiketi seçimde kullanılmadı, `test_used_for_selection=false`) AUROC 0.8011, CI [0.7311, 0.8647], %32,8 bayrak → %41,8 hata yakalama → deployable safety-net hükmü KURULMADI; zararlı flip 0 (`experiments/gate_recalibration/results/gate_recalibration.json`). Kalan aday: free-form QA vekili — ertelendi: QA kaynağı döngüselliği (değerlendirilen LM soruları üretir) + çok-token tasarım gerekir; kullanıcı kararı.
- **R10 SEÇENEK B TAMAM (2026-12-13 07:41, tester 10✓/0✗):** aynı-seed 3 kol → TEST PPL baseline 83,51 / memory 85,95 / combined 83,06;
  combined −0,45 seed bandında (0,47 — clip'siz s42↔s43 proxy) → **pozitif kol sinyali yok**, tam kol-rerun gerekçesiz; memory +2,44 kötü yönde (tek seed).
  Sayı + log atıfları: Son Deneyler 2026-12-13 satırı. Ölü baseline s44 (`baseline_s44/`) kanıt olarak durur.
- R11 FAZ 4 TAMAM (confounder kapandı): öğrenilmiş gömme kendi geometrisine ayarlı.en iyile test 1353.19 (`logs/metrics_indexlm_phase4.json:339`) vs aynı ızgarayla random 655.68 (`:526`, faz2 yeniden üretildi) — "rastgele gömme kök neden" VE "ayarlar geometriye uymadı" hipotezleri de çürütüldü; tester tur5: 10✓/2✗ (✗'ler satır atfı). **Kapanış:** dört eksen de 655 tabanını aşmadı → kol KAPATILDI (kullanıcı kararı); commit `8bf06f4` ile `_archive/indexlm/`'ye alındı (9 Ara'da push edildi), ders bu satırda kalıcı. R11b genmetrics ölçüm katmanı TAMAM: greedy çöküşü artık ölçülebilir — faz3 rep-4 0.9259/maxrun 30, faz4 0.8657/29, faz2 0.8333/1 (`genmetrics/results/baseline_samples.json:39-40,59-60,19-20`); tester tur6 5✓/2✗ → iki ✗ düzeltildi + mini tur 5✓/1✗ (✗: DEVIR satır-sayma artifact'i, dosya newline'sız bitiyor); sayı çekirdeği + düzeltmeler bağımsız doğrulandı. Kıyas noktası hazır; kullanıcı onayı 2026-12-09 → ② `indexscale/` ölçekleme eğrisi TAMAM (50K/200K/1200k; 1.2M = §4.1 tavanı — 1.5M sızdırırdı, gerekçe `indexscale/README.md:44-49`): TEST PPL 913.30→1752.88→2462.80 monoton kötüleşti (`logs/metrics_indexscale_1200k.json:36`; tester 7✓/0✗/1 kısmi-kanıtsız) → "indeks büyüdükçe iyileşir" varsayımı çürütüldü (ders "Son Deneyler" R11c satırı). Sıradaki: kullanıcı kararı 2026-12-09 22:45 → hibrit kol seçildi; **R11d hybridgate TAMAM (23:13):** pure 84.39 → gated 73.67 (50K) → **68.03** (tam-train), tester 10✓/0✗ (ders "Son Deneyler" R11d). Sıradaki: **R11e s43 tekrarı TAMAM (2026-12-10; tester 11✓/0✗):** pure 85.03 → gated-full 67.98 (−%20.1; s42'nin −%19.4'ü ikinci seed'de tekrarlandı; ilk koşu split-tohumu kontamineti → `--split-seed` düzeltmesi `f55a54f`, ders: split tohumu = modelin eğitim tohumu; detay "Son Deneyler" R11e satırı). Kalan: (b) ③ kopya mekanizması; (c) kapı-ağır harman retrain bekliyor.
- R9/R9b iki seedlı: TEST loss Δ ego lehine her iki seed'de (s43 −0.0382, s44 −0.0921) → "tutarlı sinyâl" kurulabilir; "kanıtlandı" için ≥3. seed ve/veya anlamlılık testi gerekiyor — kullanıcı kararı.
- Geometrik lookup araştırma sorusu: 16 boyutlu uzayda 20K kelime için top-1 0.87% (dejener: 709 distinct kelime, tam test — `prototype_v2/results/lm_lookup_diag.json:6`). Adaylar: D artırma, lookup/loss değişikliği — kullanıcı kararı.
- Kara Kutu: kutu eşiği kararı ÇÖZÜLDÜ (kullanıcı 2026-11-22: (A) kutu-yerel eşik; A1 kapanışı `docs/KARA_KUTU_PLAN.md` §10 — final eşik 0,8566, te işletim noktası artefaktta; eski "bekliyor" satırı bayattı, düzeltildi). Bekleyen: P1 web UI (FastAPI + tek sayfa) + fraud-dışı referans tablosu + `--etiket-kolon` semantiği (CPU işi, MPS beklemez); D=128 önceliklenirse geometrik lookup kapasite adayı (aşağıdaki madde). **esik deploy_v2 yeniden kalibrasyonu (2026-12-15, yalnız train-fold):** `kara_kutu/artifacts/esik_fraud_deploy_v2.json` — sha 1c585871 bağlı (f0251f9d uyuşmazlığı çözüldü); best-F2 tanı 0.9609 (A1: reddedildi), train-bütçe kuantili adayı **0.5958** (k=17757, te okunmadı); kalibrasyon-fold precision 0.191/recall 0.420/alarm 2601 (eski model 0.054/0.475/10424 — düzeltmeli model 4× az yanlış alarm); eski artefakt değişmedi; **A1 final eşik + adapter geçişi = kullanıcı kararı** (ayrıntı Ölçülmüş Bulgular).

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
  `patentson/v2/NOTLAR.md`); kaynak `prototype_v2/results/`; **v2.2 YAZILDI (16 Ara, 30 sayfa, 31 claim/5 bağımsız): [0001] resmî PCT referansı (PCT/TR2026/051780, 09 Ara 2026 — makbuz esas), 100×→16×/~1.770× türetimli, claim 31 sistem eklendi, claim 7 korundu (OTDP notu vekilde); kanıt `docs/patent/DOSYALAMA_KAYDI.md`; tester turu TAMAM 10✓/0✗ (`DOGRULAMA_RAPORU_v2.2.md` — "vekile gönderilebilir"); sıradaki: vekil gönderimi (`patentson/vekil_yanit_taslak.md` v2.2'ye güncellenmeli).** Retrieval ekseni başvuru değerlendirmesi (2026-12-13): DİZME → `docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md`.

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
