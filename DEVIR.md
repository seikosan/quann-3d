---
id: devir
baslik: DEVIR — quann-3d (makine üretimi durum + sıradaki iş)
konu: [devir, handover, durum]
durum: güncel
sahiplik: koordinator
guncellendi: 2026-12-08
kunye-kaynak: otomatik (devir_yaz.py)
---

# DEVIR — quann-3d

<!-- MAKINE:BASLA -->
## Durum (makine üretti · 2026-12-08 18:12)
Bu blok elle düzenlenmez; `devir_yaz.py --repo /Users/serkankose/Documents/quann-3d` ile yenilenir.

- HEAD: a526825 patent: istem-istem on-sanat analizi v2 (patent-denetmen) — 18 istem 102/103/101 esleme, ~30 kaynak tarandi, tek-kaynak cakismasi yok; I.1/16/18 kombinasyon riski YUKSEK, I.13 INT8 paketi en guclu kanat; ilk daraltma: I.13 sinirlarini I.1'e katla
- Değişen dosya: 15 → DEVIR.md, patent-cikti/07_linter.json, patent-cikti/07_linter.md, patent-cikti/10_durum.json, patent-cikti/istemler.docx
- Kod kapısı: bulgu 0 · uyarı 0 · bilgi 0 · düzeltme planı: 0 (ayrıntı: python3 ~/.config/opencode/denetim/denetim_plan.py)
- Doküman kapısı: bulgu 0 · uyarı 0 · bilgi 2 · düzeltme planı: 0 (ayrıntı: python3 ~/.config/opencode/denetim/denetim_plan.py)
- ölçüm: === EĞİTİM DURUMU (kaynak: ham dosya) ===
- ölçüm: kaynak        : logs/run_resume_r2_fixed.log:212
- ölçüm: ham satır     : Epoch 300/300 | loss=2.5816 | ppl=13.22 | 62815s
- ölçüm: epoch         : 300/300  (100% tamamlandı)
- ölçüm: loss / ppl    : 2.5816 / 13.22
- ölçüm: geçen süre    : 62815 s = 17.45 saat
- Açık kartlar (pano yok): (belirtilmedi)
<!-- MAKINE:BITIR -->


## Sıradaki iş (ajan)

- **R10 (6 Ara) — CloudLM+MemoryBank+ego-trace birleşik model: KOD TAMAM + bağımsız doğrulama 14/14 ✓, koşu sıradaki:**
  `CloudLMWithMemory` (`cloudlm/model_memory.py`): zero-init `mem_inject` → ilk forward baseline ile bit-identical;
  state_dict farkı yalnız `memory_bank.*`/`mem_inject.*` (§3.1; `cloudlm/tests/test_model_memory.py`); ego_trace
  persistent=False (`contextcloud/memory_bank.py:132`, state_dict dışı). MemoryBank nötr modüle taşındı
  (`contextcloud/memory_bank.py`; `test_ego_trace.py` değişmeden geçiyor). `training/train_wiki.py` bayrakları:
  `--cloudlm-memory`, `--ego-trace` (ε yalnız word-CE, `training/train_wiki.py:326`; optimizer.step() sonrası no_grad
  güncelleme `:328-335` — tester doğruladı). Kuyruk `training/shell/run_r10_cloudlm_memory.sh`: 3 kol
  (baseline / +memory / +memory+ego) × seed42 × 200K/50ep (R4 argüman seti, `training/shell/run_r4_resume.sh:17-20`),
  ortak BPE (kol1 üretir → kol2/3 cp+cmp), her koldan sonra ayrı `--step test` aşaması. pytest: 72 passed (hedef
  dizinler) / 202 passed, 2 skipped (tam paket — tester'ın bağımsız koşusu).
  **Sıradaki:** experiment agent kuyruğu başlatır (MPS sıralı; beklenti ~50-62 saat, dayanak
  `training/shell/run_r4_full.sh:4` "duel ~41 saat"/2 kol); kol1 test → ilk held-out PPL; ≥3 seed + anlamlılık
  olmadan "kanıtlandı" iddiası kurulamaz (R9 emsali, `RESEARCH.md:98-100`).
- **QUANN × TabArena-Lite (5-8 Ara): TAMAM, commit `ae8f7a2c` (tabarena-bench) — detay `tabarena-bench/QUANN_KARSILASTIRMA.md` §6-§10:** QUANN
  `tabarena-bench/`'e model olarak entegre (wrapper `tabarena-bench/quann_tabular/quann_estimator.py` → motor
  `quann_cloud/src/qcloud_quann.py`); 26 config = 25 HPO + 1 default (`tabarena-bench/results/summarize_official.txt:3`).
  Koşu 55/55, 0 hata, 8x1 enforced (`tabarena-bench/results/dump_official.txt:1-2`). Sonuç: blood QUANN test'te
  kazandı (kırılgan — val'de Linear önde), anneal ağır kaybetti, QSAR atlandı
  (`tabarena-bench/results/summarize_official.txt:1-16`). Split'ler koşu anında `api_splits` çökük olduğu için
  yerelde üretildi (10x3 seed 0; MD5 `tabarena-bench/results/repro_kaniti.txt:4-7`, çapraz kontrol Δ=0 /
  4.989e-05 `tabarena-bench/results/repro_kaniti.txt:23-25`; task-31 byte-exact `tabarena-bench/results/creditg_kontrol.txt:26-49`).
  Endpoint 7 Ara'da ayağa kalktı (`tabarena-bench/results/openml_saglik_20261207.txt:6-11`); üç katmanlı doğrulama
  üç task'ta da True → rerun gerekmedi (`tabarena-bench/results/split_dogrulama_20261207.txt:5-23`); watcher
  `openml-splits-watch` (`aut_24326a69e001XD8liqlXmy7Ub9`) status=done (`tabarena-bench/results/openml_saglik_20261207.txt:14-15`).
  Bağımsız doğrulama TAMAM (`tabarena-bench/results/dogrulama_kaydi.txt:5-24`); rapor denetçisi 120/0/0/0
  (`tabarena-bench/results/gates_20261205.log:124`). **Sıradaki:** yok — QUANN-Lite kapandı; isteğe bağlı
  literal-indirme rerun'ı yalnız kullanıcı isterse açılır.
- **Patent v2 (vekilin son sürümü, 8 Ara) — TEKNİK DENETİM GEÇTİ; onaya hazır, kullanıcı kararında:**
  Barış'ın v2 PDF'i (36 s., [0001]–[0145] + 18 istem + 8 şekil) üç bağımsız turla denetlendi: tam metin
  (`docs/patent/VEKIL_V2_INCELEME.md`, commit `faacd39`) — 6/6 vekil beyanı doğrulandı, önceki 4 bulgu
  çözüldü, ~60 sayı kaynağına bağlandı, tester 12/12 ✓ / 0 ✗ / 0 KANITSIZ; şekil denetimi 8/8 ✓ ( kozmetik
  notlar aynı dosyada). İstem-istem ön-sanat analizi: `docs/patent/ISTEM_ONSANAT_ANALIZI_v2.md` (commit
  `a526825`) — tek-kaynak çakışması yok; İ.1/16/18 kombinasyon riski YÜKSEK (PointNet + Fong/Zeiler),
  İ.7 Feature Removal'a yakın; en güçlü kanat İ.13/17 INT8 dağıtım paketi (ölçülü etki 528.9→138.2 KB,
  `fraud/results/edge_eval_full_scale.json:15-16`); ilk daraltma önerisi: İ.13 sınırlarını İ.1'e katlamak.
  **Sıradaki:** (1) kullanıcı onayıyla vekile tek düzeltme F-1 (istem 17: "the point-removal effect" →
  "the result of the point-removal operation (122)") + onay bildirimi; (2) onay sonrası başvuru hazırlığı
  bu sürümden (`barisv2/CloudLM_Tarifname.pdf`); (3) `docs/patent/pct_v2/DESCRIPTION_EN_ADAY.md:98,142,230`
  hâlâ "eight fields" — filing dışı kalmalı/arşivlenmeli (N-1); (4) EPO OPS/BigQuery/USPTO API anahtarı
  yok → CPC tam-metin taraması filing öncesi vekille koordineli (ISTEM_ONSANAT_ANALIZI_v2 §5, §9).
- **prototype_v2 (Geometric Convergence v2) — TAMAM (04 Ara, kullanıcı kararı 1-2-4):** `patentson/v2/patent_v2.md` [0284]–[0289]
  gerçek sayılarla (SST-2 + WikiText-2 LM + geometric query, `prototype_v2/results/`); geo lookup dejener → patent'te
  "research challenge" (teşhis: `prototype_v2/results/lm_lookup_diag.json`). 36/36 test PASS.
  **Sıradaki:** geo lookup araştırma sorusu; Kara Kutu P1 eşiği kararı bekliyor.
- **Kara Kutu P0+P1 commit'te; Karar A1 KAPANDI (22 Kas, ölçüm):** kutu-yerel eşik = Ekim alarm bütçesinin quantili 0,8566042184829712
  (`kara_kutu/artifacts/esik_fraud.json`; üretici `kara_kutu/tools/esik_kalibre.py`). Final te geçişi (4.932.768 satır): alarm
  12.368=bütçe, TP 1.265, P 0,10228, R 0,204659 (kaynak `kara_kutu/artifacts/esik_fraud.json` — ozet.json 23 Kas silindi; DOĞRULANMADI)
  ↔ Ekim FP32 TP 1.842, FP 9.942, alarm 11.784 (`fraud/results/false_alarm_audit.json:11-13`) — TP farkının mekanizması DOĞRULANMADI;
  ayrıntı `docs/KARA_KUTU_PLAN.md` §10. 24 Kas: eğitim-fold kalibrasyonu yeniden koştu (değerler birebir aynı;
  `kara_kutu/runs/esik_kalibre_20261124-063247/ozet.json`). Web: `python3 -m kara_kutu web --port 8734`; 23 Kas browser turu artefaktı
  silindi; DOĞRULANMADI.
- **Maintenance retrain (23 Kas, cbe6609):** gerçek checkpoint + edge paketi (test AUC 0.9908 @ rerun_2026-11-23.json:229; val 0.9896 @218; eşik 0.2379 @217); bağımsız tester 1–4 & 6 ✓, 5 elle ✓ (tool vacuous)
- **P2 complaints adaptörü depoda (22 Kas):** `kara_kutu/adapters/complaints.py` + `kara_kutu/tests/test_complaints.py`; issue top-1 0,3900 ↔
  çoğunluk tavanı 0,32 = 64/200 (`docs/complaints_tavan_olcum_2026-11-22.txt:1-3`), dengeli 0,0701 (ic_rapor.md silindi; DOĞRULANMADI — kalıntı)
  — niş eval; SOTA iddiası yok. Presentasyon sözleşmesi adapter'dan mühürlenir (`kara_kutu/core/runner.py` stamp); test
  `test_presentation.py` (5) + `test_contract.py`. Kalan: fraud dışı referans tablosu + `--etiket-kolon` semantics. **Sıradaki:** aml; PLAN §10-§11.
- Borç kartı: DEVIR §Kanıt eski PCT çıplak-dosya atıfları — TAMAM (6 Ara): repo-köküne göre tam yollar (`rapor_denetle.py DEVIR.md` ile doğrulanır).
- **PCT v3 paketi hazır (20 Kas; commit `6ec8d3e`):** `docs/patent/pct_v3/filing/` 7 dosya + 8 SVG; 15 istem/3 bağımsız · 98 paragraf EN=TR ·
  kapsama 56/56 (`patent-cikti/pct/pct_v3-pct-inceleme/dogrulama.txt:2,3,10-12,14,17,18`); reviewer 7✓/1✗/0 KANITSIZ
  (`patent-cikti/pct/pct_v3-pct-inceleme/dogrulayici_tur_2026-11-20.txt`); D'nin 2 CRITICAL'ı vekil paketinde bilinçli açık
  (`patent-cikti/pct/pct_v3-pct-inceleme/vekil_paketi_pctv3_2026-11-20/03_Degisiklik_Defterleri/DEGISIKLIK_KAYDI_TARIFNAME.md:109`); >30 sayfa ücreti DOĞRULANMADI.
- **PCT v2 motor denetimi (20 Kas):** 15 ham JSON + rapor `patent-cikti/uspto/pct_v2-uspto-inceleme/motor_2026-11-20/INCELEME_RAPORU_2026-11-20.md`
  (+`KAPI_OUT_2026-11-20.txt`); doğrulayıcı 8 ✓. Öne çıkan: US `ready_to_file false`, 47 yazılı-tanım izi, opt-in 43 LOW.
- **PCT v2 paketi (19 Kas):** 15 istem, 70 paragraf, `filing/` 6 kopya; defterler `docs/patent/pct_v2/UYGUNLUK_NOTU.md` + `OLCUM_KAYITLARI.md`; kapı `patent-cikti/pct/pct_v2-pct-inceleme/kapilar.sh` çıkış 0.
- **PCT v2 anomali (kaynak doğrulanmadı):** §1 matrisi 12:09'da 12 satır, 12:14 yazımında 9 satır; süreç kanıtlanamadı → onarım üretime çevrildi: `patent-cikti/pct/pct_v2-pct-inceleme/yeniden_bolum1.py` (her künyeyi ham kaynakta açar, tutmazsa yazmaz).
- **PCT açık işler (vekil + insan):** DB taraması 3. turda yapıldı (`docs/patent/pct_v2/ON_SANAT.md:185`, arşiv `patent-cikti/pct/pct_v2-pct-inceleme/db_taramasi/`); resmî CPC/Espacenet/PATENTSCOPE, atıf ağları, X/Y/P, Rule 11.2–11.16, PCT/RO/101, ücret/vekaletname DENETLENMEDİ. Vekil olmadan başvuru yok.
- **Kapı istisnası (kullanıcı kararı):** `patent-cikti/` (üretilmiş çıktı, `.gitignore`'da) `scripts/check_docs_lines.sh`'den tek satırlık istisnayla çıkarıldı.
- **Patent final_v3 paketi (18 Kas, commit `1afc688`):** `docs/patent/final_v3/` — ISTEMLER (15/3) + TARIFNAME (237 satır) + OZET + TEKNIK_ETKI + 8 SVG + 5 DOCX/5 PDF; reviewer 71 sayı-atıf ✓. Eski `patent-cikti/basvuru_paketi` ve `docs/patent/dil` yalnız referans; `final_v3` + `son_draft.zip` dokunulmaz.
- **Vekil kararları (v3, kullanıcı tarafı):** özet uzunluğu (265 kelime), 3 bağımsız istemin birliği, iki-bölümlü kalıp tercihi — `docs/patent/final_v3/BLUS_NOTU.md` kırmızı çizgileriyle vekile götürülecek (vekil raporu §d).
- **Push BLOCKED (18 Kas, kullanıcı kararı "şimdilik push yok"):** refactor+v3 commit'leri `deneme_context_cloud` dalında yerel; GitHub 100 MB tek-dosya sınırı (`quann-3d-backup-20261028.tar.gz` 1,76 GiB, commit `e33deb7`); (a) geçmiş yeniden yazma REDDEDİLDİ; (b) Git LFS.
- Tamamlandı (17-18 Kas): CC ayrık holdout + boyut kontrollü memory + görev-sabit ablation — memory üstünlüğü kanıtlanamadı; ham sayılar Kanıt §R5 (seed=43 tekrarı, commit `51fa24a`).
- Patent paket düzeltmesi (17 Kas): (1) `docs/patent/dil/TURKPATENT_basvuru_v2.3.md:2` başlığı v2.5 diyor — gerçek v2.3 docx/`_archive`'te. (2) Üç aralık kuralı: QUANN `quann_cloud/src/qcloud_quann.py:212-228` sabit+sigma×0.82 · classic `quann_cloud/src/qcloud_weight.py:115-133` genişlet · hybrid `:172-191` daralt; "hata azalınca aralık daralıyor" kaynağı v2.3'te bulunamadı.
- **R4 duel hükmü paper'a işlendi** (0.76, 61.94/61.19 — Kanıt); patent dokümanlarında duel sayısı geçen yer kontrol edilmeli. **Fraud deploy tamam (kullanıcı onayı, commit `a52ddc1`):** paket + parity doğrulandı, tester 5/5 ✓. **R8 tamam (19 Kas):** pair-freeze 5233.4086 (`logs/run_r8_pair_freeze_only.log:12`) vs kontrol 19770.644 (`logs/run_r8_quann_pair.log:30`), tester 6/6 ✓; tekrar adayı kullanıcı kararı.

## Kanıt

### Çelişki teşhisleri (denetim turu 2, 2026-11-14)

- R1 duel token farkı: commit `e429df6` encode sonuna `<eos>` eklemeye başladı (`git show e429df6 -- cloudlm/tokenizer.py`); token sayısı 5149 (`logs/run_d32_wiki200k.log:14`) → 5354 (`:19`) — elle eklenmiş.
- Eski checkpoint'ler güncel forward'la sadık değil (814a468 pos_enc refactor; pair_mlp girdi formülü `cloudlm/model.py:61`); güncel ölçüm D32 26372.36 (`logs/run_r1_duel_repro2.log:3`) / D64 137.78 (`:6`); eski-kod hükmü D32 71.09 (`logs/run_d32_wiki200k.log:14`) / D64 73.27 (`:11`) eski kodda BİREBİR üretildi (0df8af5 worktree; `logs/run_r1_duel_oldcode.log:1,2`) — checkpoint sağlam, drift kod tarafında.
- Loader şimşi eklendi (`cloudlm/model.py` CloudLM.load_state_dict: pos_enc→pos_enc.pe + attn_proj zero-fill + uyarı); regresyon testi `cloudlm/tests/test_model.py::test_legacy_learned_pos_enc_checkpoint_loads_strictly`; tam paket o zaman "98 passed".
- contextcloud hedef sızıntısı: hedef token model girdisinde (`contextcloud/train_memory_context.py:249-263`, forward `:162-181`); stable ayrıca 10K vocab (`logs/run_contextcloud_train_stable.log:3`) → loss'lar LM metriği değildi.
- Sızıntı DÜZELTİLDİ: `contextcloud/task_utils.py` shift_target_2d/3d hedefi girdiden çıkarır; eğitim script'leri patchlendi; regresyon testleri `contextcloud/tests/test_task_utils.py`; tam paket o zaman "102 passed".
- R4 (kuyruk + disk olayı, 15 Kas): kod kilidi `logs/run_r4_full.log:2` + sha256 `:4-13`; D32 50 ep train ppl 20,66 `:79`; D64 15/50'de disk doldu (`:140` No space) — ara checkpoint'ler silindi (best/bpe/R1 korundu), resume `training/shell/run_r4_resume.sh`.
- CC global BİTTİ (16 Kas, ep 22/30 erken): best val 7.7961 (`logs/run_r4_contextcloud_global2.log:2296`); vocab 280151 `:2` (ln=12.5431).
- R4 DUEL (güncel kod): D32 61.94 `logs/run_r4_resume.log:67` · D64 61.19 `:70` · kazanan D64 Δ0.76 `:71`.
- R5 CC AYRIK HOLDOUT (17 Kas, 80/10/10 seed=42; split `train 159888 / val 19986 / test 19986` üç logda): TEST stable 3.2318
  (`logs/run_r5_cc_stable.log:1236`) · memory 9.5559 (`logs/run_r5_cc_memory.log:586`) · global 8.6610 (`logs/run_r5_cc_global.log:516`);
  vocab train-only 10000/245124/245124 (ln 9.2103/12.4095) → üçü de rastgele altında, öğreniyor.
- R5 VOCAB+BOYUT KONTROL (17 Kas): vocab=10000 rerun TEST 3.6295 (`logs/run_r5_cc_memory_v10k.log:454`; best val 3.5735 `:453`, ep10 erken durma `:448`) → 9.5559→3.6295 düşüşün baskın nedeni vocab;
  stable-boyut kontrolü (d128/ds256) TEST 3.6271 (`logs/run_r5_cc_memory_stablesz.log:894`; best val 3.5578 `:668`), Δ0.0024 → boyut önemsiz.
- R5 GÖREV-SABİT ABLATION (17 Kas, vocab 10000): TEST 3.5425 (`logs/run_r5_ablate_stable_on_memorytask.log:1332`; best val 3.4802 `:1151`);
  ayrım: görev zorluğu 0.3107 + mekanizma 0.0846 → memory kendi görevinde 0.08 kötü (tek seed) — çürük değil, üstün de değil.
- R5 SEED=43 TEKRARI (18 Kas, `51fa24a`, kod kilidi `logs/run_r5_seed2.log:2-6`): ablation 3.5581 (`logs/run_r5_seed2_ablate_s43.log:982`) ·
  memory-stablesz 3.6336 (`logs/run_r5_seed2_memory_stablesz_s43.log:631`) → mekanizma farkı 0.0755 ↔ orijinal 0.0846 korundu; stable 3.2131 (`logs/run_r5_seed2_cc_stable_s43.log:1237`);
  epoch-ort. train-loss sıçraması iki koşuda da (s43 `:619,1027` vs orijinal `logs/run_r5_cc_stable.log:822`, sebep doğrulanmadı); bağımsız tester 8/8 ✓.
- CC sızdırmasız görev sonuçları: stable best val 3.1327 (`logs/run_r4_contextcloud_stable.log:1532`); memory best val 9.4801 (`logs/run_r4_contextcloud_memory.log:550`);
  ln(10000)=9.21 — rastgele seviyesinin üstünde, neden doğrulanmadı, inceleme açık. Global ilk deneme MPS nested-tensor op eksikliğiyle öldü
  (`logs/run_r4_contextcloud_global.log` traceback); düzeltme `contextcloud/train_global_context.py:34` enable_nested_tensor=False.
- Fraud "balanced" düzeltildi: `fraud/results/full_scale_hybrid.json:6` = 130 fraud, `:7` base_rate 0.0013; kesme `fraud/src/train_quann.py:85-93`; README kod hakemliğinde düzeltildi.
- XOR: `quann_cloud/logs/xor_gate.json:5-12` quann_acc 100.0; LLM `quann_cloud/logs/full_run.log:46` = 1016.30, random `:73` = 1045.03 — FINDINGS atfı düzeltildi.

### Uzun Metin Testi — kaynak: `contextcloud/long_text_results.txt:11,15` (örneklem sayısı aynı dosyanın satır 2'sinde)

Avg loss/PPL: CloudLM 12.5740/294969.40 · PureCloudLM 12.5657/291931.32 · ContextCloudLM 12.5508/285467.06. ContextCloudLM vs CloudLM: PPL farkı 9502.34 → %3,22;
eğitim korpusundan, held-out değil; PPL ~290K mutlak değeri model/eval uyumsuzluğuna işaret edebilir (sebep doğrulanmadı).

### prototype_v2 teşhis + düzeltme (03 Ara)

- Teşhis: CPU vs MPS birebir (0.7082/0.6669/0.6505 vs 0.7098/0.6673/0.6518, 1K/3ep — DOĞRULANMADI, ham log kalmadı) → MPS sağlam; linear probe 0.6360 (DOĞRULANMADI) → encoder bilgi taşıyor; grad norm NaN yok; torch 2.11.0.
- Kök neden a: HF `nyu-mll/glue` sst2 split 67349/872/1821 (`prototype_v2/data.py:3`); eski `load_sst2` test'i dahil ediyordu → 80/10/10 bozuldu → CE crash. Fix: train+val only.
- Kök neden b: `prototype_v2/config.py:48-49` lr 3e-3, wd 0.0 (eski değişim kaydı DOĞRULANMADI). Fix c: `prototype_v2/evaluate.py:189` `ood_scores` baseline 2/3-tuple unpack.
- Overfit teşhisi (2K/500, do=0, lr=3e-3, wd=0): bs64 ep10=0.9945; bs32 ep3=0.8215 — DOĞRULANMADI (artefaktlar repoya yazılmadı) → 0.85 eşiği 3ep'te geçilemedi.
- Tam pipeline (20K/5K/2K, do=0.1, bs=64, lr=3e-3, wd=0): geo best_val=0.8544 ep10 (`prototype_v2/results/train_prototype_v2_sst2_d16t5k2.json:36-37`), test=0.8545 (`:35`),
  ood_auroc=0.5830 (`prototype_v2/results/ood_auroc.json:3`), ece=0.0523 (`prototype_v2/results/summary.json:45`), query n=1891 (`:57`), flip/rem=0.0050 (`:59`), var_inc/rem=0.0 (`:61`);
  baseline best_val=0.8682 ep6 (`prototype_v2/results/train_prototype_v2_sst2_d16t5k2_baseline.json:36-37`), test=0.8630 (`:35`), energy_auroc=0.6195 (`prototype_v2/results/summary.json:31`), ece=0.0904 (`:50`).
- pytest 36 passed (4.40s — `python3 -m pytest prototype_v2/tests/ -q`, 6 Ara yeniden koşum). Smoke 500/1ep (`prototype_v2/smoke_test.py:39`); metrik değerleri DOĞRULANMADI — kayıtlı smoke çıktısı repoda yok.

### Kod Kapısı

- `python3 ~/.config/opencode/denetim/denetim_kos.py hepsi --repo .` koş; son kayıt `~/.local/share/opencode/denetim/` altındaki JSON'da

### Patent İşleri

- PCT v2 kapısı: toplu hat 9 kapı (`patent-cikti/pct/pct_v2-pct-inceleme/KAPI_KARARI_2026-11-19.md:4`), karar kapıları 6 (`kapilar_taze.txt:45-51` "altı karar kapısı temiz"). Koşum: `bash patent-cikti/pct/pct_v2-pct-inceleme/kapilar.sh` (19 Kas 23:48, `KAPI_KARARI_2026-11-19.md:39`) →
  `kapilar_taze.txt:51-52` `SONUC: yeşil` · `CIKIS=0`; rapor kapısı 2 = yalnız uyarı (`kapilar_taze.txt:48`), ham özet `rapor_kapisi.txt:26`: `kaynakta yok 0 · ölü adres 0`.
- Doğrulayıcı turu: 3 kapanışı 27 doğru / 3 yanlış / 1 kanıtsız (`KAPI_KARARI_2026-11-19.md:48`) → üçü düzeltildi, kanıtsız madde taze koşumla kapandı (`:56`). Vekilde kalan: PCT/RO/101 talep formu + ücret + vekâletname (`:36`).