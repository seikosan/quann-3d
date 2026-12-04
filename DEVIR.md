---
id: devir
baslik: DEVIR — quann-3d (makine üretimi durum + sıradaki iş)
konu: [devir, handover, durum]
durum: güncel
sahiplik: koordinator
guncellendi: 2026-12-05
kunye-kaynak: otomatik (devir_yaz.py)
---

# DEVIR — quann-3d

<!-- MAKINE:BASLA -->
## Durum (makine üretti · 2026-12-05 01:23)
Bu blok elle düzenlenmez; `devir_yaz.py --repo /Users/serkankose/Documents/quann-3d` ile yenilenir.

- HEAD: 91defc2 patent v2.1: vekil geri bildirimi düzeltmeleri + prototype kayıtları + zip
- Değişen dosya: 11 → patent-cikti/07_linter.json, patent-cikti/07_linter.md, patent-cikti/10_durum.json, patent-cikti/istemler.docx, patent-cikti/istemler.txt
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

- **Patent v2.1 (5 Ara) — TAMAM, vekile gönderim bekliyor:** vekil geri bildiriminin 4 maddesi
  düzeltildi (`patentson/v2/DUZELTME_NOTU_vekil_geribildirimu.md`): QUANN → türevsiz aday-kabul
  (`qcloud_quann.py:207-234`; [0175]-[0178], [0252]-[0258], FIG. 8, claim 7), Tablo 1 illüstratif +
  256×16 point head, [0224] max_dist + olasılık cümlesi, CROSS-REFERENCE yer tutucuları kaldırıldı;
  [0286] lookup tanısı kalıcı kayıtla yeniden koştu (`prototype_v2/results/lm_lookup_diag.json`:
  196,245 pozisyon / 709 distinct / en sık %14,0); Prototype_Validation_Kayitlari/ (19 dosya)
  zip'e eklendi; 29 sayfa PDF + 52 dosyalık zip yeniden üretildi; commit `91defc2`.
  **Sıradaki:** (1) `patentson/vekil_yanit_taslak.md` kullanıcı onayı → vekile gönderim;
  (2) gönderim sonrası vekilin kararları (sign-formülü alternatifi kalsın mı, CROSS-REFERENCE
  (b) onayı, olasılıklandırma embodiment'ı).
- **prototype_v2 (Geometric Convergence v2) — TAMAM (04 Ara, kullanıcı kararı 1-2-4):**
  (1) `patentson/v2/patent_v2.md` [0284]–[0289] gerçek sayılarla yazıldı (891 satır, 30 claim, 28 sayfa
  PDF/DOCX); OOD ~şans + geometric query "robustness" çerçevesi; 5 OOD varyantı raporlandı,
  cherry-picking riski [0289]'da işaretli. (2) OOD 5 varyant (shuffle/replace/heavy/char/domain=AG News):
  `prototype_v2/results/ood_auroc.json` + `lm_ood_auroc.json`.
  (4) Exp2 (WikiText-2 LM, claim 16 hiyerarşik store): `prototype_v2/lm/` — geo test_ppl=343.18
  acc=0.0087 auroc=0.7165 ece=0.9372; baseline test_ppl=318.89 acc=0.1757 auroc=0.6433 ece=0.0109
  (`results/lm_*.json`). Fallback: geo lookup zayıf (0.87% vs 17.57%) → patent'te "research challenge";
  teşhis: 151 distinct word, true-nearest %1.1 (diag_lookup.py, 3024 pozisyon). Avukat zip +
  DUZELTME_NOTU_patent_v2.md yeniden kuruldu (13:23); 36/36 test PASS. **Sıradaki:** geo lookup
  araştırma sorusu (mekanizma doğrulanmadı); Kara Kutu P1 eşiği kararı bekliyor.
- **Kara Kutu P0+P1 commit'te; Karar A1 KAPANDI (22 Kas, ölçüm):** kutu-yerel eşik = Ekim alarm
  bütçesinin quantili 0,8566042184829712 (`kara_kutu/artifacts/esik_fraud.json`; üretici `kara_kutu/`
  `tools/esik_kalibre.py`). Final te geçişi (4.932.768 satır; --hizli smoke 193423 PLAN §10'da): alarm 12.368=bütçe, TP 1.265, P 0,10228, R 0,204659 (doğrulama kaynağı: `kara_kutu/artifacts/esik_fraud.json` — runs/esik_te_20261122-193451/ozet.json 2026-11-23 kazara silindi; DOĞRULANMADI) ↔ Ekim FP32 TP 1.842, FP 9.942, alarm 11.784 (`fraud/results/false_alarm_audit.json:11-13`) — TP farkının mekanizması DOĞRULANMADI; ayrıntı `docs/KARA_KUTU_PLAN.md` §10. 24 Kas: eğitim-fold kalibrasyonu yeniden koştu (`kara_kutu/runs/esik_kalibre_20261124-063247/ozet.json`; değerler birebir aynı; artefakt `kanit_kosum` canlı yola bağlandı; 2 test skip kalır). Web: `python3 -m kara_kutu web --port 8734`; browser turu `runs/20261121-234528_fraud` — 2026-11-23 kazara silindi; DOĞRULANMADI (web turu artefaktı repo'da yok).
- **Maintenance retrain (23 Kas, cbe6609):** gerçek checkpoint + edge paketi (test AUC 0.9908 @ rerun_2026-11-23.json:229; val 0.9896 @218; eşik 0.2379 @217; synthetic /tmp yedek); bağımsız tester turu TAMAM (2026-11-23): 1–4 & 6 ✓, 5 elle ✓ (tool vacuous)
- **P2 complaints adaptörü depoda (22 Kas, teslim + kapılar):** `kara_kutu/adapters/complaints.py`
  + `kara_kutu/tests/test_complaints.py`; issue top-1 0,3900 ↔ çoğunluk tavanı 0,32 = 64/200 (`docs/complaints_tavan_olcum_2026-11-22.txt:1-3`), dengeli 0,0701 (runs/20261122-091904_complaints/ic_rapor.md 2026-11-23 kazara silindi; DOĞRULANMADI — değer kalıntı, artefakt yok) — niş eval; SOTA iddiası yok.
  Genelleştirme kartı KAPANDI (23/24 Kas): presentasyon sözleşmesi adapter'dan mühürlenir (`KosumSonucu.pozitif_etiket/negatif_etiket/skor_etiket`, stamp `runner.py`); `Gerekce.yon` → `yonu_metni(δ, pozitif)`; `ETIKET_KOLON`/`fraud_sayisi` → `pozitif_sayisi`; external HTML dichotomy-kartları + fraud-only referans paragrafı; `__main__` özet pozitif etiketiyle; test `tests/test_presentation.py` (5) + `test_contract.py`. Kalan: fraud dış referans tablosu (yalnız fraud) + `--etiket-kolon` override-over-fraud semantics. Sıradaki: aml; PLAN §10-§11.
- Borç kartı: DEVIR §Kanıt eski PCT satırlarında çıplak-dosya atıfları kalıyor (rapor_denetle
  ölü adres üretiyor) — gerçek yollar `patent-cikti/pct/pct_v3-pct-inceleme/` ve `docs/patent/pct_v2/` altında; düzelt: tam yol verme.
- **PCT v3 paketi hazır (20 Kas, commit YOK):** `docs/patent/pct_v3/filing/` 7 dosya + 8 SVG; 15 istem/3 bağımsız · 98 paragraf EN=TR · kapsama 56/56 (`patent-cikti/pct/pct_v3-pct-inceleme/dogrulama.txt:2,3,10-12,14,17,18`); reviewer 7✓/1✗/0 KANITSIZ (`dogrulayici_tur_2026-11-20.txt`); v2 sha1 künyesi kullanıcı kararıyla KABUL; D'nin 2 CRITICAL'ı açık; >30 sayfa ücreti DOĞRULANMADI.
- **PCT v2 motor denetimi (20 Kas):** 15 ham JSON + `INCELEME_RAPORU_2026-11-20.md` +
  `KAPI_OUT_2026-11-20.txt` (`patent-cikti/uspto/pct_v2-uspto-inceleme/motor_2026-11-20/`);
  doğrulayıcı tur 8 ✓. Öne çıkan: US `ready_to_file false` (başlık), 47 yazılı-tanım izi, opt-in 43 LOW.
- **PCT v2 paketi (19 Kas, untracked):** 15 istem, 70 paragraf, `filing/` 6 kopya; defterler
  `UYGUNLUK_NOTU.md` + `OLCUM_KAYITLARI.md`; kapı `kapilar.sh` çıkış 0.
- **PCT v2 anomali (kaynak doğrulanmadı):** §1 matrisi 12:09'da kuruldu, 12:14 yazımında 9 satıra
döndü; hangi sürecin yazdığını kanıtlayamadık. Onarım üretime çevrildi: `yeniden_bolum1.py` (`patent-cikti/pct/pct_v2-pct-inceleme/`) her künyeyi ham kaynakta açar, tutmazsa yazmaz.
- **PCT açık işler (vekil + insan):** DB taraması 3. turda yapıldı (`docs/patent/pct_v2/ON_SANAT.md:185`,
  arşiv `patent-cikti/pct/pct_v2-pct-inceleme/db_taramasi/`); resmî CPC/Espacenet/PATENTSCOPE, atıf
  ağları, X/Y/P, fiziksel Rule 11.2–11.16, PCT/RO/101, ücret/vekaletname DENETLENMEDİ. Vekil olmadan başvuru yok.
- **Kapı istisnası (kullanıcı kararı):** `patent-cikti/` (`.gitignore`'da üretilmiş
  çıktı) `scripts/check_docs_lines.sh`'den tek satırlık istisnayla çıkarıldı; kapı yeşil.
- **Patent final_v3 paketi (18 Kas, commit `1afc688`):** `docs/patent/final_v3/` — ISTEMLER (15/3) +
  TARIFNAME (237 satır) + OZET + TEKNIK_ETKI + 8 SVG + 5 DOCX/5 PDF; reviewer 71 sayı-atıf ✓.
  Eski `patent-cikti/basvuru_paketi` ve `docs/patent/dil` yalnız referans.
- **Vekil kararları (v3, kullanıcı tarafı):** özet uzunluğu (265 kelime), 3 bağımsız
  istemin birliği, iki-bölümlü kalıp tercihi — `BLUS_NOTU.md` kırmızı çizgileriyle
  birlikte vekile götürülecek (vekil raporu §d).
- **Push BLOCKED (18 Kas, kullanıcı kararı "şimdilik push yok"):** refactor+v3 commit'leri `deneme_context_cloud` dalında yerel; GitHub 100 MB tek-dosya sınırı (`quann-3d-backup-20261028.tar.gz` 1,76 GiB, commit `e33deb7`); (a) geçmiş yeniden yazma REDDEDİLDİ; (b) Git LFS.
- **Tamamlandı (17-18 Kas):** CC ayrık holdout (80/10/10, seed=42) üç script'e eklendi; model-boyutu
  kontrollü memory (Δ0.0024 → boyut önemsiz) + görev-sabit ablation (görev 0.31 + mekanizma 0.08) bitti —
  memory üstünlüğü kanıtlanamadı. seed=43 kuyruğu tekrarladı (commit `51fa24a`); ham TEST: 3.6336
  (`logs/run_r5_seed2_memory_stablesz_s43.log:631`) ↔ 3.5581 (`logs/run_r5_seed2_ablate_s43.log:982`) (Kanıt).
- **Patent paket düzeltmesi (17 Kas):** (1) `docs/patent/dil/TURKPATENT_basvuru_v2.3.md:2` başlığı v2.5 diyor — gerçek v2.3 docx/`_archive`'te. (2) Üç aralık kuralı: QUANN `qcloud_quann.py:212-228` sabit+sigma×0.82 · classic `qcloud_weight.py:115-133` genişlet · hybrid `:172-191` daralt; "hata azalınca aralık daralıyor" kaynağı v2.3'te bulunamadı.
- **R4 duel hükmü paper'a işlendi** (0.76, 61.94/61.19 — Kanıt); patent dokümanlarında duel sayısı
  geçen yer kontrol edilmeli. **Fraud deploy tamam (kullanıcı onayı, commit `a52ddc1`):** paket + parity doğrulandı, tester 5/5 ✓. **R8 tamam (19 Kas):** pair-freeze 5233.4086 (`logs/run_r8_pair_freeze_only.log:12`) vs kontrol 19770.644 (`logs/run_r8_quann_pair.log:30`), tester 6/6 ✓; tekrar adayı kullanıcı kararı.

## Kanıt

### Çelişki teşhisleri (denetim turu 2, 2026-11-14)

- R1 duel token farkı: commit `e429df6` encode'a `<eos>` eklemeyi getirdi
  (`git show e429df6 -- cloudlm/tokenizer.py`); token sayısı
  `logs/run_d32_wiki200k.log:14` satırında 5149; ikinci blok
  `logs/run_d32_wiki200k.log:19` satırında 5354 — elle eklenmiş
- Eski checkpoint'ler güncel forward'la sadık değil (814a468 pos_enc refactor;
  pair_mlp girdi formülü `cloudlm/model.py:61`); güncel ölçüm
  `logs/run_r1_duel_repro2.log:3` = 26372.36 (D32),
  `logs/run_r1_duel_repro2.log:6` = 137.78 (D64); eski
  `logs/run_d32_wiki200k.log:14` = 71.09 ve `logs/run_d32_wiki200k.log:11` = 73.27
  hükmü eski kodda BİREBİR yeniden üretildi (0df8af5 worktree;
  `logs/run_r1_duel_oldcode.log:1,2`) — checkpoint sağlam, drift kod tarafında
- Loader şimşi eklendi (`cloudlm/model.py` CloudLM.load_state_dict: pos_enc→pos_enc.pe
  + attn_proj zero-fill + uyarı logları); regresyon testi
  `cloudlm/tests/test_model.py::test_legacy_learned_pos_enc_checkpoint_loads_strictly`;
  tam paket `python3 -m pytest -q` → "98 passed"
- contextcloud hedef sızıntısı: hedef token model girdisinde
  (`contextcloud/train_memory_context.py:249-263`, forward `contextcloud/train_memory_context.py:162-181`);
  stable ayrıca 10K vocab (`logs/run_contextcloud_train_stable.log:3`) → loss'lar LM metriği değil
- Sızıntı DÜZELTİLDİ: `contextcloud/task_utils.py` shift_target_2d/3d hedefi girdiden
  çıkarır; eğitim script'leri (train_stable/train_memory_context/train_global_context)
  patchlendi; regresyon testleri `contextcloud/tests/test_task_utils.py` altına eklendi;
  tam paket `python3 -m pytest -q` → "102 passed"
- R4 kuyruğu BAŞLADI: kod kilidi HEAD `logs/run_r4_full.log:2` + sha256'lar
  `logs/run_r4_full.log:4-13`; D32 eğitim satırı `logs/run_r4_full.log:16`
  (Vocab=20000, Device=mps, Epochs=50); pid 85691 (başlatma çıktısı, bu oturum)
- R4 DİSK OLAYI (15 Kas): D32 50 ep tamamlandı (train ppl 20,66 —
  `logs/run_r4_full.log:79`); D64'ün son tam epoch kaydı
  15/50 — `logs/run_r4_full.log:116`; kayıt anında disk doldu
  (`logs/run_r4_full.log:140` civarı traceback: No space left on device); kullanıcı onayıyla R2
  n20_v2/n20 epoch checkpoint'leri + R4 ara epoch'leri silindi (best/bpe/json,
  R4 d32 epoch50 ve tüm R1 dizinleri korundu); boş alan 19Gi → 123Gi
  (`df -h /System/Volumes/Data`); resume `training/shell/run_r4_resume.sh`
  15 Kas 23:00'de başladı (`logs/run_r4_resume.log` Resume satırı)
- CC global BİTTİ (16 Kas, erken durdurma epoch 22/30): best val loss —
  `logs/run_r4_contextcloud_global2.log:2296` satırında 7.7961; vocab —
  `logs/run_r4_contextcloud_global2.log:2` satırında 280151
  (ln=12.5431, hesap bu oturumda) → öğreniyor. "memory rastgele üstü" iddiası
  referans vocab yanlıştı (memory vocab 280151, ln=12.5431; 9.4801 altında)
- R4 DUEL SONUCU (güncel kod): D32 heldout_PPL 61.94 — `logs/run_r4_resume.log:67`
  ; D64 heldout_PPL 61.19 — `logs/run_r4_resume.log:70`
  ; kazanan D64, delta 0.76 — `logs/run_r4_resume.log:71`
- R5 CC AYRIK HOLDOUT (17 Kas, 80/10/10 seed=42; split üç logda da
  `Split: train 159888 / val 19986 / test 19986`): TEST loss stable 3.2318 —
  `logs/run_r5_cc_stable.log:1236`; memory 9.5559 — `logs/run_r5_cc_memory.log:586`; global
  8.6610 — `logs/run_r5_cc_global.log:516`
  ; vocab artık train-only: 10000 / 245124 / 245124; ln(245124)=12.4095 ve
  ln(10000)=9.2103 (hesap bu oturumda) → üçü de rastgele altında, öğreniyor
- R5 MEMORY VOCAB=10000 KONTROLLÜ RERUN (17 Kas): vocab stable ile birebir aynı (eşitlik
  kontrolü bu oturumda True); TEST loss 3.6295 — `logs/run_r5_cc_memory_v10k.log:454`; best val
  3.5735 — `logs/run_r5_cc_memory_v10k.log:453`; son epoch 10'da erken durdurma —
  `logs/run_r5_cc_memory_v10k.log:448`
  ; hüküm: 9.5559→3.6295 düşüşün baskın nedeni vocab boyutu; stable'a kalan
  ~0.4 fark model boyutu (d_model 64 vs 128) + görev farkıyla karışık
- R5 MEMORY STABLE-BOYUTU KONTROLÜ (17 Kas, d_model 128 d_sentence 256,
  vocab stable ile eşitlenmiş): TEST loss 3.6271 —
  `logs/run_r5_cc_memory_stablesz.log:894`
  ; best val 3.5578 ep 15 — `logs/run_r5_cc_memory_stablesz.log:668`
  ; küçük boyutlu koşuya (3.6295) göre Δ0.0024 → boyut farkı önemsiz; stable'a
  kalan ~0.4 görev zorluğu + mekanizma karışımı, tek başına mekanizma kusuru
  iddiası YOK (ayrım için görev-sabit ablation gerekir)
- R5 GÖREV-SABİT ABLATION (17 Kas, stable pencere/bulut mekanizması memory
  görevinde, vocab 10000, reçete memory ile birebir): TEST loss 3.5425 —
  `logs/run_r5_ablate_stable_on_memorytask.log:1332`
  ; best val 3.4802 ep 26 — `logs/run_r5_ablate_stable_on_memorytask.log:1151`
  ; ayrım: görev zorluğu 0.3107 (3.5425−3.2318) + mekanizma 0.0846
  (3.6271−3.5425) (hesap bu oturumda); memory mekanizması kendi görevinde
  pencere/bulut'tan 0.08 kötü (tek seed) — çürük değil, üstün de değil
- R5 SEED=43 TEKRARI (18 Kas, bağımsız ikinci örnek; commit `51fa24a`, kod kilidi `logs/run_r5_seed2.log:2-6`): TEST ablation 3.5581 — `logs/run_r5_seed2_ablate_s43.log:982`; memory-stablesz 3.6336 — `logs/run_r5_seed2_memory_stablesz_s43.log:631` → mekanizma farkı 0.0755 ↔ orijinal 0.0846 (yön+büyüklük korundu); stable kontrolü 3.2131 — `logs/run_r5_seed2_cc_stable_s43.log:1237` vs 3.2318 (Δ0.0187); orijinal checkpoint'ler korundu (yalnız `*_s43_best.pt` yazıldı); tekrarlanan epoch-ort. train-loss sıçraması iki koşuda da var (s43 5.66/15.26 — `logs/run_r5_seed2_cc_stable_s43.log:619,1027`; orijinal 8.11 — `logs/run_r5_cc_stable.log:822`), best ckpt ikisinde de ep 1, TEST'e yansımadı, sebep doğrulanmadı. Bağımsız tester turu: 8/8 ✓
- CC sızdırmasız görev sonuçları: stable Best val loss 3.1327 —
  `logs/run_r4_contextcloud_stable.log:1532`
  ; memory Best val loss 9.4801 — `logs/run_r4_contextcloud_memory.log:550`
  ; ln(10000)=9.21 rastgele seviyesinin üstünde — neden doğrulanmadı, inceleme açık
  ; global ilk denemede MPS nested-tensor op eksikliğiyle öldü
  (`logs/run_r4_contextcloud_global.log` traceback); düzeltme
  `contextcloud/train_global_context.py:34` enable_nested_tensor=False;
  yeniden koşu CANLI — pid 33076 (başlatma çıktısı, bu oturum)
- Fraud "balanced" düzeltildi: `fraud/results/full_scale_hybrid.json:6` = 130 fraud,
  `fraud/results/full_scale_hybrid.json:7` = base_rate 0.0013; kesme
  `fraud/src/train_quann.py:85-93`; README kod hakemliğinde düzeltildi
- XOR: `quann_cloud/logs/xor_gate.json:5-12` içinde quann_acc 100.0; LLM'de
  `quann_cloud/logs/full_run.log:46` = 1016.30, random
  `quann_cloud/logs/full_run.log:73` = 1045.03 — FINDINGS atfı düzeltildi

### Uzun Metin Testi — kaynak: `contextcloud/long_text_results.txt:11,15` (örneklem sayısı aynı dosyanın satır 2'sinde)

Avg loss/PPL: CloudLM 12.5740/294969.40 · PureCloudLM 12.5657/291931.32 · ContextCloudLM 12.5508/285467.06.
ContextCloudLM vs CloudLM: PPL farkı 9502.34 → %3,22; eğitim korpusundan, held-out değil;
PPL ~290K mutlak değeri model/eval uyumsuzluğuna işaret edebilir (sebep doğrulanmadı).

### prototype_v2 teşhis + düzeltme (03 Ara)

- Teşhis (özet): CPU vs MPS birebir (0.7082/0.6669/0.6505 vs 0.7098/0.6673/0.6518, 1K/3ep) → MPS sağlam;
  linear probe (frozen encoder) 0.6360 (ep3) → encoder bilgi taşıyor; grad norm NaN yok; torch 2.11.0
- Kök neden a: HF `nyu-mll/glue` sst2 test split 1821×label=−1 (GLUE holdout); eski `load_sst2` test'i dahil ediyordu → 80/10/10 bozuldu → CE crash. Fix: `prototype_v2/data.py` `load_sst2` train+val only
- Kök neden b: `prototype_v2/config.py` lr 1e-3→3e-3, wd 0.01→0.0 (eski ayarlar overfit için konservatif)
- Fix c: `prototype_v2/evaluate.py:163` baseline `ood_scores` unpack (2/3-tuple)
- Overfit (2K/500, do=0, lr=3e-3, wd=0): bs64 ep3=0.7750 ep4=0.9065 ep10=0.9945; bs32 ep3=0.8215; bs16 ep3=0.7980 → 0.85 eşiği 3ep'te geçilemedi
- Tam pipeline (20K/5K/2K, do=0.1, bs=64, lr=3e-3, wd=0): geo best_val=0.8544 (ep10) test=0.8545 ood_auroc=0.5830 (5 varyant ort; results/ood_auroc.json) ece=0.0523 query(n=1891) flip/rem=0.0050 var_inc/rem=0.0; baseline best_val=0.8682 (ep6) test=0.8630 energy_auroc=0.6195 ece=0.0904
- pytest 23/23 PASS (1.50s); smoke PASS (test_acc=0.5300 ood_auroc=0.5241 ece=0.0436, 500/1ep)

### Kod Kapısı

- `python3 ~/.config/opencode/denetim/denetim_kos.py hepsi --repo .` koş; son kayıt `~/.local/share/opencode/denetim/` altındaki JSON'da

### Patent İşleri

- PCT v2 kapısı (9 kapı, 6 KARAR): `bash patent-cikti/pct/pct_v2-pct-inceleme/kapilar.sh`
  → `kapilar_taze.txt:51` `SONUC: yeşil` · `:52` `CIKIS=0` (koşum 2026-11-19 23:48); rapor kapısı
  `2` = yalnız uyarı (`rapor_kapisi.txt:26`: `kaynakta yok 0 · ölü adres 0`). Doğrulayıcı turu 3
  kapanışı `27 ✓ / 3 ✗ / 1 KANITSIZ` → üçü düzeltildi, KANITSIZ taze koşumla kapandı
  (`patent-cikti/pct/pct_v2-pct-inceleme/KAPI_KARARI_2026-11-19.md` son bölüm). Vekilde: RO/101+ücret.
