# Fraud açıklanabilirliği (leave-one-point-out attribution) — patent uygunluk değerlendirmesi (v2.1-dışı yeni başvuru adayı)

> Durum: değerlendirme notu — yenilik, patentlenebilirlik veya hukuki kapsam hükmü DEĞİLDİR;
> son söz patent vekilindadır. Tarih: 2026-12-13. Yazan: subagent (patent değerlendirmesi).
> Tetik: kullanıcı kararı 2026-12-13 — "fraud açıklanabilirliğini v2.1-dışı yeni patent
> başvurusu olarak değerlendir". Kardeş not: `docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md`.

**Kapsam beyanı (EN ÖNCE):** Bu not akademik/web literatürü + açık kaynak uygulamaları
tarar (4 web sorgusu, 2026-12-13; §2). SİSTEMATİK patent veritabanı taraması
(USPTO/EPO/Turkpatent claim arama) YAPILMADI — o iş vekilindadir; web taraması tam
novelty araması diye sunulmaz. İç kapsam (ADIM 0) ise repo'daki MEVCUT başvuru
dosyalarından grep ile yapıldı (§0) ve sonuç belirleyicidir.

## Karar özeti (HÜKMÜ)

**YENİ BAŞVURU DİZME — aday ADIM 0'da öldü.** Leave-one-point-out (LOO) attribution
mekanizması bizde YENİ DEĞİL: aynı işlev (nokta çıkar → modeli yeniden çalıştır →
çıktı farkını katkı olarak kaydet) zaten **dört mevcut/bekleyen başvuru dosyasında**
claim'li, fraud embodiment'ı dahil:

1. `patentson/v2/patent_v2.md` (v2.1): claim 25 (`:863` — "method for explaining a
   decision"), claim 27 (`:881` — "what the output would be if a selected point were
   removed… re-running the evolution"), [0138] (`:310` — "Attribution query: remove it
   from P_0, re-run the evolution, compare"), [0144] (`:322` — counterfactual "what
   would happen if point p_k were removed"), [0208]-[0211] (`:458-464` — SHAP/LIME'a
   karşı "exact, full re-execution" ayrımı).
2. `docs/patent/evrensel/geometry_dual_use_core_v1.md` (T2 PCT): İstem 1(d) (`:198` —
   "leave-one-point-out logit-ablationı"), İstem 8 (`:227` — tek/çift-nokta maskeleme
   karşı-faktürel modül), **İstem 11 (`:235` — fraud embodiment: LOO metin +
   karşı-faktürel hatalı-uyarı denetimi + edge paket)**.
3. `docs/patent/tabular/patent_tabular_explain_v1.md`: İstem 1(d) (`:262` — "tek nokta
   çıkarıldığında skorun logit-değişimini ölçen… açıklama modülü (260)"), İstem 7
   (`:322`), İstem 19 (`:366` — kredi kartı/bankacılık).
4. `docs/patent/final_v3/ISTEMLER.md`: İstem 1(e)(i) (`:5` — "nokta çıkarma etkisi"),
   İstem 6 (`:15` — logit farkı, N+1 geçiş); `docs/patent/pct_v2/DESCRIPTION_EN_ADAY.md`
   [0052] (`:174` — removal sensitivity, non-additive, mean|contrib|×√n sıralaması —
   `fraud/results/explain_pilot.json:21,23,24`'ün birebir metni).

AynıSubject'i ayrıca dosyalamak (i) kendi bekleyen ailesiyle double-patent/çakışma
riski yaratır, (ii) hiçbir yeni kapsam eklemez. Dış prior-art da mekanizmanıngenel
hâlini örtüyor (§2-3): Occlusion-1 / LOO attribution formülü (arXiv 1711.06104,
1906.03499) + fraud-XAI açık kaynak doygunluğu (§2 #7-11).

**ÖZ-DÜZELTME (§7. kural — geri almayı belgenin İÇİNE yazma):**
`ENTROPI_GATE_PATENT_DEGERLENDIRME.md` §4.3 (satır 122-126) fraud açıklanabilirliğini
"daha güçlü aday" olarak önermişti ve "v2.1 metninde YOK (teyitli)" demişti. Bu tarama
o öneriyi GERİ ÇEVRİYOR: "v2.1'de fraud embodiment'ı yok" doğru olabilir, ama LOO
mekanizmasının kendisi v2.1'de claim'li (claim 25/27, [0138]/[0144] — yukarıda) ve
fraud embodiment'ı evrensel/tabular/final_v3/pct_v2 dosyalarında. Önceki öneri
taramadan yapılmıştı; düzeltme bu satırlarda kalıcı.

**Eski pointer doğrulaması:** "explanation = leave-one-point-out (claim 25, [0023])"
pointer'ı DOSYADAN doğrulandı: claim 25 var (`patent_v2.md:863`) ✓; [0023] var (`:66`)
AMA içeriği trajectory-based explanation — LOO attribution sorgusu [0138] (`:310`),
nokta-çıkarma counterfactual claim'i ise claim 27 (`:881`). Pointer kısmen isabetli;
doğru çapalar bunlardır.

## 1. İncelenen mekanizma (iç kaynaklar)

| Öğe | Değer / tanım | Kaynak |
|---|---|---|
| Atıf formülü | `contrib = base_logit − logit(point j maskeli)`; nokta sıfıra çekilir + maske kapatılır | `fraud/src/explain_pilot.py:93-112`; `fraud/results/explain_pilot.json:21` |
| Sıralama kuralı | `impact_score = mean_abs_logit_contrib × √count` | `fraud/results/explain_pilot.json:24` |
| Non-additivity uyarısı | "ablation sensitivity, not SHAP; pair-geometry makes contributions non-additive" | `fraud/results/explain_pilot.json:23` |
| Pilot ölçeği | 827 kayıtlık tabakalı GELİŞTİRME örneği (27 fraud; base rate 0,03265; "not the natural 4.7M population"); örnek AUC-ROC 0,8286 | `fraud/results/explain_pilot.json:6-10,32` |
| Tespit metrikleri (ayrı değerlendirme) | FP32 AUC-ROC 0,9520 (n_test 2.372.258) | `fraud/results/edge_eval_full_scale.json:59,63` |
| Hybrid test | auc_roc 0,9544; precision 0,0538 (n=100.000, 130 fraud) | `fraud/results/full_scale_hybrid.json:10,15` |
| Edge paket | deploy_v2: ONNX + int8 + quantizer + token_decoder + manifest | `fraud/results/deploy_v2/` (dizin); İstem 11 ölçümleri `geometry_dual_use_core_v1.md:235` |

Mekanizmanın çekirdek öğeleri (4-6): (E1) nokta-çıkarma + yeniden çalıştırma +
çıktı-farkı formülü; (E2) çift-geometri non-additive atıf uyarısı; (E3) √count-ağırlıklı
token sıralaması; (E4) tam-sözlük decoder ile metne çözme; (E5) karşı-faktürel
hatalı-uyarı denetimi (tek/çift maske); (E6) self-contained INT8 edge paketi
(decoder+manifest dahil).

## 2. Dış prior-art (web taraması, 2026-12-13)

Sorgular: "counterfactual explanation fraud detection survey"; "leave-one-out ablation
attribution occlusion sensitivity arXiv"; "explainable fraud detection attribution
github"; "leave-one-out feature attribution non-additive SHAP alternative".

| # | Referans | Kimlik | Örtüşme |
|---|---|---|---|
| 1 | Zeiler & Fergus (occlusion) + Ancona et al., "Towards better understanding of gradient-based attribution methods" | arXiv 1711.06104 | **Occlusion-1: tek özelliği sıfır baseline ile değiştir, çıktı farkını ölç — E1 formülü birebir**; Sensitivity-n tartışması E2 non-additivite olgusunun literatürdeki karşılığı |
| 2 | ML-LOO: Detecting Adversarial Examples with Feature Attribution | arXiv 1906.03499 | LOO formülü açıkça: φ_i = f(x)_c − f(x_(i))_c — E1 ile aynı tanım |
| 3 | Ablation Path Saliency | arXiv 2209.12459 | Ablation yolları = çıkarılabilir açıklamalar ailesi; E1'in genel hali |
| 4 | Counterfactual Explanations and Algorithmic Recourses: A Review | arXiv 2010.10596 | Counterfactual açıklama alan incelemesi (E5'in genel ailesi) |
| 5 | Robust Counterfactual Explanations: A Survey | arXiv 2402.01928 | CE sağlamlık çalışmaları |
| 6 | A Survey on the Robustness of Feature Importance and Counterfactual Explanations | arXiv 2111.00358 | Finance odaklı atıf/CE sağlamlık taraması |
| 7 | Explainable AI in Big Data Fraud Detection | arXiv 2512.16037 | **Fraud-XAI alan taraması: LIME/SHAP/CE/attention** — alanın yoğun olduğunu gösterir |
| 8 | eBay/xFraud | VLDB 2022 (Vol 15 Iss 3); github.com/eBay/xFraud | Açık kaynakfraud predictor + explainer sistemi |
| 9 | xai-fraud-detection; FraudLens; FraudDetectAI; FraudGraph-AI | github (2025 repolar) | Fraud + SHAP/GNNExplainer (arXiv 1903.03894) end-to-end uygulamalar — açık kaynak doygunluğu |

**Tarama sınırı:** 4 web sorgusu; patent veritabanı YOK (§0 kapsam beyanı). Yine de
iç kapsam bulgusu (§0) dış taramadan bağımsız olarak belirleyicidir.

## 3. Öğren-düzeyi eşleme + anti-novelty denetimi (kendi ölçümümüzden)

| Bizim öğe | Prior-art | Durum |
|---|---|---|
| E1 nokta-çıkarma → yeniden çalıştır → fark | arXiv 1711.06104 (Occlusion-1), 1906.03499 (LOO); KENDİ ailemiz: v2.1 claim 25/27, evrensel İstem 1(d), tabular İstem 1(d)/7, final_v3 İstem 1(e)(i)/6 | BİLİNİYOR + İÇ ÇAKIŞMA |
| E2 non-additive uyarısı | 1711.06104 Sensitivity-n; JMLR 26-1976 (non-additive XAI survey) | BİLİNİYOR (dürüst sınırlama = teknik özellik değil) |
| E3 √count sıralaması | istatistiksel sıralama heuristiği; patentlenebilir teknik özellik değil | ZAYIF |
| E4 tam-sözlük decoder → metin | pct_v2 [0052] (`:174`) zaten içeriyor; decoder'lı açık sistemler yaygın | BİLİNİYOR (iç claim'li) |
| E5 karşı-faktürel hatalı-uyarı denetimi | arXiv 2010.10596/2402.01928 CE ailesi; evrensel İstem 8/11, tabular İstem 1(e) İÇ ÇAKIŞMA | BİLİNİYOR + İÇ ÇAKIŞMA |
| E6 self-contained INT8 edge paket | evrensel İstem 1(e)/11, tabular İstem 1(f)/19, final_v3 İstem 9 İÇ ÇAKIŞMA | BİLİNİYOR + İÇ ÇAKIŞMA |

**Anti-novelty denetimi (ölçüm ↔ çıkarım ayrımı):**
- **0,9520 / 0,0538 açıklama iddiasını DESTEKLEMEZ:** bunlar tespit metrikleri
  (`edge_eval_full_scale.json:63`, `full_scale_hybrid.json:15`); açıklama pilotu ayrı
  ve küçük — 827 kayıtlık tabakalı geliştirme örneği, örnek AUC 0,8286
  (`explain_pilot.json:6-10,32`). Full-scale açıklama kalitesi ölçümü YOK.
- **İşaret yapısı zayıf:** `explain_pilot.json:47-112`'de 13 özelliğin tamamının
  mean_signed_logit_contrib değeri negatif (ör. Merchant City −4,08); pozitif destek
  listesi ince (top_positive count 1-80, `:316-367`). Açıklamanın gerçek fraud
  sürücüleriyle doğruluğu test edilmedi — **(çıkarım — ölçüm değil)**.
- **Ablation yok:** LOO atıfının SHAP'a üstünlüğü fraud verisinde karşılaştırılmadı;
  e5_stability (top-1 0,1025 vs bölge 0,325) AML verisinde ölçüldü
  (`final_v3/TARIFNAME.md:15-16`), fraud'da değil.
- Sonuç: "native açıklama SHAP'tan üstün" iddiası bu dosyaların hiçbirinde kurulu
  değil — zaten doğru olan da bu: iddia "ayrı açıklama modeli gerektirmez"
  (`final_v3/TARIFNAME.md:9`), o da iç ailede claim'li.

## 4. Claim adayları (başvuru yine de istenirse) + ret riski

- **C1 (geniş):** "Karar açıklaması = girdi birimini çıkar, modeli yeniden
  çalıştır, çıktı farkını kaydet" → novelty TAMEN örtük: #1-#3 birebir + kendi
  ailemiz (v2.1 claim 25/27). **Ret riski: kesin.**
- **C2 (orta):** C1 + nokta-bulut/çift-geometri omurga + decoder → evrensel İstem 1(d),
  tabular İstem 1(d), final_v3 İstem 1(e) aynı şeyi claim'liyor; examiner yolu
  Occlusion ailesi + bilinen nokta-bulut mimarisi. **Risk: çok yüksek; değer: sıfır
  (iç çakışma).**
- **C3 (dar fraud-sistem):** kimlik-bucket + karşı-faktürel audit + INT8 edge paket →
  evrensel İstem 11 (`:235`) ve tabular İstem 19 (`:366`) fraud embodiment'ını ZATEN
  içeriyor. **Risk: kesin (double-patent); değer: yok.**

Maliyet çıpası [Tahmin — teklif değil]: vekil destekli ABD provisional ~6-15 K$ bandı
(ENTROPI_GATE notuyla aynı çıpa). Beklenen değer NEGATİF: kapsam sıfır (iç çakışma) +
maliyet pozitif.

## 5. Hüküm + alternatifler

**DİZME.** Gerekçe üç katmanlı, her biri tek başına yeterli:
1. **İç kapsam (belirleyici):** mekanizma + fraud embodiment'ı dört bekleyen dosyada
   claim'li (§0). Yeni başvuru = kendi ailesiyle çakışma, yeni kapsam yok.
2. **Dış prior-art:** E1 formülü Occlusion-1/LOO literatüründe birebir (§2 #1-3);
   fraud-XAI alanı doygun (§2 #7-11).
3. **Kendi ölçümümüz:** açıklama iddiasını taşıyan full-scale ölçüm yok; pilot küçük
   ve işaretsel zayıf (§3).

**Bunun yerine (daha yüksek beklenen değer):**
1. **Doğru eylem = vekile teyit mektubu:** mevcut ailenin (v2.1 + evrensel + tabular +
   final_v3 + pct_v2) fraud LOO açıklama kapsamının yeterli olduğunu dosya:this +
   §0 satırlarıyla teyit ettirmek. Yeni başvuru değil, mevcut kapsamın denetimi.
2. **Araştırma katkısı konumlandırması:** `explain_pilot.json` + `deploy_v2/` paketi,
   "backprop'suz nokta-bulut fraud dedektöründe ayrı açıklama modeli olmadan LOO
   atıf + edge dağıtım" gösterimi olarak Niş paper/workshop bandına uygun
   (uygulama düzeyinde yenilik iddiası; tarama kapsamımızda).
3. **Defansif yayımlama:** aile dosyaları dosyalanana kadar gizlilik korunmalı
   (`geometry_dual_use_core_v1.md:293` öncelik notu); yayımlama ancak dosyalama
   sonrası düşünülebilir.
4. Kullanıcı ısrar ederse: C3 düzeyinde dar başvuru ancak vekil incelemesiyle ve
   mevcut ailedeki claim metinleri çakıştırılmadan DEĞİL. Bu not hukuki tavsiye değildir.

## Ölçüm künyesi (bu notta atıflanan sayılar)

| Ölçüm | Değer | Kaynak |
|---|---|---|
| FP32 AUC-ROC (full-scale tespit) | 0,95196 (n_test 2.372.258; base rate 0,00133) | `fraud/results/edge_eval_full_scale.json:59,63` |
| Hybrid test | auc_roc 0,9544; precision 0,05378 (n=100.000; 130 fraud) | `fraud/results/full_scale_hybrid.json:10,15` |
| Açıklama pilotu ölçeği | n=827, 27 fraud, base rate 0,03265; örnek AUC-ROC 0,8286 | `fraud/results/explain_pilot.json:6-10,32` |
| Atıf formülü / uyarı / sıralama | base−masked logit; non-additive; mean_abs×√n | `fraud/results/explain_pilot.json:21,23,24`; kod `fraud/src/explain_pilot.py:93-112` |
| İç claim çapaları | v2.1 claim 25/27, [0138]/[0144]; evrensel İstem 1(d)/8/11; tabular İstem 1(d)/7/19; final_v3 İstem 1(e)(i)/6/9; pct_v2 [0052] | §0'daki satır atıfları |
| Dış referanslar | arXiv 1711.06104, 1906.03499, 2209.12459, 2010.10596, 2402.01928, 2111.00358, 2512.16037, 1903.03894; VLDB 2022 (xFraud); github repoları (§2) | web taraması 2026-12-13 |

Bu notta yeni model/eğitim/deney yapılmadı; MPS'e dokunulmadı (R12 kuyruğu koşuyor);
`fraud/results/` ve mevcut belgeler salt-okuma.