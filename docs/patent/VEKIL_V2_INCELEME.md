# Vekil Sürümü v2 — Teknik İnceleme (Birleştirilmiş)

**Tarih:** 2026-12-08 · **Belgeler:** `barisv2/CloudLM_Tarifname.pdf` (36 sayfa, [0001]–[0145] + 18 istem + özet),
`barisv2/CloudLM_Sekiller.pdf` (8 şekil). Yöntem: tam metin denetimi (bağımsız ajan) + şekil görsel denetimi
(bağımsız ajan) + ana oturum spot-check + **tester bağımsız doğrulama turu: 12/12 ✓, 0 ✗, 0 KANITSIZ** (2026-12-08).
Repo salt-okunur kullanıldı.

## HÜKÜM: Teknik onay verilebilir.

- Vekilin beyan ettiği 6 değişikliğin **6/6'sı** kod/kayıt karşılaştırmasıyla doğrulandı.
- Önceki turun 4 bulgusunun (**1×🔴, 1×🟠, 2×🟡**) dördü de çözülmüş.
- Yeni 🔴/🟠 bulgu **yok**; ~60 sayının tamamı repo dosyalarına satır düzeyinde bağlandı.
- Tek kalan madde **F-1 (🟡, biçimsel)**: istem 17'deki tek bir terimin antecedent'i — hukuki redaksiyon düzeltmesi.

## A. Vekilin 6 beyanı → 6/6 doğrulandı

| # | Beyan | Paragraf/istem | Kanıt |
|---|---|---|---|
| 1 | 12 ham alan → 13 nokta geçişi netleşti | [0129] :1044-1056 | 12 alan sayıldı; 13. özellik Day'ın ikiye bölünmesi; `fraud/src/quantize.py:34-48` (13 yuva), `fraud/src/features.py:93-95`, `manifest.json` K=13 |
| 2 | Çift girdisi boyutu netleşti | [0047] :360-368 | D+4 "bir embodiment", 3D+2 "further embodiment" ayrımı doğru; `cloudlm/model.py:63-64` (`pair_input_dim = 3D+2`), :90-91 (legacy not) |
| 3 | Maskeleme + hibrit güncelleme kuralları | [0111] :888-905, [0114] :923-934 | Kabul eşiği 1e-6 `qcloud_fraud.py:225`; pencere kuralı [0.02,0.5]/10/5/0.2/0.82 `qcloud_weight.py:245-267`; motor kuralı floor 0.02/cap 0.6 `qcloud_quann.py:59-63`; iki kuralın bilinçli ayrıldığı metinde açık (:904) |
| 4 | Kaydı bulunamayan motor örneği → koşullu sayısal örnek | [0115] :935-946 | "illustrative" etiketi + "no particular measured loss ... asserted" beyanı (:944-946); aritmetik elle doğrulandı (c=0.348235, u2≈0.062189) |
| 5 | D=128 açıklamaya + bağımlı isteme yansıdı | [0040] :303, istem 2 :1263 | "3 to 128" her iki yerde; "3 to 64" kalıntısı yok; D=128 checkpoint gerçek (`wiki_checkpoints_r2_cloud_attn_200k_d128`) |
| 6 | Sabit bulut/INT8 anlatımı mevcut ölçümlerden ayrıldı | [0104] :829-830, [0106] :850-851, [0131] :1072-1077 | Üç yerde de "executed/measured değil" hedgeleri yerinde; INT8 paket SONUCU iddiası kurulmamış; footprint sayıları (528.9/138.2 KB) `edge_eval_full_scale.json:15-16` ile birebir |

## B. Önceki tur bulgularının akıbeti → 4/4 çözüldü

| Önceki bulgu | Akıbet |
|---|---|
| 🔴 [0040] "3 to 64" ↔ D=128 çelişkisi | ÇÖZÜLDÜ — "3 to 128" (:303, :1263); kalıntı grep → yok |
| 🟠 [0115] kanıtsız sayılar (Elliptic CSV) | ÇÖZÜLDÜ — etiketli koşullu örneğe dönüştü; "Elliptic"/"CSV" metinde yok |
| 🟡 [0129] "eight fields" | ÇÖZÜLDÜ — "twelve raw transaction fields" (:1044-1045) |
| 🟡 Format artefaktları (9 paragraf + 5 istem çifti + 3 boşluk kaybı) | ÇÖZÜLDÜ — 145/145 benzersiz paragraf, çift paragraf yok, boşluk kaybı yok; görünen "çiftler" çapraz atıfmış |

## C. Kalan bulgular (tek liste — vekile iletilecek)

| ID | Önem | Bulgu | Yer | Öneri |
|---|---|---|---|---|
| F-1 | 🟡 | İstem 17 "the point-removal effect" diyor; istem 16'da bu ad yok (orada :1365 "point-removal operation (122)" var; sistem zincirinde "effect" kelimesi 0 kez geçiyor). Antecedent-basis pürüzü (112(b) riski, düşük). İstem 1'de (:1244) terim geçiyor ama sistem zinciri (17→16) bağımsız okunur | tarifname.txt:1377-1378 | "…associates **the result of the point-removal operation (122)** with a label…" |
| Ş-not1 | 🟡 | Şekil 2: 206 uçları belirsiz paralel parça (200–202'yi birleştirmiyor) | Ş2 | Kozmetik — bloklamaz |
| Ş-not2 | 🟡 | Şekil 2: 208'in geometrik betimi yok (orijinde açı çizilmemiş), yalnız kutu; [0014] cosine betimiyle karşıtlık | Ş2 | Kozmetik — bloklamaz |
| Ş-not3 | 🟡 | Şekil 4 kutu etiketi 412 "Score difference" ↔ metin/istem 7 terimi "contribution data" | Ş4 | Tercihen terim hizalama |
| Ş-not4 | 🟡 | Şekil 4 kutu etiketi 414 "Batch evaluation" ↔ metin "batch input (414)" ([0016] :115) | Ş4 | Tercihen terim hizalama |
| Ş-not5 | 🟡 | Şekil 8'de yalnız cümle kutusunun "4" kenarlığı kalın (100+200 dpi'da mevcut; PDF'de) | Ş8 | Vurgu tutarsız — bloklamaz |
| Ş-not6 | not | Şekil 1'de 120→118 bağlantısı yok; metin [0071] (:553-560) maskeli değerlendirmenin aynı reader'dan geçtiğini anlatıyor — şekil sadeleştirmesi, bulucu değil | Ş1 | Eylem gerekmez |
| N-1 | not | Eski taslak `docs/patent/pct_v2/DESCRIPTION_EN_ADAY.md:98,142,230` hâlâ "eight fields" içeriyor — v2 PDF'te düzelmiş; o dosyalar filing dışı kalmalı | repo | Arşive alınabilir |
| N-2 | not | [0138] TV≈0.407 metnin kendi beyanı gibi "yuvarlanmış farklardan" hesaplanmış (½×0.814); ham değerlerden 0.40635. Metin şeffaf | :1145-1146 | Eylem gerekmez |

## D. Şekiller (8/8)

Ş1 sistem mimarisi (100-128 zinciri [0009]/[0021]-[0026] ile birebir) ✓ · Ş2 girdi/çift geometrisi (200-212; 204 oku yönü doğru) ✓ ·
Ş3 bulut evrimi + alternatif yol (300-312) ✓ · Ş4 nokta çıkarma etkisi (402-414) ✓ · Ş5 girdi sembol→bölge (500-506) ✓ ·
Ş6 sekiz bölge + pay farkları ([0138] ile aynı sırada; repo ham verisi `complaints_scale_stability.json` yuvarlamayla birebir;
alarm 0.0117/0.0281 ↔ `e1_cmapss.json:190-191`) ✓ · Ş7 eğitim eğrisi + paket (0.9451/0.9365/0.9367, 528.9/138.2 KB, 904/704/706/708;
`edge_eval_full_scale.json:15-16,62-64` ile uyum) ✓ · Ş8 çok-cümleli pencereler (W=5/H=2 ↔ [0120]) ✓.
Not: barisv1 ile barisv2 şekil PDF'leri MD5 eşit — turlar arası şekil değişmemiş.

## E. Sayısal denetim özeti

Uygulama-örneğindeki ~60 sayının tamamı kaynağına indirildi (fraud split/AUC/paket baytları diskte birebir; pilot 827/27/0.8286;
logit 11.5→5.9; PPL 61.94/61.19 `run_r4_resume.log:67,70`; LM split/vocab/parametre/loss `run_r5_cc_stable.log`; AML 400/40/0.75;
makine sağlığı 8.46047/2.4×; bölge TV 0.407; kararlılık 0.325). "Kaynak bulunamadı" ile işaretlenen sayı YOK.
Ölçüm–hesap–embodiment ayrımı metnin her yerinde doğru kurulmuş (özellikle [0104]/[0106]/[0115]/[0131]).

## Çerçeve

Bu belge metnin **teknik doğruluğunu** denetler (her sayı gerçek, her mekanizma koda bakıyor); genişlik/öncelik stratejisi
ve hukuki redaksiyon denetiminin parçası değildir. F-1 dışındaki tüm maddeler onayı bloklamaz.
