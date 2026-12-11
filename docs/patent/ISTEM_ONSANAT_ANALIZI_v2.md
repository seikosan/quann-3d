# İSTEM ÖN-SANAT ve UYGUNLUK ANALİZİ — v2 Tarifnamesi (18 istem)

**Tarih:** 2026-12-08 · **Belge:** `barisv2/CloudLM_Tarifname.pdf` (36 sayfa; metin çıkarması
`/private/var/folders/.../opencode/barisv2/tarifname.txt`, 1436 satır; istemler :1212–1436).
**Durum:** ÖN TASLAK — hukuki hüküm içermez; tüm değerlendirmeler **vekil/denetmen görüşüne** esastır.
Teknik içerik yeniden denetlenmedi (geçtiği kapı: `docs/patent/VEKIL_V2_INCELEME.md`, tester 12/12 ✓).

## 0. Ne yaptık (sade dil)

Bu 18 maddelik patent talebini, başvurudan önce üç eksende taradık: (1) her maddenin önümüze
çıkabilecek en yakın eski yayın/patentleri, (2) ABD ve Avrupa'daki başlıca ret gerekçeleri
(buluş niteliği, netlik, aşikârlık), (3) maddeler arası biçimsel tutarlılık. Sonuç: tek bir
birebir çakışma bulunamadı; fakat bilinen araştırma hatları (nokta bulutu sınıflandırma,
"kaldır ve açıkla" açıklama yöntemi, gradyansız optimizasyon ailesi) bağımsız maddelere
komşu. İki güçlü teknik kanat (kantitatif dağıtım paketi + aynı model üzerinde açıklama) ve
tek kesin biçimsel kusur (İstem 17, F-1) tespit edildi. Ayrıntı aşağıda; karar vekile ait.

## 1. Yöntem ve kısıtlar (dürüstlük beyanı)

**Bu oturumda GERÇEKTEN koşulan kaynaklar:**

| Kaynak | Durum | Kanıt |
|---|---|---|
| Google Patents (SerpApi) `search_patents_google` | ✓ hazır; free plan, 204 arama kaldı, bu ay 46 kullanılmış (`check_google_patents_status` çıktısı) | ~15 sorgu koştu |
| Patent-dışı edebiyat `search_non_patent_literature` | ✓ yanıt verdi (arXiv/OpenAlex/Semantic Scholar) | ~15 sorgu |
| `search_patent_law` (US/EPO) + `search_mpep` | ✓ MPEP/EPC/Guidelines alıntaları | §3, §5'te kullanıldı |
| `review_patent_claims` | ✓ 18 istem + (16+17) alt-kümesi | §4 |
| `check_formalities` | ✓ başlık+özet+çizim beyanı | §4 |
| EPO OPS `search_epo_patents` | ✗ **arama yapılmadı (anahtar yok)** — "EPO OPS credentials not configured" (`check_epo_api_status`) | EPO tam-metin/CPC taraması YOK |
| Google BigQuery `search_patents_bigquery` | ✗ **arama yapılmadı (proje yok)** | CPC-yönlü tam-metin YOK |
| USPTO API `search_uspto_api` | ✗ **arama yapılmadı (anahtar yok)** — "No USPTO API key found" | USPTO tam-metin YOK |

**Kısıtlar:**
1. **Başvuru/öncelik tarihi depoda yok** (`karsilastirma_EGO_vs_quann3d_2026-12-05.md:92,131`:
   "quann v1/v2 başvuru/filing tarihleri depoda BULUNAMADI"). Dolayısıyla tüm "X'ten önce"
   eşikleri belirsiz; **bulunamadı ≠ yok**.
2. Google Patents sorguları anahtar-kelime tabanlı; CPC kısıtlı (G06N3/G06K9/G06V20) tam-metin
   araması bu oturumda yapılamadı (yukarıda ✗).
3. `review_specification` **koşulmadı**: 1436 satırlık tarifname metni araç parametresi olarak
   aktarılamadı. Bunun yerine destek (support) denetimi grep ile satır-atıflı yapıldı (§4).
4. `check_formalities`'te specification parametresi verilmediği için üç kontrol atlandı —
   **atlananlar aynen:** `sections`, `drawing_references`, `figure_numeral_coverage`
   (gerekçe çıktıda: "no specification supplied").
5. `review_patent_claims` çıktısında atlanan kontrol yok: `checks_skipped: []`
   (koşulanlar: `antecedent_basis, definiteness, subjective_terms, internal_references, structure`).
6. Risk ifadeleri nicel yüzde içermez; yalnız YÜKSEK/ORTA/DÜŞÜK.
7. Teknik etki sayıları yalnız ölçülmüş kaynaklardan: `fraud/results/edge_bench_deploy_v2.json`
   (`artifacts.model_onnx_kb: 548.4`) + `fraud/results/edge_bench_real_int8.json`
   (`static.kb: 190.7`, `dynamic.kb: 175.5`), `fraud/README.md:135,146-147`.

## 2. İstem × ön-sanat tablosu

Risk = tek başına inceleme riski; §101/COMVIK detayı §3'te. Kimlikler §6'da ✓/KANITSIZ künyeli.

| # | Konu (tarifname.txt) | En yakın bilinenler | 102/103 | §101/COMVIK | Not |
|---|---|---|---|---|---|
| 1 | Bağımsız yöntem: metin/tablo → nokta bulutu → çift-geometri → set temsilcisi → reader + aynı modelle açıklama (:1215-1262) | PointNet (✓); Feature Removal (✓); Fong (✓); Zeiler (✓); Insilico US20250182858A1 (✓) | YÜKSEK | ORTA | Kombinasyon hedefi (§5-A) |
| 2 | D ∈ [3,128] (:1263) | PointNet boyut seçimi serbest | DÜŞÜK | — | Tek başına koruma zayıf |
| 3 | Fark vektörü + Evklid norm + kosinüs (:1265-1268) | EdgeConv DGCNN (devralınan, KANITSIZ); Siemens fark-vektör ailesi (✓, komşu alan) | ORTA | — | :346-361 destek ✓ |
| 4 | Paylaşımlı f/g, tüm sıralı çiftler her iki yön (:1270-1274) | EdgeConv (devralınan) | ORTA | — | |
| 5 | Geçerlilik maskesi + maskenin kaldırma sırasında güncellenmesi (:1276-1279) | Maskeleme klasik; maskenin yeniden koşumu Feature Removal ailesine yakın | ORTA | — | :381-388 destek ✓ |
| 6 | Maks+ortalama havuzlama, geçerli-çift sayısına normalizasyon (:1281-1285) | PointNet maks-havuzlama (✓); ort-variante fark | ORTA | — | İkili savunma halkası |
| 7 | Nokta-kaldırma etkisi + katkı verisi e(k)=s(P)−s(P_k) (:1287-1291; tarifname:564) | **Feature Removal arXiv:2011.03623 (✓) — birebir aile** | YÜKSEK | ORTA | LITERATUR_TARAMASI.md:41 "YÜKSEK" |
| 8 | N+1 varyant aynı oturumda batch (:1293-1295) | Occlusion batch değerlendirme (Zeiler ✓, Fong ✓) | ORTA | — | |
| 9 | Çözümleme tablosuyla etiket + işaretli etki (:1299-1301) | Feature Removal (✓) + etiket eşleme | YÜKSEK-ORTA | — | |
| 10 | KMeans + sembol frekansı ile bölge adı (:1303-1306) | KMeans klasik; sembol-frekanslı adlandırma farklılaştırıcı | DÜŞÜK-ORTA | — | :625-770 destek ✓ |
| 11 | Bölge-payı TV mesafesi (:1308-1312) | TV metrik klasik; formül tarifname:731'de | DÜŞÜK (metrik) | — | Destek ✓ (:715,:722,:731) |
| 12 | Ortaya çıkan bölge işareti (:1314-1316) | Drift/OOD tespiti klasik (LITERATUR:39 "YÜKSEK kavramsal") | ORTA | — | Destek ✓ (:746-747) |
| 13 | INT8 + dağıtım paketi + ortak sürüm + aynı çıkarım oturumu (:1318-1322) | Kantitasyon klasik; **paket+sürüm+oturum bileşimi farklılaştırıcı** | DÜŞÜK-ORTA | **GÜÇLÜ** | Ölçülü etki: 548.4→190.7 KB (deploy_v2) |
| 14 | Hibrit eğitim: backprop + gradyansız aralık taraması (:1324-1330) | SPSA/zeroth-order/ES ailesi (devralınan B18-B21); ES/CEM komşuları (onsanat:56-68); doğrudan metin=nokta-bulutu patent eşleşmesi YOK (onsanat:78) | ORTA | YÜKSEK-ORTA | Destek ✓ [0111] :869-880 birebir |
| 15 | Çok cümleli pencereli durum (:1332-1336) | Kayan pencere klasik | DÜŞÜK | — | Terminoloji notu §4 |
| 16 | Bağımsız sistem (aynı muhteva) (:1341-1372) | İstem 1 ile aynı | YÜKSEK | ORTA | F-1'in mirasçısı |
| 17 | Sistem INT8 paketi (:1373-1378) | İstem 13'ün sistem aynası | DÜŞÜK-ORTA | GÜÇLÜ | **F-1 kusuru burada** |
| 18 | Bağımsız CRM (:1380-1408) | İstem 1 aynası; "non-transitory CRM"Alice Step 2'de standart | YÜKSEK | ORTA | |

Bağımlılık haritası: 2→1, 3→1, 4→1, 5→1, 6→5, 7→6, 8→7, 9→7, 10→1, 11→1, 12→11, 13→7, 14→1,
15→1, 17→16. (istem metinlerinden okundu; :1263-1336, :1373.)

## 3. §101 (US) ve COMVIK (EPO) çerçevesi

**Yalnız bu oturumki araç alıntıları:**

- **MPEP 2106.04** (mpep-2100.pdf s.27): "The mere inclusion of a judicial exception such as a
  mathematical formula ... in a claim means that the claim 'recites' a judicial exception under
  Step 2A Prong One. However, mere recitation of a judicial exception does not mean that the claim
  is 'directed to' that judicial exception..."
- **MPEP 2106.04(a)(1)** (s.29): insan zihninde koşulabilen formül → "mathematical concepts" +
  "mental processes" grupları.
- **MPEP 2106.05** (s.62): Step 2B — ek öğeler "significantly more" mu?
- **MPEP 2106.05(d)** (s.74): ek öğe "well-understood, routine, conventional activity" ise
  tek başına yeterlilik sağlamaz.
- **MPEP 2106.05(f)** (s.79): "...an abstract idea on a generic computer, does not integrate the
  abstract idea into a practical application in Step 2A Prong Two or add significantly more in
  Step 2B, similar to how the recitation of the computer in the claim in Alice amounted to mere
  instructions to apply the abstract idea..."
- **EPO Guidelines G-II-1** (`search_patent_law` EPO): "...claims may also comprise 'non-technical
  features'... Inventive step of claims comprising such a mix of technical and non-technical
  features is assessed using the COMVIK approach (G-VII, 5.4)."
- **EPO Guidelines G-VII-6**: "...('COMVIK approach', T 641/00, G 1/19)... a feature... that
  contributes only to solving a non-technical problem" buluş basamağını destekleyemez.
- **EPC Art. 52(2)(c)** + Guidelines G-II-15: bilgisayar programları "such" olarak hariç;
  "the exclusion does not apply to computer programs with technical character."

**Uygulama (bulgu, hüküm değil):**
- İstem 1(a)-(e) unsurları (projeksiyon, set temsilcisi, skor farkı) matematiksel ilişkiler
  içerir → Step 2A Prong One'da "recites" argümanı kurulabilir (2106.04 alıntısı). Karar
  Prong Two/2B'de: somut modül mimarisi + **aynı model üzerinde açıklama** + (13/17'de) INT8
  dağıtım paketi "significantly more"/pratik uygulama tarafında argüman malzemesi verir.
- COMVIK: TV mesafesi (İ.11), set temsilcisi matematiği (İ.1(d)) ve aralık kuralı (İ.14)
  tek başına "non-technical" sayılabilir (G-VII-6); teknik karakteri taşıması beklenen
  unsurlar: kantitatif dağıtım paketi (İ.13/17 — ölçülü: 548.4→190.7 KB, deploy_v2),
  aynı çıkarım oturumu kısıtı (tarifname:808-809 [0103]), hibrit eğitim mimarisi ([0111]).
- **Dürüst positioning:** `fraud/README.md:134` — hybrid FP32 ROC 0.9520 (doğal test), RF 0.973/GBT 0.981
  tavaninin altında ("no parity claim"). §101/COMVIK'te "teknik etki" dayanağı olarak
  **daraltma/taşınabilirlik** (KB + edge hızı, README:135: 548.4→190.7 KB; laptop-CPU throughput ALT SINIR) kullanılır;
  doğruluk iddiası kullanılmaz.

## 4. 35 USC 112(b) (netlik/antecedent) ve biçimsel bulgular

**F-1 (DOĞRULANDI, kesin kusur):** İstem 17 :1378 "...associates **the point-removal effect**..."
der; ancak bağımsız İstem 16 :1363-1369'da yalnızca "a point-removal **operation** (122)"
(:1365) geçer — "effect" terimi İstem 16'da hiç引入 edilmez. "point-removal effect" yalnız
yöntem istemlerinde (1(f)(i) :1244, 7 :1287, 9 :1301) ve tarifnamede (:563, :573, :796, :816)
kullanılır. `review_patent_claims` (16+17 alt-kümesi) bu span'ı yakaladı (LOW confidence
etiketiyle). **Düzeltme adayı:** İ.16(f)'ye "calculating a point-removal effect" eklenebilir
veya İ.17'de "the point-removal operation" denilebilir. (Vekil redaksiyon kararı.)

**Terminoloji notu (hafif):** İstem 15 :1334 "overlapping window cloud states (804)" der;
tarifname :135, :976, :994 "neighboring-window cloud states (804)" der; örtüşme [0121] :986'da
("stride smaller than the window size causes neighboring windows to overlap partially")
anlatılır. Kavram destekli, terim farklı → 112(b)/netlik için vekil notu.

**Destek (support) doğrulamaları (grep, satır-atıflı):**
- İ.11 TV metriği: tarifname:731 "TV(r,q) = 0.5 × sum of |q(j) − r(j)|" + :715 paylar + :722 delta ✓
  ("total variation" sözcük öbeği tarifnamede satır kayması nedeniyle yalnız istemde :1311
  görünür; metrik formülü :730-731'de tanımlı).
- İ.12 "emerging region": :746-747 [0095] ✓ (tek grep hit'i :1315 idi — salt-görünüm yanılgısı;
  [0095] "A region may be marked as emerging when..." doğrulandı).
- İ.14 hibrit kural: [0111] :869-880 — "On acceptance, retain c and replace the interval by
  [min(w,c), max(w,c)], using w before the update. On rejection, retain w; if c>w, replace U by
  min(U,c)... if c<w, replace L by max(L,c)" — istemle birebir ✓. Tarifname iki ayrı kuralı
  açıkça ayırır (:868-869 "their state updates are not interchangeable"; :883-886 [0114] motor
  kuralı) → İ.14 [0111]'e bağlanır; çelişki yok, ama inceleme aşamasında karıştırılma riskine
  karşı ayrım tarifnamede mevcut (savunma artısı).
- İ.13/17 paket: :771, :801-802 [0102] "common package version", :808-809 [0103] aynı paket
  sürümü oturum başlangıcında yüklenir, :817 aynı çıkarım oturumu ✓.

**`review_patent_claims` (18 istem) çıktısı — aynen:** `claim_count: 18`, `independent_claims: 3`,
`compliance_score: 90.28` (`compliance_score_scope: "checks_run_only"`), `total_issues: 35`,
`tümü antecedent_basis` tipi, hepsi IMPORTANT + confidence LOW + "MANUAL VERIFICATION REQUIRED:
Tool has high false positive rate". Örnekler: "the method", "the form of an ordered", "the masks"
(İ.5), "the pair mean" (İ.6) — elle doğrulamada çoğu yanlış pozitif (terimler ilgili istemlerde
"a"/"the" ile zaten tanıtılmış). Gerçek pozitif: F-1 yukarıda. `checks_skipped: []`.

**`check_formalities` çıktısı:** başlık 94 karakter/15 kelime ✓ uyumlu; özet 135 kelime ✓
(MPEP 1302.01 s.2: "The length of the abstract should be limited to 150 words"); koşulan
kontrollerde 0 sorun; `overall_compliant: false` yalnızca koşulamayan kontrollerden
(`verdict_scope`: "not a filing clearance"). Atlananlar §1.4'te aynen.

## 5. Olası ret kombinasyonları

**A. US 103 — İstem 1(a)-(e)+(f)(i)+(g) için en olası birleşim:**
- D1 PointNet (arXiv:1612.00593 ✓): nokta bulutu → öğrenen özellik → havuzlanmış sabit genişlikte
  temsil → sınıflandırma. İ.1(a)-(e) omurgasıyla birebir aile (LITERATUR_TARAMASI.md:48).
- D2 Fong & Vedaldi (10.1109/iccv.2017.371 ✓) / Zeiler & Fergus (arXiv:1311.2901 ✓):
  maskeleme/kaldırma ile açıklama. İ.1(f)(i)'nin genel kalıbı.
- Motivasyon: her ikisi de "deep learning + explainability" alanı; KSR çerçevesinde —
  `search_patent_law` (US) alıntısı: "there is no requirement that an 'express, written
  motivation to combine must appear in prior art references before a finding of obviousness.'
  Ruiz v. A.B. Chance Co., 357 F.3d 1270, 1276". (LITERATUR_TARAMASI.md:73 de KSR-benzeri
  riski not etmiş.)
- Fark argümanı malzemesi: çift-geometri şifreleyici (fark vektörü + Evklid + kosinüs,
  :346-361), geçerlilik maskesi güncellemesi (İ.5), aynı modelde açıklama kısıtı
  ("without using a separate explanatory prediction model", :1239-1240), N+1 batch aynı oturum (İ.8).

**B. US 103 — tabular kenar:** TabTransformer (arXiv:2012.06678, PRIOR_ART:50) + sayısal
özellik bucket-embedding (arXiv:2203.05556, PRIOR_ART:54 "YÜKSEK öncelikli") ile
(tabular → gömme → nokta) hattı. Bu iki kaynak devralındı; kimlikleri PRIOR_ART dosyasında
"✓arXiv" işaretli, bu oturumda yeniden doğrulanmadı → KANITSIZ (devralınan).

**C. US 101 — İstem 1/16/18:** §3'teki çerçeve. En zayıf halka: (f)(ii)/(f)(iii) bölge
adı/pay işlemleri (KMeans + frekansi + TV) "mental processes/mathematical concepts"
gruplarına yakın (2106.04(a)(1) s.29). En güçlü halka: (f)+(g) aynı model + (13/17) somut
dağıtım kısıtı.

**D. EPO 102/103 + COMVIK:** D1 PointNet + D2 Fong. Ayrıştırıcı unsurlar: metin/tablo
girdili context şifreleyici (Insilico US20250182858A1 ✓ — molekül alanında text+nokta-bulutu
transformatörü var, alan argümanı hem risk hem savunma), INT8 paket + ortak sürüm + aynı oturum
(ölçülü etki §3). Non-technical özellikler (TV, aralık matematiği) buluş basamağına sayılmaz
(G-VII-6 alıntısı).

**E. US 103 — İstem 14:** zeroth-order/ES ailesi (B18 SPSA doi:10.1109/9.119632, B19
doi:10.1007/s10208-015-9296-2, B20 arXiv:1703.03864, B21 doi:10.1023/A:1008307431021 —
PRIOR_ART:87-90, hepsi "teyit edilmeli" işaretli → KANITSIZ devralınan). Bu oturumun taramasında
"gradyansız aday-kabul + aralık daraltma" mekanizmasına **doğrudan** metin/nokta-bulutu patent
eşleşmesi bulunamadı (Google Patents sorguları 0/ilgisiz döndü; onsanat_arama:78 nokta-bulutu
çerçevesi + :80 "gradyan-dışı aday-kabul/eşik: doğrudan patent eşleşmesi YOK"). Bu, "yok" demek değildir — EPO/USPTO tam-metin ve CPC taraması yapılamadı (§1).

## 6. Arama bulguları künyesi

**Bu oturumda doğrulandı (✓ = araç çıktısıyla):**

| Kimlik | Başlık/yıl | İlgisi |
|---|---|---|
| arXiv:1612.00593 | PointNet (2016) | İ.1 omurgası — YÜKSEK |
| arXiv:2011.03623 | Feature Removal Is a Unifying Principle for Model Explanation Methods (2020) | İ.7/9 — YÜKSEK |
| 10.1109/iccv.2017.371 | Fong & Vedaldi, Interpretable Explanations... Meaningful Perturbation (2017) | İ.1(f)(i) — YÜKSEK |
| arXiv:1311.2901 | Zeiler & Fergus, Visualizing and Understanding CNNs (2013) | occlusion kalıbı — ORTA |
| arXiv:1810.00825 | Set Transformer (2019) | permütasyon-değişmez temsil — ORTA |
| arXiv:2012.09164 | Point Transformer (2020) | nokta-bulutu mimarisi — ORTA |
| arXiv:1911.00172 | Generalization through Memorization: Nearest Neighbor LM (2020) | v1 kNN hattı — komşu |
| arXiv:1812.02765 | Improving Reconstruction Autoencoder OOD Detection with Mahalanobis Distance (2018) | OOD komşusu |
| **US20250182858A1** | Large Language Model for Unified Text and Point Cloud Molecular Input (Insilico Medicine, veriliş 2025-06-05; CN aile üyesi 2025-05-30) | text+nokta-bulutu transformatörü — İ.1'e EN YAKIN patent; alan: molekül |
| EP3693922A1 / US20220084221A1 / WO2020164911A1 / EP3899868A1 | Siemens, data driven pairwise registration of 3D point clouds (2020-08-12 / 2022-03-17 / 2020-08-20 / 2021-10-27) | "latent difference vector" — İ.1(c) komşusu (registrator alanı) |
| (numarası alınmadı) | Nvidia, Three-dimensional grounded video generation (2026-05-14) | nokta bulutu sahne + LLM — çevresel |

**Devralınan (kaynak dosya atıflı; bu oturumda yeniden koşutulmadı → KANITSIZ):**

| Kimlik | Kaynak | Not |
|---|---|---|
| US10755188B2 (NxGen, prio 2017-10-18) + US11553843B2 + US12488266B2 | LITERATUR_TARAMASI.md:26 | v1 attractor hattı; v2 statik varyantla zayıf ilgisi var |
| US20250118083A1 (Nvidia OOD) | LITERATUR_TARAMASI.md:28 | OOD tespiti patent ailesi |
| DGCNN/EdgeConv (B7, doi:10.1145/3326362 "teyit edilmeli") | PRIOR_ART:61 | İ.3/4 çift-vektörüne en yakın üçüncü-taraf — YÜKSEK öncelikli tarama listesinda |
| TabTransformer arXiv:2012.06678 (B1) / bucket-embedding arXiv:2203.05556 (B5) | PRIOR_ART:50,54 | tabular hat |
| SPSA / zeroth-order / ES / Bayesian optimizasyon (B18-B21) | PRIOR_ART:87-90 | İ.14 ailesi |
| Fong arXiv:1704.03296 (B15, "teyit edilmeli") | PRIOR_ART:74 | DOI künyesi bu oturumda ✓; arXiv numarası KANITSIZ |

**Yapılmayan aramalar (gizlenmez):** EPO OPS tam-metin/CPC (anahtar yok), Google BigQuery
patent (proje yok), USPTO API (anahtar yok) — §1'deki tablo. Espacenet/CPC sorgu şablonları
PRIOR_ART:153-172'de hazır (S10-S18) ama bu oturumda koşulamadı.

## 7. Daraltma / fallback stratejisi

1. **İlk daraltma hamlesi (öneri):** İstem 13'ün sınırlarını bağımsız İstem 1'e (ve ayna
   İstem 16'ya) katla: INT8 parametrik katman + dağıtım paketi (904) + ortak paket sürümü +
   aynı çıkarım oturumu. Gerekçe: (a) §101'de "pratik application" ve COMVIK'te teknik
   karakter için somut teknik vasıta + **ölçülü etki** (548.4→190.7 KB, deploy_v2);
   (b) 103'te PointNet+Fong kombinasyonundan somut fark; (c) mevcut tarifname desteği
   (:771, :801-802, :808-809, :817) yeni madde riski taşımaz (vekil teyidiyle).
2. **İkinci hat:** İ.6 havuzlama ayrıntıları (maks+ort, geçerli-çift normalizasyonu) →
   İ.5 maske güncellemesi → İ.3 kosinüs/fark vektörü. Her biri PointNet'ten ayrıntı farkı.
3. **Üçüncü hat (bağımsız kanat):** İ.14 hibrit eğitim — doğrudan hit bulunamadı (§5-E) ama
   zeroth-order ailesi yaşlı; ayrı başvuru/divizyonel değerlendirilmeye değer.
4. **Zayıf halkalar:** İ.10-12 bölge kanadı tek başına ince (KMeans/TV/drift klasik);
   bağımlı olarak tutulmalı. İ.2 aralık istemi koruma değeri düşük.
5. **Ayna istemler:** 16 ve 18, 1'in sistem/CRM aynası — 1'e yapılacak her daraltma ikisine
   de yansıtılmalı; F-1 düzeltmesi 16-17 çiftinde zorunlu.

## 8. Ifşa-zamanlama kontrol listesi

- [ ] **Başvuru/öncelik tarihini kesinleştir** — depoda yok (karsilastirma:92,131); tüm
      eşik belirsizliği buradan gelir. Vekil kaydı: `docs/patent/` arşivinde araştırlmalı.
- [ ] **Ifşa kanallarını doğrula** (onsanat_arama:47: "filing öncesi TÜM kanallar doğrulanmalı
      (kongre gönderimi, GitHub README, ResearchGate, üniversite...)") — repo GitHub
      görünürlüğü, varsa ön baskı/sunum, ürün demosu.
- [ ] EGO makale ifşa-kanalı sorgusu açık (onsanat_arama:91).
- [ ] EPO grace period (Art. 55 EPC) **bu oturumda kaynak-doğrulanmadı** (repoda satır bulunamadı)
      → vekil teyidi bekliyor; teyit edilene kadar "ifşa sonrası 12 ay içinde başvuru" varsayımı
      YAPILMAZ.
- [ ] quann v1 vs v2 başvuru sırası: EGO TR önceliği 2026-03-23 (onsanat doc künyesi);
      v2 statik varyantın v1'e göre yeni-madde riski ayrıca denetlenmeli (karsilastirma:138).
- [ ] Başvuru öncesi EPO OPS + USPTO API anahtarlarını kur (§6'daki boşlukları kapat).

## 9. Vekile sorular

1. US20250182858A1 (Insilico, text+nokta-bulutu molekül transformatörü) tam metni ve ailesi
   çekilmeli: İ.1'in text-tarafı unsurları için 102/103'ü ne kadar zorlar? Alan argümanı
   (molekül vs finans/metin) yeterli mi?
2. F-1 için hangi redaksiyon: İ.16(f)'ye "effect" eklemek mi, İ.17'yi "operation"a çevirmek mi?
3. İ.13'ün İ.1'e katılması (§7.1) ilk daraltma olarak kabul ediliyor mu, yoksa ilk turda geniş
   idame mi (US'ye 3 istem ücreti, EPO'da tek bağımsız)?
4. İ.14 için ayrı başvuru/divizyonel stratejisi: tarayıcı bulgu yok ama aile yaşlı —
   aynı dosyada mi kalsın?
5. EPO OPS/USPTO API anahtarları filing öncesi kurulacak mı (CPC: G06N3/08, G06N20/20,
   G06K9/62, G06V20.? — PRIOR_ART:153-172 sorgu şablonları hazır)?
6. Grace period (Art. 55 EPC) varsayımı mı, kesin teyit mi — ifşa envanteri henüz kapanmadı.
7. Özet 135 kelime ✓ ama "Applications include financial transaction evaluation..." ifadesi
   alan kısıtı olarak kullanılacak mı (101'de dar alan argümanına kapı olabilir)?

## HÜKÜM (çerçeveli, vekil onayı requisite)

**İyi yan:** (1) Bu oturumun ~15 patent + ~15 edebiyat taramasında 18 maddeden hiçbirine
birebir tek-kaynak çakışması bulunamadı; en yakın patent (US20250182858A1) molekül alanında.
(2) Hibrit eğitim (İ.14) ve INT8 dağıtım paketi (İ.13/17) kanatları için doğrudan hit yok;
İ.13/17 ölçülü teknik etkiyle (548.4→190.7 KB, deploy_v2) somutlaştırılabilir. (3) Tarifname desteği
grep ile satır-satır doğrulandı; tek kesin kusur F-1, düzeltmesi mekanik.

**Kötü/ riskli yan:** (1) İstem 1/16/18'in omurgası (nokta bulutu → havuzlama → sınıflandırma
+ kaldırma ile açıklama) PointNet + Fong/Zeiler kombinasyonunun tam içinde; KSR çerçevesinde
açık motivasyon gerekmez (Ruiz alıntısı) — 103 riski YÜKSEK. (2) İ.7/9, Feature Removal
(aynen "kaldır + Δçıktı") ailesinin birebir üyesi. (3) §101/COMVIK'de matematiksel öge yoğunluğu
yüksek; koruma büyük ölçüde İ.13/17'nin somut vasıtalarına asılı. (4) EPO/USPTO/CPC tam-metin
taraması YAPILMADI (anahtar yok) — "bulunamadı" ifadesi bu boşlukla sınırlı.

**Çerçeve:** iddia niş bir başvurusudur (statik nokta bulutu + çift geometri + yorum motoru);
SOTA doğruluk iddiası kurulmaz (README:134 no-parity notu). Sonuç: **tek başına yeterli değil,
daraltma stratejisiyle (§7.1) filing'a hazır adayedir.** Nihai karar (yenilik/buluş basamağı/
uygunluk hükümleri dahil) patent vekilinin; bu rapor araç çıktısı + satır-atıflı bulgular sunar.