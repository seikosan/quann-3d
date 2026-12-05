# EGO vs QUANN-3D — Teknik + Patent Karşılaştırması (2026-12-05)

**Soru:** "EGO patentindeki parçalar quann-3d'ye fayda sağlar mı?" — teknik, patent-stratejisi
ve veri boyutlarında ayrı ayrı cevaplanır. **Kural:** her sayı `<dosya>:<satır>` kaynaklı;
bulunamayan `BULUNAMADI`. Hiçbir mevcut dosya değiştirilmedi; bu dosya tek çıktıdır.

## Yol kısaltmaları

| Kısa | Dosya |
|---|---|
| EGO-R | `/Users/serkankose/Desktop/Ego-NN/EGO_PATENT_HQ/documents/INCELEME_RAPORU_Spec_EN_v4_2026-12-05.md` |
| P1 / P2 | `patentson/v1/patent_v1.md` / `patentson/v2/patent_v2.md` (v2.1 metni) |
| Q / QW / QT | `quann_cloud/src/qcloud_quann.py` / `qcloud_weight.py` / `qcloud_trainer.py` |
| RS | `RESEARCH.md` |
| N2 / D2 | `patentson/v2/NOTLAR.md` / `patentson/v2/DUZELTME_NOTU_vekil_geribildirimu.md` |
| G1 / YS | `docs/patent/evrensel/geometry_dual_use_core_v1.md` / `patentson/yenilik_ozeti.md` |
| spec | `/Volumes/x/Downloads/Spec_EN_EGO_PCT_Serkan_Kose_v4.docx` (EGO EN PCT taslağı) |
| EGO-TR | `/Users/serkankose/Desktop/Ego-NN/EGO_PATENT_HQ/documents/EGO_NN_RESMI_PATENT_BASVURU_DOSYASI.md` |

## 0. Özet (hüküm başta)

**KISMEN.** (1) Teknik: drop-in fayda YOK — EGO'nun iz belleği/hata-geçidi/sönümü/additif
injeksiyonu QUANN kodunda yok (`rg -ic` over `quann_cloud/src/`: trace=0, memory=0, gate=0,
epsilon=0; decay=1 yalnız hibrit Adam `weight_decay=0.01`, QT:80); QUANN'da işlevsel olarak
benzer üçlü kabul/ret/nötr mekanizması zaten var (Q:212-234). (2) Patent: istem çakışması
YOK — mekanizmalar farklı; tek örtüşe "gradyan-güncellemesinden sonra rötuş" kurgusu.
(3) Veri: ortak benchmark YOK → EGO TR verileri quann'ın geometrik iddialarını ne destekler
ne çürütür. Faydalı tek somut şey: EGO EN taslağının "sıfır deneysel veri" hatasından çıkan
ders (EGO-R:181) — quann v2 [0284]–[0289] bunu zaten aşmış durumda (P2:704-743).

## 1. İki aile ne iddia ediyor?

**EGO** (EN PCT taslak v4, 28 Nis 2026; 25 istem: 1–21 yöntem, 22–24 sistem, 25 CRM, EGO-R:3;
bağımsız 3: istem 1/22/25, EGO-R:38): çekirdek = gradyan-dışı O(N) iz belleği, ayrık
hata-geçitli maskeleme, gradyan güncellemesinden SONRA additif enjeksiyon, `state_dict`'ten
mimari ayrık, çıkarım-nötr (EGO-R:15). İstem 1 sırası: (a) iz belleği tut → (b) gradyan-
tabanlı güncelleme → (c) güncelleme bitince normalize hata ε → (d) graph dışında iz güncelle
→ (e) backprop döngüsünden ayrı ve gradyan güncellemesinden sonra additif enjeksiyon
(EGO-R:101). Rank-one `ΔW = γ·ω_layer·eᵢ⊗xᵢᵀ` formülü yalnız TR istem 27/D'de, EN gövdesinde
yok (EGO-R:122).

**QUANN v1** (18 istem, P1:339-395; bağımsız 1/16/18, P1:339,376,387): statik nokta bulutu +
sıradan-bağımsız set temsili + yorumlama motoru (nokta-kaldırma e(k), KMeans bölge isimleme,
bölge-payı TV, INT8 paket). QUANN teması bağımlı istem 14'te: reader backprop ile, nokta-konu
parametreleri için **gradyansız** aday üretimi + aynı mini-batch'te kabul/geri-alma (P1:372);
gövdede hibrit embodiment (P1:105) ve "aday başına 1 forward, hibritin daha hızlı/doğru
olduğu varsayılmaz" (P1:273).

**QUANN v2** (30 istem, P2:751-887; bağımsız 4: 1/16/21/25, P2:751,821,849,863): zamansal
evrim P_0→P_T + attractor deposu + geometrik OOD + trajektör açıklaması. Ana eğitim
gradyan-tabanlı (Adım 4-5 backprop/Adam); QUANN **opsiyonel** rötuş: c = clamp(p_i + d_i·σ_i·
(high_i−low_i)), gradyan güncellemesinden SONRA uygulanır (P2:556,564), isteğe bağlı yalnız
attractor deposuna (P2:566); sign-formüllü gradyanlı alternatif ayrı embodiment (P2:394,568).
İstem 7: attractor noktaları gradyan-dışı güncelleme — yalnız forward, ortak mini-batch'te
görev kaybı, kabul koşulu, reddede önceki değer geri yüklenir (P2:791). v2.1'de bu bölümler
kodla birebir hizalandı (`qcloud_quann.py:207-234`, N2:20-22; D2:12-16). v1≠v2: "farklı icat"
(P2:12); eş zamanlı başvuru (P2:10 [0001] "to be filed concurrently herewith"); öncelik beyanı
yok (YS:53-56).

**v2 prototip sayıları [0284]–[0289]** (P2:704-743; RS:22 ile aynı):
SST-2 test_acc 85,45% vs 86,30% baseline (P2:710); OOD AUROC 0,583 vs 0,620 (P2:711);
ECE 0,052 vs 0,090 (P2:713); parametre 2,97M vs 2,96M (P2:714). WikiText-2: PPL 343,18 vs
318,89 (P2:722); geo-lookup top-1 %0,87 vs %17,57 — dejener, 709/20.002 kelime, en sık
kelime %14,0 (P2:723,729); OOD AUROC 0,716 vs 0,643 (P2:724); ECE 0,937 vs 0,011 (P2:726);
inference head 330.352 vs 2.580.258 (~7,8×) (P2:727). Geometrik sorgu: kaldırma başına karar
flip %0,50, örnek başına kritik token 0,046 (P2:735,738).

## 2. İddia örtüşme tablosu

| EGO istem/unsur | QUANN karşılığı | Örtüşme |
|---|---|---|
| İstem 1(b)+(e): gradyan güncellemesi + SONRA additif iz injeksiyonu (EGO-R:101) | v2 istem 7 / v1 istem 14: aday-kabul/geri-alma, gradyan güncellemesinden sonra rötuş (P2:791,392,564; P1:372) | **YOK** (mekanizma farklı); yalnız "gradyan-sonrası rötuş" kurgusu ortak |
| İstem 6-7: iz belleği geometrik sönüm `e_i(t)=λ·e_i(t-1)` (EGO-R:90,133) | QUANN'da sönüm YOK (decay=1 yalnız QT:80 weight_decay) | YOK |
| Normalize hata ε + üçlü kapı (EGO-R:114) | `cfg.eps` ölü-bant: err < base−eps kabul / > base+eps ceza / arası nötr (Q:212-234) | **İşlevsel analog**, unsur farklı (normalized error signal ≠ loss-farkı eşiği) |
| Rank-one `eᵢ⊗xᵢᵀ` outer-product (TR istem 27/D, EGO-R:122) | QUANN'de yok — değerler yerinde değişir, outer-product yok (Q:214,220) | YOK |
| İz belleği `e_i ∈ R^N`, graph-dışı tutulum (EGO-R:15,101) | Kalıcı durum = low/high/value/direction/sigma + 10'lık outcomes penceresi (QW:8-14,252-257); trace=0 | YOK |
| Çıkarım-nötrlük (EGO-R:15) | QUANN yalnız eğitim-zamanı; v2'de attractor deposu çıkarımda (P2:566,727) | Farklı rol |

Bağımsız istem sayısı: EGO 3 (EGO-R:38) · v1 3 (P1:339,376,387) · v2 4 (P2:751,821,849,863).
Ortak bağımsız istem unsuru çifti yok → doğrudan istem çakışması/ODP riski düşük.

## 3. Teknik karşılaştırma tablosu

| Boyut | EGO | QUANN-3d | Kaynak |
|---|---|---|---|
| Ana eğitim yolu | Gradyan-tabanlı; iz belleği gradyan-dışı yolda | v2: gradyan-tabanlı + opsiyonel gradyan-dışı rötuş; v1: gradyan reader + hibrit aday; QUANN motoru: tamamen gradyan-dışı (".backward() yok") | EGO-R:15,101 · P2:392 · Q:21-22 |
| Kalıcı durum | İz vektörü `e_i` (memory.py:155'te `add_`) | Aralık [low,high] + yön + sigma + 10'lık başarı penceresi | EGO-R:134 · QW:8-14,252-257 |
| Hata sinyali | Normalize ε, tercihen [0,1] (çelişkili: MAE/max(σ_y,δ) sınırsız, EGO-R:114-117) | Loss farkı ±cfg.eps ölü-bant (Q:212,218) | EGO-R:114 · Q:212 |
| Güncelleme | Δe = S(ε)·η·sign(x)·|x|^p, additif enjeksiyon (EGO-R:87,134; p: EN p>1, TR 1.5<p≤3.0, EGO-R:229) | Aday kabul→sigma küçült; ret→geri al+yön çevir+aralık ikiye böl+sigma büyüt; nötr→rastgele çevir (Q:212-234) | EGO-R:87,134 · Q:212-234 |
| Sönüm | İddia edilir (spec:37)AMA kodda YOK — decay yalnız EMA eşik istatistiğinde (memory.py:22/36/85-87) | Yok; sigma shrink/grow benzer rolde (Q:217,228) | EGO-R:90,134 · Q:217,228 |
| Ölçülen etki | TR: California MSE 0,68 vs 1,57 (p=0,003); O-RAN 50→8ms (−%84); SRAM %93,75; Friedman χ²=47,92 (p=7×10⁻⁶); EWC O(N²)=16.777.216 vs EGO O(N)=4.096 (EGO-R:182). EN: sıfır veri (EGO-R:181) | v2 [0284]–[0289] yukarıda (P2:710-738); RS:22 ham log atıfları | EGO-R:181-182 · P2:704-743 |
| Hukuki durum | 4 KRİTİK: istem 13 çoklu-bağımlılık; ε çelişkisi; EN verisiz; koddа sönüm yok (EGO-R:250). Ön-sanat araması YAPILMADI (EGO-R:22). 101 çerçevesinde EWC/SI/eligibility-trace riski: orta (EGO-R:176) | v2.1 vekil düzeltmeleri uygulanmış (N2:18-23; D2:6-19); başvuru tarihleri depoda BULUNAMADI (v2.1 tarihi 2026-12-05, D2:1) | EGO-R:250 · D2:1 |

## 4. Fayda analizi

### 4a. Teknik uygulanabilirlik (EGO parçaları QUANN'a takılır mı?)

- **İz belleği:** QUANN motorunda kancası YOK (trace=0; Q:21-22 gradyan yok → EGO'nun
  "gradyan-dışı iz" deseniyle süslenecek bir gradyan ana yolu bulamaz). En yakın mevcut
  yapı 10'lık outcomes penceresi (QW:252-257). contextcloud MemoryBank (train_memory_context.py:33-49,
  okuma :43-47, yazı kapısı :49) gradyanla eğiliyor (backward :224, Adam :339) — oraya EGO
  tarzı iz eklemek **yeni bir deney hipotezi**; depoda böyle bir run YOK (RS'de trace-izli
  kayıt BULUNAMADI). MemoryBank'ın kendi kanıtı zayıf: val 9,4801 < ln(280151)=12,5431
  (RS:40-43) ama val held-out değil (RS:60-62; val/checkpoint kodu train_memory_context.py:350-365).
- **Hata-geçidi/ε:** QUANN'da işlevsel eşih var (üçlü kabul/ret/nötr, Q:212-234). EGO'nun
  normalize-ε türevi kırılgan: [0,1] sınırı regresyon formülüyle çelişıyor (EGO-R:114-117) →
  ödünç alınacak haliyle sağlam değil.
- **Sönüm:** EGO'nun kendi referans kodu iz sönümünü UYGULAMIYOR (EGO-R:90,134) → ödünç
  alınacak doğrulanmış bir implementasyon yok. QUANN'da sigma shrink/grow zaten keşif/
  istismar dengesini sürüyor (Q:217,228).
- **Additif enjeksiyon:** gradyan ana yolu gerektirir; QUANN motorunda enjeksiyon noktası yok.
  v2'nin hibrit kurgusu (P2:392,564) yapısal olarak uyumlu ama v2.1 QUANN'ı bilerek
  aday-kabul/geri-alma olarak yazdı (D2:12-16); EGO injeksiyonu eklemek yeni mekanizma +
  yeni ölçüm demektir.
- **Sonuç:** doğrudan teknik fayda DÜŞÜK; tek gerçek aday = contextcloud MemoryBank'a iz
  belleği denemesi (kanıtsız hipotez).

### 4b. Patent stratejisi (örtüşme/çarpışma, aile birleştirme)

- **Çakışma:** istem düzeyinde örtüşen unsur çifti yok (§2). Tek yapısal ortaklık: iki
  aile de "gradyan ana yolu + sonrasında rötuş" kalıbını kullanıyor (EGO-R:101 ↔ P2:392,564).
  EGO'nun disclose ettiği şey aday-kabul/geri-alma DEĞİL → QUANN istem 7'nin mekanizması EGO
  açıklamasıyla threatsiz görünüyor; ters yönde de EGO'nun disclose ettiği iz-belleği QUANN'da
  yok (trace=0; §4a).
- **Aynı mucit/sahip:** EGO dosya adında Serkan Kose (EGO-R:1,3) ve resmî başvuru dosyasında
  **BULUŞ SAHİBİ: Serkan Köse / Lena Software** (EGO-TR:4; ayrıca `ego_nn/__init__.py:6`
  `__author__ = "Serkan Kose - Lena Software"`); quann-3d tarafında mucit alanı placeholder
  (G1:14) → isim depoda BULUNAMADI, dosya adı tek kanıt. **"Lena Software" quann ağacında
  (bu dosya hariç) sıfır eşleşme; EGO ağacında 7 eşleşme** (rg `lena software`).
- **Tarih sırası:** EGO TR önceliği 2026/004231, 23 Mar 2026 (EGO-R:183); EN taslak 28 Nis
  2026 (EGO-R:3). quann v1/v2 başvuru/filing tarihleri depoda BULUNAMADI. Sırası ne olursa
  olsun: (i) quann EGO önceliğinden SONRA file ederse EGO kamuya açık açıklamasi "gradyan-
  sonrası rötuş" çerçevesine öncelik sanatı olabilir (mekanizma farklı olduğu için istem 7
  etkilenmez); (ii) quann ÖNCE file/publish olduysa tersi. Kesin hüküm verilemez: EGO ön-sanat
  araması yapılmamış (EGO-R:22) ve quann tarihleri yok → **vekil kararı**.
- **Aile birleştirme seçenekleri:** (1) Ayrı aileler (mevcut yön; v2 [0002] v1/v2'yi zaten
  "farklı icat" ilan ediyor, P2:12). (2) CIP: quann ailesine EGO mekanizması eklemek yeni
  başvuru tarihi doğurur, EGO TR önceliği taşınmaz + yeni-madde riski. (3) Bağımlı aile:
  ortak bağımsız istem olmadığı için zayıf gerekçe. Kanıttaki yön: **ayrı tut**, birleştirme
  istenirse vekil onayı şart. ODP riski düşük (örtüşmeyen bağımsız istemler).
- **EGO'nun kendi zayıflıkları quann'a malzeme değil, ders:** EN'de sıfır veri (EGO-R:181)
  COMVIK teknik-etki ayağını zayıflatıyor; quann v2 [0284]–[0289] dejenerasyonu bile dürüst
  raporluyor (P2:729,741) → quann metin disiplini bu eksenin önde.

### 4c. EGO TR verileri quann'ın geometrik iddialarını destekliyor mu?

- **Ne destekler ne çürütür:** EGO benchmark'ları California Housing (regresyon MSE), O-RAN
  gecikme, SRAM tasarrufu (EGO-R:182); quann iddiaları nokta-bulutunun SST-2/WikiText-2'deki
  geometrik davranışı (P2:710-738). Ortak veri kümesi/metric YOK → doğrudan kıyas anlamsız.
-Tek shared eksen "bellek/parametre verimliliği": EGO O(N)=4.096 vs EWC O(N²)=16.777.216
  (EGO-R:182) ↔ quann inference head ~7,8× küçük (P2:727). Farklı şeyler ölçülüyor (iz
  belleği boyutu vs çıktı başlığı) → çelişki yok, destek de yok.
- Dolaylı sinyal: EGO'nun TR'de veri zenginliği + EN'de sıfır veri asymetrisi (EGO-R:181,198),
  quann v2'nin prototype kayıtlarıyla desteklenmiş iddia yaklaşımının (P2:704-743; N2:16
  `Prototype_Validation_Kayitlari/`) doğru metodoloji olduğunu gösteriyor.

## 5. HÜKMÜ — KISMEN

1. **Teknik: HAYIR (drop-in).** İz belleği/geçit/sönüm/injeksiyon QUANN kodunda yok ve
   QUANN'ın kendinde işlevsel analogları var (Q:212-234; QW:252-257); EGO'nun sönüm iddiası
   kendi kodunda bile çalışmıyor (EGO-R:134) → ödünç alınacak doğrulanmış parça yok.
2. **Teknik: evet-adayı tek.** contextcloud MemoryBank'a (gradyanla eğiliyor, train_memory_
   context.py:33-49,224,339) EGO tarzı iz belleği = makul ama KANITSIZ deney hipotezi;
   depoda run izi yok.
3. **Patent: çakışma HAYIR, dikkat HİZ.** Ortak bağımsız istem unsuru yok; tek ortak kurgu
   "gradyan-sonrası rötuş" (EGO-R:101 ↔ P2:392,564). Aynı mucit + bilinmeyen tarih sırası +
   yapılmamış ön-sanat araması (EGO-R:22) → vekil notu, engel değil.
4. **Veri: nötr.** Ortak benchmark yok; EGO TR sayıları quann geometrik iddialarıyla
   doğrulanamaz/çürütülemez (EGO-R:182 ↔ P2:710-738).
5. **En somut fayda negatif-uzayda:** EGO'nun EN taslağındaki 4 KRİTİK hata (veri yok, ε
   çelişkisi, koddа sönüm yok, çoklu-bağımlılık; EGO-R:250) quann v2.1'de karşılıksız
   (D2:6-19 düzeltmeleri) → karşılaştırmanın değeri, quann metninin bu eksenlerde ne kadar
   disipline bağlı olduğunun doğrulanması.

## 6. Kanıt dizini

| İddia | Kaynak |
|---|---|
| EGO çekirdek: O(N) iz, hata-geçidi, gradyan-sonrası additif enjeksiyon, çıkarım-nötr | EGO-R:15 |
| EGO istem 1 adım sırası (a)-(e) | EGO-R:101 |
| EGO sönüm iddiası vs kod gerçeği (memory.py:155 trace `add_`; decay yalnız EMA) | EGO-R:90,133-134 |
| ε [0,1] ↔ MAE/max(σ_y,δ) çelişkisi | EGO-R:114-117 |
| İstem 13 çoklu-bağımlılık ihlali | EGO-R:17,86 |
| EN taslakta sıfır deneysel veri | EGO-R:181,198 |
| TR verileri: 0,68/1,57 p=0,003; 50→8ms; %93,75; χ²=47,92; EWC O(N²) vs O(N) | EGO-R:182 |
| TR önceliği 2026/004231 (23 Mar 2026); p-aralığı EN≠TR | EGO-R:183,229 |
| Ön-sanat araması yapılmadı; 101 orta risk (EWC/SI/eligibility-trace) | EGO-R:22,176 |
| EGO 4 KRİTİK özeti | EGO-R:250 |
| v1: 18 istem; bağımsız 1/16/18; istem 14 hibrit gradyan-dışı aday | P1:339-395,372 |
| v1 [0041] hibrit embodiment; [0117]aday-başına 1 forward | P1:105,273 |
| v2: 30 istem; bağımsız 1/16/21/25; istem 7 gradyan-dışı attractor | P2:751-887,791 |
| v2 [0175]-[0178] Step 6 gradyan-sonrası rötuş; [0252]-[0258] clamp formülü | P2:388-394,552-568 |
| v2 [0002] v1/v2 farklı icat, öncelik yok | P2:12 |
| v2 prototip [0284]–[0289] sayıları + lookup dejenerasyonu | P2:704-743 |
| v2.1 QUANN bölümleri kodla hizalandı (Q:207-234) | N2:20-22; D2:12-16 |
| QUANN motoru: .backward() yok, aday başına 1 forward | Q:21-22 |
| Aday kabul/ret/nötr + sigma adaptasyonu + aralık ikiye bölme | Q:207-234 |
| QCloudWeight durumu (low/high/value/direction/sigma/outcomes); 10'luk pencere | QW:8-14,252-257 |
| trace/memory/gate/epsilon quann_cloud/src/'de yok; decay yalnız QT:80 | rg -ic sonuçları (bu oturum) |
| contextcloud MemoryBank gradyanla eğiliyor; val held-out değil | train_memory_context.py:33-49,224,339,350-365; RS:60-62 |
| Memory kanıtı: val 9,4801 < ln(280151)=12,5431 | RS:40-43 |
| Mucit/sahip: EGO dosya adı + resmî başvuru dosyasında Lena Software buluş sahibi; quann mucit alanı placeholder | EGO-R:1,3; G1:14; EGO-TR:4; ego_nn/__init__.py:6; rg (quann'da sıfır, EGO'da 7) |
| v1≠v2 ayrı icat gerekçesi (statik vs evrim) | YS:53-56 |

---

## DOĞRULAMA KAYDI (2026-12-05, bağımsız `tester` turu)

Bu karşılaştırma bağımsız `tester` alt-ajanı tarafından ham kaynaklara karşı (kod, patent
gövdesi, grep sayıları) doğrulandı: 12 iddia bloğunun 10'u ✓; sunumdan önce 2 cümle düzeltildi:
(a) "Lena Software iki depoda da BULUNAMADI" iddiası YANLIŞ → EGO ağacında 7 eşleşme var,
resmî başvuru dosyasında BULUŞ SAHİBİ kimliği (EGO-TR:4) + `ego_nn/__init__.py:6`; quann
ağacında sıfır (bu dosya hariç). Hüküm yönü değişmedi (yine "vekil notu, engel değil").
(b) Satır 119-120 "QUANN'ın disclose ettiği iz-belleği EGO'da yok" özne-nesne tersiydi →
"EGO'nun disclose ettiği iz-belleği QUANN'da yok (trace=0)" olarak düzeltildi.
Minör atıf düzeltmeleri: formül atfı EGO-R:15→87,134; "concurrently" P2:12→P2:10 [0001];
val kodu train_memory_context.py:340→350-365; `spec` lejantı eklendi.
