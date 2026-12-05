# Ön-Sanat Araması — EGO + QUANN-3D Aileleri (2026-12-05)

> **Kapsam uyarısı:** Bu bir **ilk eleme** (first screen), tam ön-sanat araması DEĞİLDİR.
> Kaynaklar: OpenAlex (~250M eser) + arXiv + Semantic Scholar (patent-creator ücretsiz
> literatür motoru; üç kaynak da yanıt verdi) + yerel patent korpusu (`patent_prior`)
> + **Google Patents tam-metin (SerpApi, 20 sorgu, 2026-12-05 — anahtar kurulu)**.
> **TARAMADAN DIŞI:** EPO OPS (kimlik yok), BigQuery (yapılandırma yok), web aramaları
> (sonuç vermedi). "Bulunamadı" = "ön-sanat yok" demek değildir. Hukuki görüş değildir;
> yenilik/buluş basamağı değerlendirmesi vekile aittir.
> Tarih filtresi: EGO literatür sorguları `published_before=2026-03-23` (TR rüçhan
> TR 2026/004231); quann sorguları 2026-12-05'e kadar (quann filing tarihi bilinmiyor —
> P2:10 [0001] boş). Google Patents sorgularında tarih filtresi YOK — sonuç tarihleri
> tablolarda reportedildi, rüçhan-öncesi olanlar işaretlendi.

## 1. EGO ailesi — literatür (hepsi rüçhan öncesi, tarih kaynaklı)

### 1.1 Kavram hattı: "iz + üçüncü-faktör geçidi + gradyan-yok" YERLEŞMİŞ bir alandır
| Eser | Tarih | Kimlik | Önemi |
|---|---|---|---|
| Gerstner vd., "Eligibility Traces and Plasticity on Behavioral Time Scales" (derleme) | 2018 (arXiv 2018-01-16; Crossref-kiş.). 10.3389/fncir.2018.00053 | Front Neural Circuits | İz + üçüncü-faktör kuralının temel derlemesi |
| **Phasor Agents** | **2026-01-07** (arXiv gönderim tarihi; `date_check` işaretli — yayıncı sayfasında doğrulanmalı) | arXiv 2601.04362 | **En yakın tek doküman adayı:** "eligibility traces gated by sparse global modulators and oscillation-timed write windows — **without backpropagation**". Substrat farklı (Stuart-Landau osilatörleri) ama "geçitli iz + gradyansız öğrenme" çekirdeği rüçhan tarihinden ~2,5 ay önce kamuya açık |
| e-prop hattı: "Local online learning in RNNs with random feedback" | 2019-05-24 | 10.7554/elife.43299 (eLife) | Gradyansız/lokal geri-bildirimli çevrimiçi öğrenme |
| "A solution to the learning dilemma for recurrent networks of spiking neurons" | 2020-07-17 | 10.1038/s41467-020-17236-y (Nat Comms) | e-prop sınıfı |
| "Generalising E-prop to Deep Networks" | 2025-12-30 | arXiv 2512.24506 | e-prop → derin ağlar (rüçhan öncesi) |
| "A Unified Framework of Online Learning Algorithms for Training RNNs" | 2019-07-05 | arXiv 1907.02649 | feedback-alignment/e-prop ailesinin birleştirici çerçevesi |
| "Three-Factor Learning in Spiking Neural Networks: An Overview" | 2025-04-06 | arXiv 2504.05341 | Üç-faktör SNN metotları (rüçhan öncesi) |
| "Meta-learning three-factor plasticity rules ..." | 2025-12-10 | arXiv 2512.09366 | Seyrek geribildirimle üç-faktör (rüçhan öncesi) |
| "Brain-inspired synaptic transistors for in-situ spiking RL with eligibility trace" | 2026-02-21 | 10.1038/s41467-026-69898-9 (Nat Comms) | Donanımda iz + RL (rüçhan öncesi) |
| "Training Neural Networks with Local Error Signals" | 2019 (ICML) | arXiv 1901.06656 | Lokal hata sinyaliyle eğitim |
| "Backpropagation-free training of deep physical neural networks" | 2023-11-23 | 10.1126/science.adi8474 (Science) | Gradyansız deep eğitim |
| "Local Pairwise Distance Matching for BP-Free RL" | 2025-07-15 | arXiv 2507.11367 | BP-free RL, aktivasyon depolamadan |
| BP(λ): Online Learning via Synthetic Gradients | 2024-01-13 | arXiv 2401.07044 | Sentetik gradyan + iz benzeri sinyaller |
| Magee & Grienberger, "Synaptic Plasticity Forms and Functions" | 2020-02-20 | 10.1146/annurev-neuro-090919-022842 | Biyolojik zemin (üç-faktör + iz) |

### 1.2 Patent korpusu (YEREL korpus — zayız; tam-metin taraması yapılamadı)
- **NVIDIA EP3745318A1 / US20200380369A1 "Training a neural network using selective weight updates"** (öncelik 2019-05-31) — kapılı/seçici ağırlık güncellemesi; EGO'nun "hata-geçitli seçici güncelleme" fikrine en yakın Patent-benzeri kayıt. **İstem metni okundu (Google Patents, 2026-12-05):** istem 1 = "metadata associated with the one or more portions of weight information **to indicate how recently** the one or more portions ... has been updated, wherein the one or more portions is **less than all** of the weight information". Mekanizma: ağırlık güncelleme-sıklığı sayacı (recency metadata) + momentum + learning-rate ile SEYREK/rastgele bölüm seçimi. **EGO'dan ayrışma:** EGO'da geçit HATA sinyalidir (üçlü ödül/ceza + dinamik eşik), güncelleme büyüklüğü aktivasyon-ağırlıklı `sign(x)|x|^p`; NVIDIA'da geçit ZAMANDIR (kaç adım önce güncellendiği). Kavram komşusu, mekanizma farklı → buluş basamağına karşı cite edilebilir ama çürütücü değil.
- **Samsung US12481871B2 "Incremental learning system with selective weight updates"** (filing 2020-11-05; yayın 2025-11-25) — mask-ağırlıklı artımlı öğrenme; EGO rüçhanından önce filing. İkincil aday; istem metni vekilce derinleştirilmeli.
- **Intel US20210304005A1 "Trace-based neuromorphic architecture for advanced learning"** (filing 2021-06-14) — donanımda iz-bazlı öğrenme; rüçhan öncesi. Orta ilgi.
- **Qualcomm US9256823B2** (2012) "efficient updates in spiking neuron network" + **Brain Corp US9256215B2** (2012) "generalized state-dependent learning in spiking networks" — eski iz/etkinlik-değiştirim hattı (rüçhan öncesi, donanım odaklı).
- Veea US20250292091A1 (2024-03-15) — gerçek-zamanlı doğruluk izlemeli adaptif edge NN; düşük-orta ilgi.
- **"error-gated", "feature-based memory", "ternary modulated reward/penalty" tam-metin sorguları → EGO mekanizmasıyla örtüşen patent YOK** (Google Patents, 2026-12-05).
- Diğer yerel korpus eşleşmeleri ilgisiz (köprü, meteoroloji, güç kalitesi — sorgu gevşek eşleşti).

### 1.3 Kendi-ifşa (self-disclosure) kontrolü — DOĞRULANMADI, aksiyon gerekli
- `Ego-NN/.../ego_paper_arxiv.tex`: **"Error-Gated Optimization (EGO): Feature-Based Memory Augmentation for Universal Deep Learning"**, Serkan Kose, `\date{March 2026}`. Özette mekanizmanın TAMAMI tarifli: "ego memory" vektörü, "ternary modulated reward and penalty", "dynamic prediction error thresholds", "secondary learning channel ... independent of the gradient flow", "geometric neutral decay" + yakınsama kanıtları.
- **arXiv + OpenAlex + Semantic Scholar endekslerinde başlık/yazar kombinasyonu → 0 sonuç (2026-12-05).** Bu kaynaklarda kamuya çıkış kanıtı YOK.
- Aksiyon: filing öncesi TÜM kanallar doğrulanmalı (kongre gönderimi, GitHub README, ResearchGate, üniversite sayfası — `check_web_history` ile URL-bazlı kontrol possible). Öncelik tarihi (2026-03-23) öncesi bir kamuya çıkış varsa: ABD'de mucit bağışıklığı 12 ay (35 USC 102(b)(1)(A)), **EPO'da fiilen bağışıklık yok** → zamanlama kritik.
- Ek not: makale özeti "geometric neutral decay" iddia ediyor; denetim KRİTİK #4 referans kodda `self.memory` sönümü YOK diyordu (`ego_nn/memory.py:155`). Makale yayınlanmadan önce metin-kod tutarlılığı kontrol edilmeli.

### 1.4 EGO değerlendirme (hukuki görüş değil)
- Kavram düzeyi ("üçüncü-faktörle kapanan eligibilite izi, gradyansız") **1996-2026 arası yerleşik ön-sanat hattı**. Yenilik **mekanizma düzeyinde** savunulmalı: nöron-bazlı aktivasyon-ağırlıklı `sign(x)|x|^p` güncellemesi, dinamik hata-eşiği istatistikleri, gradyan adımından SONRA additif enjeksiyon, çıkarım-nötrlük, normalize ε.
- Examiner'ın kavram içincitebileceği en yakın tek doküman: **Phasor Agents (2601.04362)**; patent tarafında en yakın: **NVIDIA EP3745318A1** (istem okundu — mekanizma farklı, §1.2). Buluş basamağı (Art 56 / 103) ana savaş alanı.

## 2. QUANN-3D ailesi — literatür

### 2.1 Gradyan-dışı aday-değerlendirme hattı (QUANN'ın çekirdeğine komşu)
| Eser | Tarih | Kimlik | Önemi |
|---|---|---|---|
| Salimans vd., "Evolution Strategies as a Scalable Alternative to RL" | 2017-03-10 | arXiv 1703.03864 | ES klasik: gradyan-dışı aday üret-değerlendir- kabul döngüsü |
| "ES at Scale: LLM Fine-Tuning Beyond RL" | 2026-09-29 | arXiv 2509.24372 (ICML) | ES → LLM fine-tuning (quann filing tarihi bilinmediğinden bugüne kadar tarandı) |
| "Importance Weighted Evolution Strategies" | 2018-11-12 | arXiv 1811.04624 | ES varyantları |
| "Ensemble Neural Networks: A gradient-free stochastic method" | 2019-08-03 | 10.1016/j.neunet.2018.11.009 | Gradyan-dışı stochastic eğitim |
| ABC + limited-memory BFGS hibrit DNN eğitimi | 2017-06-02 | 10.1016/j.neucom.2017.05.061 | Süretüz DNN eğitimi (meta-sezgisel) |
| "Matrix-Based Representations and Gradient-Free Algorithms for NN Training" | 2024-12-18 | 10.1109/icmla61862.2024.00050 | Gradyan-dışı eğitim algoritmaları |
| "Perturbation-efficient Zeroth-order Optimization for On-device Training" | 2025-04-28 | 10.1109/iccad66269.2025.11240988 | ZO donanım-dostu eğitim |
| CEM/siyah-kutu hattı (ör. GACEM) | 2020-02-17 | arXiv 2002.07236 | Dağılım-küçültme/sampling optimizasyonu |

- QUANN'ın ayrışma noktası istem düzeyinde korunmalı: **aralık-durumu (high/low) + yön çevirme + sigma adaptasyonu + 10'luk outcomes penceresi** (`qcloud_quann.py:212-234`, QW:9-14,253) — ES/CEM'den mekanizma farkı bu. Kavram düzeyi ("gradyan-dışı aday-kabul") ES hattıyla komşu.

### 2.2 "Metin = uzayda nokta bulutu" çerçevesine komşu hatlar
- **Yüksek-boyutlu/HTM hattı (çarpışma riski en yüksek konseptual alan):** "Classification Using Hyperdimensional Computing: A Review" (2020, 10.1109/mcas.2020.2988388); "In-memory hyperdimensional computing" (2020-06-01, 10.1038/s41928-020-0410-3, Nat Electronics); "HD Computing Nanosystem" (2018-11-23, arXiv 1811.09557). HTM = yüksek-boyutlu dağıtık gösterge + lokal/çevrimiçi öğrenme — quann'ın "metni uzayda temsil + gradsız eğitim" çerçevesine kavramsal komşu.
- **Metin↔nokta-bulutu:** yalnız 3D-görüş yönü eşleşti (ULIP CVPR 2023, 10.1109/cvpr52729.2023.00120; "Text to Point Cloud Localization" AAAI 2023) — nokta bulutu burada 3D sensör verisi; quann'ın çerçevesine DOĞRUDAN eşleşme YOK.
- **"Geometrik konverjans":** bu taramada doğrudan eşleşme YOK.

### 2.3 Patent korpusu (yerel + Google Patents tam-metin, 20 sorgu, 2026-12-05)
- Yerel korpus: İlgiçi eşleşme YOK. Tek aday: KR20260033545A "Training methods for ML models for probabilistic substrates" (öncelik 2023-07-11) — olasılıksal substrat eğitimi; quann istemlerinde "probabilistic substrate" geçiyorsa incelenmeli.
- **Google Patents tam-metin (5 ek sorgu: hyperdimensional+text, point cloud+text, perturbation+step-size, candidate+threshold+accept, cloud+LLM+point cloud):**
  - "metin = uzayda nokta bulutu" çerçevesine DOĞRUDAN eşleşme YOK. Nokta-bulutu+metin eşleşmeleri 3D-sahne üretimi / multimodal LLM alanlarında (Inspur CN117475089B, Salesforce US20240370718A1, Nvidia US20240420418A1) — quann'ın gradyan-dışı metin-LM çerçevesine komşu değil.
  - "geometrik konverjans + embedding": doğrudan eşleşme YOK (Qomplx deontic/token patentleri, NIDA US9798751B2 — ilgisiz).
  - "gradyan-dışı aday-kabul/eşik": doğrudan patent eşleşmesi YOK (biyometri/minority-class gürültü eşleşmeleri).
  - HDC patent tarafı: UC Regents US20220059189A1 (genom arama, 2021) + Locus US11151096B2 (yüksek-boyutlu fonksiyonel, 2020) — metin-sınıflandırma HDC'sine DOĞRUDAN değil; literatürdeki HTM hattı (§2.2) kavramsal komşu kalmaya devam ediyor.

## 3. Aileler-arası: self-collision ve tarih sırası
- Aynı mucit/sahip: Lena Software (EGO-TR:4; `ego_nn/__init__.py:6`); quann mucit alanı placeholder (G1:14).
- EGO TR önceliği 2026-03-23; quann filing tarihi BULUNAMADI. EPO Uygulama Kılavuzu / EPC Art 54(3) mantığı: EGO başvurusu (yayın ~18 ay sonra, ~2027-09) quann'dan SONRA yayınlanırsa quann'a yalnız YENİLİK ön-sanatı olur (buluş basamağı için değil); quann, EGO yayın tarihinden ÖNCE filing yaparsa çarpışma riski minimum. Kesin strateji (eş zamanlı filing / CIP / bağımlı aile) vekil onayınatabidir — bu rapor hukuki görüş vermez.
- Mekanizma örtüşmesi: YOK (karşılaştırma dosyası §3: `docs/patent/karsilastirma_EGO_vs_quann3d_2026-12-05.md`) — bu arama da aynı yönü destekliyor: EGO'nun sanat hattı (iz/üç-faktör) ile quann'ın sanat hattı (ES/HTM/geometrik) farklı.

## 4. Boşluklar ve öneriler
1. ~~SerpApi anahtarı~~ **TAMAMLANDI (2026-12-05):** anahtar kuruldu, Google Patents tam-metin ile 20 sorgu koşıldı; NVIDIA EP3745318A1 istem metni okundu ve rapora işlendi (§1.2).
2. **EPO OPS + BigQuery (opsiyonel, artık acil değil):** aile haritası + yasal durum + tam metin arşivi için; vekil zaten Espacenet/EPO register erişimine sahip.
3. **EGO makale ifşa-kanalı doğrulaması:** `ego_paper_arxiv.tex` yayınlandı mı? (arXiv/endeks 0 sonuç — ama GitHub/kongre/ResearchGate kontrol edilmedi.) `check_web_history` ile URL-bazlı doğrulama possible.
4. **Phasor Agents tarih teyidi:** arXiv gönderim tarihi 2026-01-07 (`date_check` işaretli) — rüçhan öncesi olduğunu yayıncı sayfasından doğrula; doğrulanırsa EGO buluş-basamağı savunmasında bu doküman merkezî olur.
5. **Samsung US12481871B2 istem derinleştirme:** mask-ağırlıklı artımlı öğrenme (§1.2) — vekilin istem-okuma turuna eklenmeli.
6. Bu rapordaki hiçbir "yok" iddiası mutlak değil: yanıt veren kaynaklar: arxiv/openalex/semantic_scholar (ok), Google Patents/SerpApi (ok, 20 sorgu); web aramaları sonuç vermedi; EPO OPS/BigQuery yapılandırılmadı.
