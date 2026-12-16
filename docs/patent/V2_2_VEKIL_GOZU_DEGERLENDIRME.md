# v2.2 — Uluslararası Patent Vekili Gözü Değerlendirme (2026-12-16)

> id: v2.2-vekil-go-degerlendirme · konu: [patent, v2.2, ön-dosyalama, eleştirel]
> durum: kapatıldı · sahiplik: vekil-göz-değerlendirme (bağımsız tur) · güncellendi: 2026-12-16 (PRISM tam-metin doğrulaması + O3 clustering-nüansı işlendi)
> desen: `docs/patent/V2_1_PATENT_DEGERLENDIRME.md` · tetik: v2.2 vekile gönderilmeden bağımsız eleştirel tur
> **Not: bu belge hukuki görüş değildir; §102/§103 (ABD) ve Art. 54/56 (EPO) değerlendirmesi ve dosyalama kararı vekilindir.**
> İncelenen: `patentson/v2/patent_v2.md` (v2.2, 905 satır, 31 claim, 289 paragraf). Önceki değerlendirmeler (V2_1, DOGRULAMA_RAPORU_v2.2) bağlam olarak alındı, doğru kabul edilmedi.

## Kapsam ve yöntem

- **Denetlendi:** tüm şartname (905 satır) + 31 claim; claim haritası metinden çıkarıldı (bağımsız {1,16,21,25,31}, bağımlı 26); paragraf sürekliliği [0001]–[0289] eksiksiz/tekrarsız (regex sayımı); şekil atıf sayımı; abartı dili taraması; [0039]/[0286]/[0282] matematiği yeniden hesaplandı; abstract kelime sayısı; claim-15/30 ve claim-25 iç tutarlılığı; kardeş başvuru v1 claim kesişimi (claim 7+9/25/27↔v1 claim 14/1(f)(i)/7/8/9); §112(f)/Art.84/Art.83/Art.123(2) perspektifi.
- **TAZE prior-art turu (canlı web, ilk-ekran):** PRISM, Modern Hopfield, prototype-distance-OOD ailesi, attractor-OOD, point-cloud-evolution aileleri tarandı; her referansın başlık+özeti bu oturumda canlı doğrulandı (arXiv/venue/patent-no).
- **Denetlenmedi / yapılmadı:** USPTO/EPO/PCT/TÜRKPATENT tam metin + CPC (G06N/G06V20/G06K/G06F17) sistematik patent araması YAPILMADI — bu vekilin işi. Web taraması tam novelty araması değildir; "bulunamadı" ≠ "ön sanat yok". Ağır komut (torch/MPS/eğitim) koşulmadı; `logs/`/`checkpoints/` dokunulmadı.
- Kanıt kuralı (AGENTS.md §13): her iç sayı `file:line`, her dış referans kimliğiyle; doğrulanamayan "kanıtsız" etiketiyle.

## ÖZET — HÜKÜM

**ÖNCE DÜZELT, sonra gönder.** v2.2 patentlenebilirlik açısından V2_1'in "DİZ" hükmünü koruyor; çekirdek kombinasyon (T-adım evrim + attractor argmin kararı + varyans/mesafe güveni + d_min OOD byproduct + hiyerarşik store + head kaldırma + INT8 paket) tek kaynakta birleşik değil. **ANCAK** pakette 4 nesnel kusur var (K1–K4) — bunlar patentlenebilirliği değil, belgenin iç tutarlılığını/drafting kalitesini bozar; vekile giderken ofis-eylemi tohumu taşırlar. Düzeltmeler küçük/mekanik (toplam ~1-2 saat), hiçbiri ölümcül değil. Claim 16/1/31 çekirdek; claim 21/25/7 en zayıf halkalar. v2.2'nin dürüst negatif verileri ([0286] 0.87% top-1, ECE 0.937) **korunmalı** (validity kalkanı) ama claim 16'nın LM-amacı için enablement/utilities'e kanca verir (N7).

## Bulgular — önem sırası

### KRİTİK (göndermeden önce düzeltilmeli — nesnel kusur/çelişki)

**K1. Claim 30 ↔ claim 15 + şartname ÇELİŞKİSİ (INT8 reader).** `patent_v2.md:887` claim 30: "…an INT8 quantized context encoder, point projection, geometric evolution operators, **geometric reader**, and attractor store." Ama `:819` claim 15: "the geometric reader is **computed in FP32**"; şartname `:256` [0113] "geometric reader … does not involve any learned parameters … computed in FP32", `:516` [0235] "(d) Geometric reader (FP32 arithmetic)", `:522` [0238] aynı. Yani claim 30, INT8 listesine geometrik reader'ı sokarak hem claim 15 ile hem de şartnamenin açık öğretisiyle çelişir → §112(b)/Art.84 belirsizlik + §112 support sorunu. **Düzelt:** claim 30'dan "geometric reader"ı INT8 listesinden çıkar veya "FP32 geometric reader" olarak ayır.

**K2. Claim 25 antecedent basis eksikleri (§112(b)/Art.84).** `:863-877` claim 25 bağımsız; içinde "the nearest **attractor point**" (`:871`), "the **initial point cloud**" (`:875`), "the **evolution** re-run" (`:875`) kullanılıyor — ama claim 25 bu öğeleri HİÇBRİNİR yerde girilmemiş (preamble "a decision of a geometric convergence neural system" diyor, attractor/initial-cloud/evolution recite etmiyor). "a point cloud" (`:865`) giriyor ama "the initial point cloud" farklı referans. → Ofis eylemi kesin. **Düzelt:** preamble'de sistemi (en az attractor point + initial point cloud + evolution) tanımla ya da bağımlı hale getir.

**K3. Abstract kelime sayısı 249 > 150 sınırı.** Hesaplanan: **249 kelime** (1731 karakter; `:905`, whitespace split). USPTO MPEP 608.01(b) ~150 kelime; EPO Guidelines ~150 kelime. 249 iki ofiste de sınırın ~66% üzerinde. Ayrıca abstract içinde paragraf atıfları ("paragraph [0039]", "paragraph [0286]") — abstract'larda standart değil. **Düzelt:** ≤150 kelimeye indir, paragraf atıflarını çıkar.

**K4. [0031] "cannot be miscalibrated" ↔ [0286] ECE 0.937 ÇELİŞKİSİ.** `:82` [0031]: yapısal güven "cannot be miscalibrated in the way softmax probabilities can." Ama `:726` [0286]: geometric confidence **ECE 0.937** (softmax baseline 0.011) — yani ölçülü prototipte yapısal güven OLASAN KADAR KÖTÜ kalibre. `:729` [0286] zaten "not a calibrated probability (ECE 0.937)" diyor. İç çelişki + abartı; muhalif bunu [0031]'i çürütmek için kullanır. **Düzelt:** [0031]'i "is not produced by a separate calibration layer / is a structural measure, not a softmax probability" diye yumuşat; "cannot be miscalibrated" mutlak iddiasını kaldır.

### ÖNEMLİ (düzelt veya vekile açık karar bırak)

**O1. [0038] "infeasible" kendi sayılarıyla desteklenmiyor.** `:96` [0038]: "<50 MB … which is **infeasible** for conventional transformer architectures with standard output heads." Ama şartnamenin own illüstratif conventional mimarisi `:546` [0250] = **~22.8 MB** — yani <50 MB, "infeasible" DEĞİL. Hiçbir yerde d_model=768/BERT-scale için 50 MB aşımı hesaplanmıyor ([0010] d=512 head=25.6M param veriyor ama toplam boyut değil). **Düzelt:** "infeasible"ı ya kaldır ya da büyük d_model'e bağla (ör. "[0010]'daki d=512 örneğinde head 25.6M param; d=768'de head ~38.4M + encoder → bütçe aşılır"). Şu haliyle kendi örneği aleyhine.

**O2. 50% (`:96`/`:548`/abstract) vs 34% (`:695`) aynı mimari için — taban uyumsuz.** [0240]-[0251] "total model size" hesabı token embedding'i (12.8M param, iki tarafta aynı) **hariç** tutuyor → 11.4 vs 22.8 MB = %50. Tablo 1 (`:687-693` [0281]) embedding **dahil** → 23.6M vs 35.6M = %34 ([0282] `:695`). Aynı "illustrative architecture" için iki farklı "küçülme" yüzdesi; metin hiç uzlaştırmıyor. [0038]'deki "total model size" ifadesi embedding hariçken yanlış. **Düzelt:** [0038]/[0251]'de "excluding the (identical) token embedding" açıkça yaz ya da %34 tabanına çek.

**O3. Claim 16'da KMeans-init bağımsız claim öğesi olarak — kapsam + icra sorunu.** `:829` claim 16: "wherein the hierarchical attractor store **is initialized by applying KMeans clustering** to a set of predicted next-points collected during a pre-training phase." (a) **Kapsam daralması:** rakip random/learned init kullanırsa claim 16 dışına çıkar — PRISM canlı doğrulamada prototipleri "i.i.d. from N(0,1), rather than … precomputed clusters" diye başlatıyor (arXiv:2607.00510 tam metin/metod — N(0,1)-init ve "dense output head … next-token logits" cümleleri bu oturumda arXiv HTML tam metninden canlı teyitli) → KMeans-init PRISM'e karşı ayırt edici AMA kapsamı feda ediyor. **Nüans (özet+tam metin):** PRISM init'te N(0,1) kullanır ama eğitimi clustering objective ile yürür ("trained with clustering objectives that anchor each prototype to coherent neighborhoods", özet) — prototipler eğitim sırasında cluster-şekilli olur; "KMeans-init bizi PRISM'den ayırır" yalnızca init anına göre doğru, eğitim dinamiğine göre değil. O3 kararı bu nüansla verilmeli. (b) **İcra güçlüğü:** cihaz claim'ini geçmiş bir yöntem adımıyla sınırlamak (nasıl kanıtlanır ki "bu satılmış LM KMeans ile init edildi?") → ürün icrası zor. **Karar:** KMeans-init'i bağımlı claim'e taşı (geniş bağımsız 16 + daraltılmış bağımlı); PRISM ayrıştırıcılığı yine de head-kaldırma + hiyerarşik store'dan gelir. Vekil kararı.

**O4. Claim 7 ↔ v1 claim 14 OTDP — doğrulandı + keskinleştirildi.** `:791` claim 7 vs `patentson/v1/patent_v1.md:372` claim 14: mekanizma neredeyse kelimesi kelimesine aynı ("candidate values … without calculating gradients … same mini-batch … acceptance condition … preceding value restored"). V2_1 "hedef farklı (attractor vs nokta konumu)" diyordu — **zayıf avuntu:** `:552` [0252] QUANN'ı "**point positions (attractor store** and/or initial point cloud)"e uyguluyor; attractor noktaları da D-uzayında nokta konumları → v1'in "parameters determining point positions" öğesiyle aynı hedef. OTDP riski V2_1'in işaretlediğinden biraz daha gerçek. TD koşulları (skill ref): ortak sahiplik şart, Cellect (PTA da düşer), Boehringer (ref. dolmuşsa etkisiz), Hubbell (sahiplik farklıysa kapalı). **Karar:** claim 7 bağımlı kalmalı (bağımsızlaştırmak OTDP'yi derinleştirir + (1+1)-ES prior-art'ı doğrudan hedefler — `LITERATUR_TARAMASI.md:40` F satırı "YÜKSEK"). TD'yi vekil değerlendirsin.

**O5. Claim 21 (OOD sistemi) kalabalıklaşan alan — taze tura yeni hit'ler.** Bu oturumda canlı doğrulanan yeni referanslar: **arXiv:2406.10579** (Alipour & SeyyedSalehi, 2024) "Robust Image Classification … Using **Attractors** in Neural Networks" — attractor-tabanlı sınıflandırma + OOD, iteratif feedback sabit-nokta sistemi, eğitim örnekleri attractor; **US12494052B2** (Rockwell Collins, veriliş 2025-12-09) — kat-başına sınıf-ortalama özellik + mesafe skoru → OOD uyarısı; **arXiv:2211.13445** (MCM), **arXiv:2402.02653** (PALM), **arXiv:2606.20913** (PROTON) — prototip-mesafe → OOD. Hiçbiri T-adım nokta-bulutu evrimini içermiyor ama "attractor + OOD" ve "centroid-mesafe → OOD" çekirdeği artık birkaç kaynakta. Fark: evrimle bağlı sinyal (varyans/d_min karar mekanizmasının byproduct'ı). KSR-benzeri kombinasyon riski (2406.10579 + Hopfield) gerçek. **Vekile:** bu seti arama listesine ekle.

### KÜÇÜK (cila)

- **S1. FIG. 2–6 detailed description'da çapalanmamış.** Tüm metinde FIG. atıf sayımı: FIG 1×2, 7×2, 8×2, 9×2, 10×2; **FIG 2,3,4,5,6 her biri ×1** (yalnız BRIEF DESCRIPTION `:112-120`). FIG 1/7/8/9/10 detailed'da çapalanıyor (`:136`, `:508`, `:468`, `:432`, `:252`) ama FIG 2 (forward pass), 3 (attractor landscape), 4 (convergence traj.), 5 (traj. açıklama), 6 (hiyerarşik store) hiçbir yerde "Referring to FIG. N" ile bağlanmamış. EPO/USPTO genelde her şeklin metinde anılmasını bekler. **Cila:** ilgili bölümlere atıf ekle.
- **S2. [0098] `:226` argümanatif dil:** "A person skilled in the art would not arrive at…" — şartnamede gereksiz ikna dili; ofis eyleminde geri tepebilir. Kaldır veya yumuşat.
- **S3. Claim 1 `:759` tekrarlı/negatif sınırlama:** "the final state P_T is **not** the initial state P_0 but a dynamically evolved state" iki kez tekrarlanıyor; T≥1 + kim-olmayan operatör için inherent. Anlam katmıyor, "kim-olmayan operatör" ile sınırlıymış gibi okunabilir. Kısalt.
- **S4. Claim 17 `:841` "a maximum distance in the attractor space" belirsiz:** [0224] `:492` belirli tanım veriyor (max_dist = 2×max_w‖A_w−mean(A)‖). Claim daha geniş; support var ama netlik notu.
- **S5. Claim 16 `:823` "each token's contextual representation" antecedent zayıf:** encoder recite edilmemiş; "contextual representation" havadan geliyor. Küçük.
- **S6. Abstract "approximately 40% in a measured prototype" ↔ [0286] `:728` "derived value; the raw counts are from the training records."** 40% ölçülmiş değil türetilmiş; abstract ifadesi gergin. Cila.
- **S7. [0221] `:486` point head örneği (256×16=4K) ↔ [0277] `:651` (512→256→16, cloud state 512-D).** Farklı embodiment örnekleri; çelişki değil ama point-head param sayısı tutarsız okunabilir. Not.

### NOT (vekil bilgisi — düzeltme değil)

- **N1. Taze prior-art seti (hepsi bu oturumda canlı doğrulandı, başlık+özet):** PRISM **arXiv:2607.00510** (COLM 2026 bildirisi; "Prototype Language Models"; sparse non-negative prototype mixture, **standart LM head W∈R^{V×d} KORUNUYOR**, prototipler **N(0,1) init — cluster DEĞİL** (eğitim clustering-objective; bkz. O3 nüansı), 130M–1.6B) → claim 16/20'ye en yakın; head-kaldırma + hiyerarşik C→V/C + KMeans-init ayrıştırıcı. **arXiv:2008.02217** (ICLR 2021, "Hopfield Networks is All You Need"; attractor retrieval ≈ attention, tek-durum) → claim 1/5/29. **arXiv:2406.10579** (attractor+OOD, bkz. O5). **US12494052B2** (centroid-mesafe OOD). **US12801731B2** (Guelph, 2026-11-17, dağılım-mesafe OOD). **arXiv:2211.13445 / 2402.02653 / 2606.20913** (prototip-mesafe OOD: MCM/PALM/PROTON). **arXiv:2503.01140** (DDEQ — point cloud fixed-point evrimi, Wasserstein gradient flow; "T-adım evrim" kavram-seviyesi prior-art). **arXiv:2506.00438** (PointODE — edge, paylaşılan parametre, Neural ODE). **US11978258B2** (Nvidia, veriliş 2024-05-07 — repoda US20250118083A1 yayın no'su var; veriliş sürümü bu). Hiçbiri tam kombinasyonu (evrim+karar+güven+OOD+hiyerarşik store+head-kaldırma+INT8) tek kaynakta birleştirmiyor — ama claim 21/25 çevresi kalabalık.
- **N2. v1↔v2.2 tam claim-kesişim haritası claim 7'nin ötesinde yapılmamış.** v1 claim 1(f)(i)/7/8/9 (nokta-kaldırma açıklama: masked single-pass re-evaluation) + claim 13/17 (INT8 paket) ↔ v2 claim 9/15/25/27/30. Mekanizmalar farklı (v1: masked tek-pass; v2: T-adım tam re-evrim) ama kavram örtüşüyor. Vekil dosyalama öncesi claim-bazlı OTDP/örtüşme haritası çıkarsın.
- **N3. [0002] `:12` "different invention" mutlak beyanı + Paris penceresi.** v1 (statik bulut) ve v2 (evrim) çekirdek farklı — beyan savunulabilir; AMA v1 de nokta-kaldırma açıklama + INT8 paket içeriği taşıyor (N2), yani "tamamen farklı icat" nüanslı. Strateji: v1'in 2026-12-09 dosyalamasından **12 aylık Paris penceresi 2027-12-09'da kapanıyor**; v2.2 o pencere içinde dosalanırsa ortak ifşa edilen öğeler için v1'den öncelik talebi mümkün. Mevcut öncelik-beyanı ([0002] "No claim of priority") savunulabilir (çekirdek T-adım evrim v1'de YOK → öncelik ana claim'lere yaramaz) ama vekil bilinçli karar versin.
- **N4. v2.2'de CRM (non-transitory computer-readable medium) claim YOK;** v1'de var (`patent_v1.md:387` claim 18). Bulut/hizmet-sağlayıcısı icrası için düşün — sona claim 32 olarak eklenebilir (numara kaymasını önlemek için).
- **N5. §101 (Alice/Mayo):** claim'ler NN mimarisi recite ediyor; ölçülü teknik etki (7.8× head `:727`, 16×/1.770× çıktı-hesabı `:98`, ~%40 inference `:728`, INT8 paket) "improvement to computer functionality" argümanı kurar (2024 AI rehberi 89 FR 58132; Ex Parte Desjardins; MPEP 2106.05(a) Ara 2025 örnekleri). **SMED** (Rule 132 beyannamesi) dosyaya eklenebilir. Claim 25 (açıklama yöntemi) §101'e en açık — ama evolution re-run'a bağlı (hesapsal süreç). EPO Art.52 teknik karakter: NN mimarisi teknik (Macedo).
- **N6. İcatçılık (Thaler/Pannu):** iş ajan-assistanlı; her claim için en az bir gerçek kişinin Pannu-katkı logu tutulsun (v1 PD-200'de mucit SERKAN KÖSE; `DOSYALAMA_KAYDI.md:48`). EPO J 8/20-J 9/20 aynı yön.
- **N7. Dürüst negatif veriler KORUNSUN ama iki-yanlı:** [0286] 0.87% top-1 (vs 17.57%), ECE 0.937, OOD varyantları şans-düzeyinde — bunlar validity kalkanı (skill tuzuğu: "dürüst negatif doğrulama silinmez"; geçersizlik saldırısına karşı). AMA examiner claim 16'nın LM-amacı (next-token prediction) için enablement/utility'sini sorgulayabilir — şartname zaten "research challenge" diyor. Ticari hikâye ayrı, şartname ayrı kalmalı.
- **N8. Dosyalama yolu:** PCT vs doğrudan ulusal vekil/kullanıcı kararı. v1 ulusal-faz limitleri (`DOSYALAMA_KAYDI.md:76-78`): US 30 ay = 2029-06-09, EP bölgesel 31 ay, TR 33 ay (geç ücret). v2.2 takvimi kendi dosyalama tarihinden başlar.
- **N9. Yayın kapısı:** `docs/paper_draft.md` (473 satır) v2.2 dosalanana kadar yayımlanmaz (EPO'da fiilen grace period yok; ABD'de yalnız kendi ifşasına 1 yıl) — `V2_2_HAZIRLIK.md:95-97` hatırlatması doğrulandı.

## Claim bazlı risk tablosu (1-31)

| # | Tip | Risk | Kısa gerekçe (kanıt) |
|---|---|---|---|
| 1 | Bağımsız yöntem | ORTA | Çekirdek kombinasyon; Hopfield+ProtoPNet+Mahalanobis tekil öğeleri biliniyor; yenilik=T-adım evrim+varyans-güven bileşimi; §103 kombinasyon riski gerçek |
| 2 | Bağımlı (1) | DÜŞÜK | Standart çift-geometrik özellikler; [0068]-[0072] support |
| 3 | Bağımlı (1) | DÜŞÜK | Paylaşılan operatör; [0092] |
| 4 | Bağımlı (1) | DÜŞÜK | Adaptif T; [0093]/[0259]-[0263] |
| 5 | Bağımlı (1) | ORTA | Mesafe-attention+neighbor-average ≈ Hopfield update (2008.02217); fark: nokta-bulutu+MLP-update |
| 6 | Bağımlı (1) | DÜŞÜK-ORTA | Attractor+variance+margin loss; margin standard, kombinasyon özgün |
| 7 | Bağımlı (1) | **YÜKSEK** | OTDP v1 claim 14 (O4) + (1+1)-ES prior-art yoğun (LITERATUR:40). Bağımlı kalsın |
| 8 | Bağımlı (1) | ORTA | Trajectory açıklama; removal ailesi (2011.03623) biliniyor; fark=T-adım re-evrim+traj. |
| 9 | Bağımlı (1) | ORTA-YÜKSEK | Nokta-kaldırma+re-run+compare = Feature Removal tanımı; v1 point-removal claim'leriyle örtüşme (N2) |
| 10 | Bağımlı (1) | ORTA | Varyans/mesafe eşik OOD; Mahalanobis/MCM/PROTON ailesi; fark=evrilmiş-bulut byproduct'ı |
| 11 | Bağımlı (1) | DÜŞÜK | Sınıflandırma embodiment |
| 12 | Bağımlı (1) | DÜŞÜK | Regresyon bin + varyans-güven aralığı |
| 13 | Bağımlı (1) | DÜŞÜK | Text tokens |
| 14 | Bağımlı (1) | DÜŞÜK | Tabular features |
| 15 | Bağımlı (1) | DÜŞÜK-ORTA | INT8 paket; v1 claim 13/17 örtüşmesi (N2); FP32-reader/INT8-store özgün |
| 16 | Bağımsız (LM) | ORTA | En yakın PRISM (canlı: head korunuyor, N(0,1) init); head-kaldırma+hiyerarşik+KMeans-init ayırıyor; KMeans-init kapsamı daraltıyor (O3) |
| 17 | Bağımlı (16) | DÜŞÜK-ORTA | 1−d_min/max_dist; PROTON benzeri 1−max-cos; netlik notu (S4) |
| 18 | Bağımlı (16) | ORTA | d_min eşik OOD; claim 10 ailesi kalabalık |
| 19 | Bağımlı (16) | ORTA | Yeni token attractor-ekle, ağırlık değişmez; kNN-LM datastore-ekle ailesi; fark=attractor-store (datastore değil) |
| 20 | Bağımlı (16) | DÜŞÜK-ORTA | Hybrid loss + inference'da head kaldırma; kNN-LM interpolate eder (kaldırmaz), PRISM head tutar. V2_1 "bağımsızlaşma adayı" işareti yerinde |
| 21 | Bağımsız (sistem OOD) | ORTA-YÜKSEK | Kalabalık: 2406.10579/US12494052B2/MCM/PALM/PROTON (O5/N1); fark=evrimle-bağlı sinyal; KSR riski |
| 22 | Bağımlı (21) | DÜŞÜK | Paylaşılan operatör |
| 23 | Bağımlı (21) | DÜŞÜK | Adaptif T (OOD'da T_max) |
| 24 | Bağımlı (21) | DÜŞÜK | Varyans = centroid'e ortalama-kare-mesafe; [0103] |
| 25 | Bağımsız (yöntem açıklama) | ORTA-YÜKSEK | Antecedent kusurları (K2) + removal ailesi + §101 en açık (N5) |
| 26 | Bağımlı (25) | DÜŞÜK | Sıkıştırılmış trajectory (centroid+varyans only); [0141] |
| 27 | Bağımlı (25) | DÜŞÜK-ORTA | Counterfactual removal; [0143]-[0144]/[0197]-[0203] |
| 28 | Bağımlı (1) | DÜŞÜK | D 8-64; [0063] support |
| 29 | Bağımlı (1) | ORTA | Negatif-mesafe softmax attention ≈ Hopfield/distance-attention; [0081] |
| 30 | Bağımlı (1) | ORTA | **K1 çelişkisi** (INT8 reader); <50 MB edge support [0038] |
| 31 | Bağımsız (sistem) | ORTA | Claim 1 aynası; §112(f)/nonce-module riski (fonksiyonel "configured to"); CRM yok (N4) |

**En güçlü claim:** 16 (hiyerarşik store + head-kaldırma PRISM'den net ayrışıyor) ve 1 (çekirdek kombinasyon; dar ama değerli). **En zayıf:** 7 (OTDP+ES prior-art), 21/25 (kalabalık alan + drafting kusuru). **Skill tuzuğu değerlendirmesi ("en güçlü fark bağımlı claim'de kalmasın"):** v2.2'nin gradyansız QUANN'ı (claim 7) EN güçlü fark DEĞİL — (1+1)-ES ailesi prior-art'ı yoğun ve v1 claim 14 zaten aynı mekanizmayı claim'liyor; bu yüzden claim 7'nin bağımlı kalması DOĞRU. Gerçek "en ayırt edici" T-adım evrim + attractor kararı (claim 1/31) zaten bağımsız. Bağımsızlaşma-adayı olarak V2_1'in işaretlediği **claim 20** (head-kaldırma) uygun aday — office action'da claim 16 daralrsa/promote edilir.

## Önceki değerlendirmelerle karşılaştırma

- **Doğrulandı (bağımsız turda yeniden hesaplandı/okundu):** [0039] matematiği (12.8M/800K=16×; (256+195)×16=7216; 12.8M/7216=1773.8→~1.770×) ✓; [0286] 7.8× (2.580.258/330.352=7,81) ✓; ~%40 inference (3.314.576 vs 5.545.506) ✓; [0001] resmî PCT no+tarih ✓; claim kümesi 31/5-bağımsız {1,16,21,25,31} ✓; [0002] öncelik-beyanı korunmuş ✓; tarih çelişkisi makbuz-esas kapatılmış ✓.
- **Yeni çıktı (önceki turlarda yoktu):** K1 (claim 30 INT8-reader çelişkisi); K2 (claim 25 antecedent); K3 (abstract 249 kelime); K4 ([0031] vs ECE 0.937); O1 ([0038] "infeasible" desteksiz); O2 (50% vs 34% taban); O3 (claim 16 KMeans-init kapsam/icra); O4'ün keskinleşmesi (attractor=point-position → OTDP daha gerçek); S1 (FIG 2-6 çapalanmamış); yeni prior-art: 2406.10579, US12494052B2, US12801731B2, MCM/PALM/PROTON, DDEQ, PointODE; PRISM ayrıntı-güncellemesi (head korunuyor + N(0,1) init → claim 16 ayrıştırıcılığı güçleniyor).
- **Geri çevrildi/yumuşatıldı:** V2_1 §6 "v1 statüsü (provisional/non-provisional) vekile sorulmalı" → çözüldü (v1 PCT dosalandı, statü sorusu anlamını yitirdi; [0001] artık resmî no taşiyor). V2_1 §2 "claim 1'in sistem karşılığı yok" → claim 31 ile çözüldü. V2_1 "~100× formulsuz" düzeltmesi doğruydu (16×/~1.770×'ye çevrildi, matematik ✓).
- **Devralınan açık karar:** claim 7 OTDP/TD (C4/D3) — vekil kararı olarak duruyor; bu tur onu iptal etmiyor, sadece "hedef farklı" avuntusunun zayıf olduğunu gösteriyor (O4).

## Hüküm + vekile öneriler

**HÜKÜM: ÖNCE DÜZELT (K1–K4), sonra vekile gönder.** Düzeltmeler küçük/mekanik (~1-2 sa); hiçbiri patentlenebilirliği değiştirmez, hepsi belge iç-tutarlılığı/drafting kalitesine dair. v2.2 patentlenebilirlik olarak V2_1 "DİZ" hükmünü koruyor: çekirdek kombinasyon tek kaynakta birleşik değil, ama claim 16 (PRISM'den head-kaldırma + hiyerarşik store ile ayrışma) ve claim 1/31 (T-adım evrim + attractor kararı + varyans güveni) savunulabilir. Claim 21/25 en zayıf (kalabalık prior-art alanı + K2 drafting kusuru); claim 7 bilerek bağımlı (OTDP+ES). Dürüst negatif veriler ([0286]) validity kalkanı — korunsun.

**Vekile somut öneriler (öncelik sırası):**
1. K1–K4 düzeltmelerini göndermeden uygula (claim 30 reader, claim 25 antecedent, abstract ≤150 kelime, [0031] yumuşat).
2. O1–O3 için karar ver: [0038] "infeasible"ı bağla/kaldır; 50%/34% tabanını uzlaştır; claim 16 KMeans-init'i bağımlı claim'e taşı (kapsam+icra).
3. O4: claim 7 OTDP/TD değerlendirmesi — ortak sahiplik + Cellect/Boehringer/Hubbell koşulları; "hedef farklı" avuntusuna güvenme.
4. N1 prior-art setini (özellikle 2406.10579, US12494052B2, MCM/PALM/PROTON, DDEQ) tam metin USPTO/EPO/PCT + CPC taramasına sok.
5. N2: v1↔v2.2 tam claim-kesişim haritası (claim 7 ötesi: point-removal, INT8 paket).
6. N3: Paris penceresi (2027-12-09) + öncelik-beyanı bilinçli kararı; N4: CRM claim ekleme düşünelim; N5: SMED dosyaya.
7. N7: [0286] negatif verilerini şartnamede bırak; claim 16 enablement'i vekil notuna al.
8. Yayın kapısı: paper_draft.md v2.2 dosalanana kadar kapalı kalsın.

---
*Künye sonu: bu değerlendirme bağımsız vekil-göz turudur; §102/§103 ve dosyalama kararı vekilindir. İç sayılar `patent_v2.md`/`patent_v1.md` file:line, dış referanslar arXiv/venue/patent-no kimliğiyle (canlı doğrulama bu oturumda). Kaynağı gösterilemeyen sayı yok; doğrulanamayan "kanıtsız" etiketiyle.*