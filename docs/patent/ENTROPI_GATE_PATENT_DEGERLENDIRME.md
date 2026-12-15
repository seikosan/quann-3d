# Entropi-kapılı retrieval — patent uygunluk değerlendirmesi (v2.1-dışı yeni başvuru adayı)

> Durum: değerlendirme notu — yenilik, patentlenebilirlik veya hukuki kapsam hükmü DEĞİLDİR;
> son söz patent vekilindadır. Tarih: 2026-12-13. Yazan: ana oturum.
> Tetik: kullanıcı kararı 2026-12-13 — "(b) entropi-kapılı retrieval'ı v2.1-dışı yeni
> patent başvurusu olarak değerlendir".
> Kardeş notlar: `docs/research/uncertainty_gate_bridge.md` (iç v2.1 komşuluk analizi),
> `docs/patent/PRIOR_ART_TARAMA_STRATEJISI.md`.

## Karar özeti (HÜKMÜ)

**BU EKSENDE YENİ BAŞVURU DİZME.** Mekanizmanın her çekirdek öğesinin doğrudan dış
prior-art'ı var; dört öğenin üçü tek referansta (**kNN-LM**, arXiv 1911.00172, ICLR 2020):
harmanlama formülü `p = (1−λ)·p_LM + λ·p_kNN` + indeksin **kendi eğitim verisinden**
kurulması + λ'nın **validation'da** ayarlanması. Entropi>τ kapısı ise TARG (2511.09803),
L-RAG (2601.06551) ve EDAR (2609.35831; τ da val'de seçilir) tarafından birebir
örtülüyor. Kalan tek ayrıştırıcı — backprop'suz nokta-bulut LM omurgası — tek başına
klasik obviousness hedefi ("bilinen yöntem + bilinen mimari ailesine uygulama"; TARG
açıkça "model agnostic" der). Ölçülen etkimiz (PPL ↓ ~%19-20) kNN-LM'in **bilinen**
ewith'iyle uyumlu → "beklenmedik etki" argümanı zayıf.

**ÖZ-DÜZELTME (§13.7):** 2026-12-12 oturumunun önerisi ("yeni başvuru olarak
değerlendir — en yüksek getirili") prior-art taramasından **önce** yapıldı. Bu tarama
öneriyi GERİ ÇEVDİ; düzeltme bu dosyaya + RESEARCH.md pointer'ına yazıldı.

**Bunun yerine (daha yüksek beklenen değer):** (1) araştırma katkısı olarak konumlandırma
(§4), (2) yeni başvuru yine istenirse daha güçlü aday: **fraud açıklanabilirliği**
(v2.1 metninde yok — teyitli; alan, entropi-kapılı RAG'a göre daha seyrik).

## 1. İncelenen mekanizma (QUANN tarafı, iç kaynaklar)

| Öğe | Değer / tanım | Kaynak |
|---|---|---|
| Kapı kuralı | `H(p_cloud) > τ → p = (1−λ)·p_cloud + λ·p_index`; aksi hâlde pure | `hybridgate/gate.py` (`mix_log_prob`), `hybridgate/README.md` |
| İndeks | BPE-follower arama dağılımı, train split'ten; tam indeks = 159888 cümle | `hybridgate/run_eval.py --index-size` |
| τ/λ seçimi | VAL'da seçilir, DONMUZ; TEST tek evaluation | `hybridgate/run_eval.py` |
| Omurga | CloudLM nokta-bulut LM, backprop'suz eğitim (QUANN-Cloud) | `cloudlm/model.py` |
| Ölçülen etki | 3-seed ΔPPL −16.0…−17.0 (−19.3…−20.0%); per-example Wilcoxon p 5.9e-84…3.9e-96; seed-level p=0.25 (exact n=3, p<0.05 imkânsız) | `hybridgate/results/significance_3seed.json` (2026-12-13 08:30) |
| v2.1 kapsamı | `patentson/v2/patent_v2.md`: "retriev" **0 hit**; entropi/entropy 8 hit (hepsi cross-entropy loss, [0161]-[0163]); "gate" hit'leri alt-dize yanlış-pozitifi (aggre**gate**d, propa**gate**) | grep, 2026-12-13 (bu oturum) |

v2.1'in yakın claim'leri aynı mekanizma DEĞİL: claim 4 (bulut varyansı → evrim adımı
sayısı uyarlaması, `patentson/v2/patent_v2.md:773`), claim 10 (varyans/attractor
mesafe eşiği → OOD işaretleme, `:807-809`); komşuluk analizi `uncertainty_gate_bridge.md`
"Patent v2.1 kapsam notu" bölümünde. (Bridge notu ayrıca sürüm etiketi farkını işaretler:
`patent_v2.md:3` başlığı "v2.0" der, `NOTLAR.md:5-7` v2.1 olarak tanımlar — etiket ne
derse desin, retrieval claim metninde YOK: 0 hit.) → Mekanizma v2.1-dışı: Teyitli.

## 2. Dış prior-art (web taraması, 2026-12-13)

| # | Referans | Yıl | Mekanizma | Bizimle örtüşme |
|---|---|---|---|---|
| 1 | **kNN-LM** — arXiv 1911.00172 (ICLR 2020; atıf ~1590 [GS tarama 2026-12-13]) | 2019 | `p = (1−λ)·p_LM + λ·p_kNN`; datastore **orijinal LM eğitim verisi olabilir**; **λ validation'da tune**; ek eğitim yok; Wikitext-103 SOTA PPL 15.79 (−2.9 puan) | **Harman formülü + öz-korpus indeksi + val-tuning: 4 çekirdek öğeden 3'ü** |
| 1b | **Drozdov et al.** — EMNLP 2022 Findings (2022.findings-emnlp.218) | 2022 | **Adaptive-λ kNN-LM**: `P' = λq·P_kNN + (1−λq)·P_LM`; λq = f(sorgu, retrieved dokümanlar) — semantik-benzerlik kovaları, **VAL'de tune**; Wikitext-103 +4% PPL; n-gram örtüşme analizi | **Sorguya-bağlı harman ağırlığı ailesi — bizim λ'ın adaptif hali, 2022'de yayımlı** |
| 1c | **Lookaside-LM** (github.com/RiceSouffle/Lookaside-LM) · **He et al. 2021** (Drozdov atfı) · **NN Speculative Decoding** (NeurIPS 2024) | 2021-24 | Lookaside: kNN-LM'de **entropi kapısı** `λ = λ_max·σ(a·H+b)` (H = next-token entropisi) + dürüst başarısızlık analizi: entropi kapısının sabit-λ üstüne katkısı +0.01-0.10% bandı (entropi "hangi token'ı memory kazanır"ın sinyalidir, "kaç nat kazandırır"ın değil; komşu-mesafe sinyalleri üstün). NeurIPS 2024: λt = σ(retrieval-skoru/τ) güven-enterpolasyonu | **Mekanizmamızın kendisi açık kaynakta: entropi → harman ağırlığı + başarısızlık-kipi analizi** |
| 2 | **TARG** — arXiv 2511.09803 | 2025 | Training-free kapı: ortalama token entropisi / top1-top2 margin / small-N varyans; **skor > eşik → retrieve**; retrieval −%70-90, EM/F1 korunur; "model agnostic" | entropi>τ kapı kuralı |
| 3 | **L-RAG** — arXiv 2601.06551 | 2026 | **Predictive entropy kalibre eşiği aşınca ancak pahalı chunk retrieval** (τ=0.5 → EM korunur, retrieval −%8; τ=1.0 → −%26; SQuAD 2.0, N=500, Phi-2) | Kapı kuralı (sözcük düzeyinde aynı) |
| 4 | **EDAR** — arXiv 2609.35831 | 2026-09 | Entropi router (RAG ↔ long-context); **eşik held-out validation'da maliyet-doğruluk süpürmesiyle seçilir**; token −%70.7, escalation %18.2 (LongBench v2) | Kapı + **val-seçimli τ** (bizim protokol öğemiz) |
| 5 | **DualResearch** — EMNLP 2026 Findings (2026.findings-emnlp.875) | 2026 | "Entropy-gated fusion": normalize entropi → kanal ağırlıkları (−H üzerinden softmax) | Terim + mekanizma ailesi |
| 6 | **Entropy-Based Decoding** — NAACL 2025 (2025.naacl-long.236) | 2025 | Retrieved dağılımları entropi-ağırlıklı harman: w = exp(−H/τ)/Σ + contrastive | Entropi-türevli harman ağırlığı |
| 7 | **CK-PLUG** — ICLR 2026 | 2026 | Parametrik/bağlamsal dağılım füzyonu tek α ile; **α entropi-tabanlı otomatik** (el ile α yok) | Dağılım harmanlaması |
| 8 | Aile: FLARE (2305.06983, EMNLP 2023), Self-RAG (ICLR 2024), Adaptive RAG (2403.14724), SUGAR (2501.04899), ETC (2511.09980), Know-Before-You-Fetch (2606.29959), INTRYGUE (EMNLP 2026 main.2236), AB-RAG | 2023-26 | Belirsizlik/güven-kapılı retrieval ailesi | Aile yoğunluğu |

**Tarama kapsamı ve sınırı:** 2026-12-12/13 tarihli 6 web sorgusu (entropi-kapılı
retrieval ailesi; kNN-LM; adaptive/gated kNN-LM).
SİSTEMATİK patent veritabanı taraması (USPTO/EPO/Turkpatent claim arama) YAPILMADI —
o iş vekilindir; bu not yalnız akademik/web literatürüne dayanır.

## 3. Öğren-düzeyi eşleme + claim adayları

| Bizim öğe | Prior-art | Durum |
|---|---|---|
| Entropi > τ → retrieval/harman etkinleşir | TARG, L-RAG, EDAR, Drozdov 2022 (λq), Lookaside-LM (σ(a·H+b)) | BİLİNİYOR |
| `(1−λ)·p_cloud + λ·p_index` harmanı | kNN-LM (aynı formül), Drozdov 2022 (λq adaptive), CK-PLUG | BİLİNİYOR |
| İndeks = kendi eğitim korpusu | kNN-LM ("original LM training data") | BİLİNİYOR |
| τ/λ VAL'de seçimi, TEST tek koşu | kNN-LM (λ val), EDAR (τ val) | BİLİNİYOR (zaten protokol = teknik özellik değil) |
| Omurga: backprop'suz nokta-bulut LM | (bulunamadı) | AYRIŞTIRICI — ama "bilinen kapı + bilinen mimari ailesi" obviousness hedefi; TARG "model agnostic" |
| BPE-follower indeks (aynı 20k vocab uzayı) | kNN-LM (embedding-uzayı kNN) | Kurulum düzeyinde fark |
| 3-seed + per-example Wilcoxon + CPU yeniden üretilebilirlik | — | Patentlenebilir konu değil |

**Claim adayları ve risk:**

- **C1 (geniş):** "LM dağılımının entropisi hesaplanır, eşik aşılınca indeksten
  retrieval/harman yapılır" → novelty KIRILMIŞ değil, TAMAMEN örtük: #1-#4 kombinasyonu
  her öğeyi içeriyor; birleştirme motivasyonu prior-art'ın KENDİ içinde var
  (TARG: retrieval çağrısını kapıla; kNN-LM: öz-korpus harmanı). **Ret riski: çok yüksek.**
- **C2 (orta):** C1 + "gradyan geri yayılımı olmadan eğitilmiş nokta-bulut LM + ortak
  BPE uzayında subword indeks" → omurga ayrıştırıcısı hayatta kalır ama examiner yolu
  açık: kNN-LM + TARG + bilinen nokta-bulut mimari ailesi; etkimiz bilinen etkiyle
  uyumlu → "beklenmedik etki" zayıf. **Risk: yüksek.**
- **C3 (dar QUANN-sistem):** verilebilirlik görece yüksek, ama kapsam çok dar;
  icra değeri düşük. **Risk: orta-yüksek, değer: düşük.**

Maliyet çıpası [Tahmin — teklif değil]: vekil destekli ABD provisional hazırlığı
~6-15 K$ bandı. Verilebilirlik olasılığı düşük (C1/C2) + kapsam dar (C3) ile
karşılaştırıldığında beklenen değer NEGATİF.

**Kendi ölçümümüzden dürüst not (novelty'yi DAHA da zayıflatır):** gate_rate =
0.787-0.807 (6 seed; `hybridgate/results/significance_6seed.json`) → kapı ~%80
AÇIK; mekanizmamız seçici bir kapıdan çok "çoğu token'a sabit λ=0.3 harmanı"na
yakın. **Sabit-λ ablation KOŞULDU ve ÖLÇÜLDÜ (13 Ara, commit a816b78) — bu not
eskiden "KOŞULMADI" diyordu (geri çekildi, §13.7):** `hybridgate/results/
headroom_s42/43/44.json` (VAL-only; 15 Ara yeniden koşum: s42/s43 birebir eşleşti) —
kapı (τ=1.5) vs sabit-harmanlama (τ=-1, λ=0.3) marjı yalnız +0.46…+0.53 VAL PPL;
oracle-λ tavanı sabit harmanlamanın ~20.2-20.7 PPL altında (harmanlama tek başına
headroom'un ~%43-45'ini, kapı ~%1.2-1.5 marj ekliyor); entropi-dekil: örnek başına
harmanlama kazancı entropiyle monoton artıyor (−0.06→+0.39; kurtarma %1.7→%42.6) →
**kapı hipotezi DOĞRULANDI (mekanizma gerçek, marjı küçük)**. Lookaside'ın bulgusu
(sabit λ bellek değerinin ~%84'ünü yakalar; entropi kapısının katkısı +0.01-0.10%)
ölçümümüzle uyumlu. −19-20%'lik etkinin ana kaynağının harmanlamanın kendisi
(kNN-LM ailesi), kapısının ikincil olduğu — **artık çıkarım değil: ölçüm**. Etkinin
gerçekliği/yeniden üretilebilirliğini zayıflatmaz; ama "adaptive gating" iddiasını
patent için bitirir.

## 4. Bunun yerine ne yapılsın (öneri)

1. **Araştırma katkısı konumlandırması (önerilen):** sağlam ampirik paket — 3-seed +
   per-example p ≤ 3.9e-96 + protokol-karışık sağlamlık (eski-clip s42/s43 + düzeltmeli
   s44'te etki −19-20% tutarlı) + worst-case=pure özelliği (kapı hiç açılmasa sonuç pure
   — monotone bozulma yok) + CPU-only yeniden üretilebilirlik. Hedef: niş paper /
   teknik rapor (workshop bandı). Yenilik iddiası UYGULAMA düzeyinde olur:
   "backprop'suz nokta-bulut LM'de entropi-kapılı eğitim-korpusu harmanlamasının ilk
   gösterimi (tarama kapsamımızda)" — yayımlanabilir, patentlenebilir değil.
   Karşılaştırma iskeleti hazır: Lookaside-LM (sabit λ ≈ değerin %84'ü; entropi
   kapısı +0.01-0.10%) + Drozdov 2022 (adaptive λq) spektrumunda bizim rejim
   (tam-train indeks 159888, λ=0.3, gate_rate ~0.80, −19-20%, 3-seed) küçük-LM /
   öz-korpus ucunda ölçülmüş nadir bir nokta.
2. **Defansif yayımlama:** sonuçlar yayımlanırsa başkalarına karşı prior-art oluşur;
   depo kayıtları zaten var (`RESEARCH.md` + `hybridgate/results/significance_3seed.json`).
3. ~~daha güçlü aday = fraud açıklanabilirliği~~ → **GERİ ÇEVRİLDİ (2026-12-13, §13.7):** bu bölüm
   eskiden "fraud açıklanabilirliği v2.1 metninde YOK (teyitli)" diyordu — **bu yanlış**. LOO
   attribution mekanizması v2.1 metninde ZATEN claim'li: `patentson/v2/patent_v2.md` claim 25 (:863),
   claim 27 (:881 "remove selected point → re-run evolution → compare"), [0024](j) (:68), [0052] (:128),
   [0138] (:310), [0144] (:322), [0198]-[0199] (:438-440) — ana oturum grep doğrulaması; ayrıca evrensel
   çekirdek (`docs/patent/evrensel/geometry_dual_use_core_v1.md:54,103,107`) + tabular embodiment
   (`docs/patent/tabular/patent_tabular_explain_v1.md:84,119`). Yeni başvuru kendi ailesiyle ÇİFT-PATENT
   çakışması yaratır, kapsam katkısı sıfır. Tam değerlendirme: `docs/patent/FRAUD_EXPLAIN_PATENT_DEGERLENDIRME.md`
   (hüküm: DİZME — aday ADIM 0'da öldü; dış prior-art aktarımı: Occlusion-1 1711.06104, ML-LOO 1906.03499,
   fraud-XAI doygunluğu 2512.16037 — bağımsız doğrulanmadı, hüküm iç kapsam bulgusuna dayanır).
4. Kullanıcı C2/C3 başvurusunda ısrar ederse: vekil incelemesi ZORUNLU
   (kNN-LM, TARG, L-RAG, EDAR, DualResearch taramada olmalı). Bu not hukuki tavsiye değildir.

## Ölçüm künyesi (bu notta atıflananQUANN sayıları)

| Ölçüm | Model / kol | Kaynak |
|---|---|---|
| 3-seed ΔPPL −16.0…−17.0; per-example p 5.9e-84…3.9e-96; seed p=0.25 | CloudLM d64 combined_cap (s42/43/44) | `hybridgate/results/significance_3seed.json` (2026-12-13 08:30) |
| fraud FP32 AUC-ROC 0.9520 / hybrid precision 0.0538 | fraud full-scale yeniden eğitim (CPU) | `fraud/results/edge_eval_full_scale.json`; RESEARCH.md Son Deneyler |

Bu notta yeni model/eğitim/deney yapılmadı; sayılar mevcut koşuların dosyalarından okundu.