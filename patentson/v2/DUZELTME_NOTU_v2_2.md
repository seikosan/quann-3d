# DUZELTME_NOTU — v2.1 → v2.2 (2026-12-15)

v2.2 = dosyalama-öncesi düzeltme sürümü. Kapsam kararı: 5 Ara sonrası ölçümler
(R12 significance, headroom, fraud deploy_v2, edge latency) v2.2 malzemesi DEĞİL
(retrieval ekseni DİZME — ENTROPI değerlendirmesi; fraud LOO zaten v2.1 ailesinde
claim'li) — yalnız düzeltmeler. Kaynak hüküm: `docs/patent/V2_2_HAZIRLIK.md`
(C1–C5 + D1–D4) + `docs/patent/V2_1_PATENT_DEGERLENDIRME.md` (tester 16✓/2✗ kapalı).

## Uygulanan düzeltmeler

| # | Nerede | Değişiklik |
|---|---|---|
| C1 | :3 başlık | "(v2.0)" → "(v2.2)" |
| C2 | :10 [0001] | "co-pending U.S. application ... to be filed concurrently ... number will be inserted upon filing" → resmî referans: **International Application No. PCT/TR2026/051780, filed on December 9, 2026** (RO/TR, ePCT). Kaynak: `docs/patent/DOSYALAMA_KAYDI.md` (makbuz sha256 69007e01...). [0002] değişmedi (öncelik-beyanı + farklı icat ayrımı hâlâ doğru). |
| C3 | :98 [0039] + abstract | "approximately 100×" (hiçbir türetmeye uymuyordu) → **açık türetimli 16× (düz store K=V) / ~1.770× (hiyerarşik C=256+V/C)** + 7.8× ([0286]) "farklı metrik (parametre sayısı, V=20.002)" ayrımı. |
| C4 | claim 7 (:791) | **KORUNDU** (D3): v1 claim 14 ile aynı gradyansız aday-kabul/geri-alma mekanizması → OTDP riski vekile işaretli. Silme/daraltma vekil kararı; QUANN bölümü spec'te ayrımcı özellik olarak kalıyor. Terminal disclaimer koşulları (ortak sahiplik, Cellect: PTA da düşer, referans dolmuşsa etkisiz, sahiplik farklıysa kapalı — Hubbell): skill `patent-prior-art-assessment` → `references/abd-uygunluk-ve-icatcilik-odp.md`. |
| C5 | NOTLAR.md + README.md | "4 bağımsız" başlığı altında 5 claim listeleniyordu (claim 7 BAĞIMLI — V2_1 değerlendirme §2 "belge hatası") → "31 claim, 5 bağımsız (1, 16, 21, 25, 31)"; claim 7 bağımlı notuna taşındı. |
| D4 | claim 31 (:889, SONA) | Claim 1'in **sistem karşılığı** eklendi (cihaz üreticisine karşı kapsam — V2_1 değerlendirme §2 önerisi). Mevcut 1–30 numaraları + "of claim N" çapraz atıfları KAYMADI. |

## Sayı kanıtı (§13)

- 16× = 12.800.000 / 800.000 (tam bölünebilir: 50.000×256 vs 50.000×16).
- ~1.770× = 12.800.000 / 7.216 = 1.773,8 → 1.770'e yuvarlandı. (Hazırlık belgesi
  EK-A'daki "~1.700×" yuvarlaması düzeltildi: 1.773,8 en yakın onluğa 1.770 —
  §13.3 "birim çevirimi elle yapma / türetimi yaz".)
- 7.8× = 2.580.258 / 330.352 ([0286]; kaynak
  `Prototype_Validation_Kayitlari/lm_head_params.json`).
- PCT no + tarih: `basvuru/P80012-PCT_Dosyalama_Makbuzu.pdf` (sha256 69007e01...).
- Tarih çelişkisi: V2_1 değerlendirme "13 Ara" demişti; makbuz "09 Ara 2026" →
  makbuz esas; sebep doğrulanmadı (uydurulmadı).

## Doğrulama

- grep `patent_v2.md` (905 satır): "100×|concurrently herewith|inserted upon
  filing" → **0 eşleşme**.
- PDF: `build_pdf.py` ile yeniden üretildi (docx + pdf; homebrew python3 + soffice).
- Zip: `Quann_CloudLM_Patent_Basvurulari_v1_v2.zip` deseniyle yenilendi.
- Bağımsız tester doğrulama turu: `DOGRULAMA_RAPORU_v2.2.md` (desen:
  `DOGRULAMA_RAPORU_v2.1.md`, her iddia file:line + ✓/✗/kanıtsız).

## Vekil-göz eleştirel tur düzeltmeleri (2026-12-16)

Bağımsız "uluslararası vekil gözü" turu (`docs/patent/V2_2_VEKIL_GOZU_DEGERLENDIRME.md`,
hüküm: **ÖNCE DÜZELT**) 4 KRİTİK + ÖNEMLİ kusur buldu. Mekanik olanlar `patent_v2.md`'ye
tek atomik geçişle uygulandı (her biri "tam 1 eşleşme" assertion'ıyla; claim 31 + paragraf
289 değişmedi, abstract 249→139 kelime):

| # | Nerede | Değişiklik |
|---|---|---|
| K1 | claim 30 (:887) | "geometric reader" INT8 listesinden çıktı → "an FP32 geometric reader, and an INT8 attractor store" (claim 15/[0113] hizalı; INT8-reader belirsizliği giderildi). |
| K2 | claim 25 preamble (:863) | antecedent girildi ("of the type that evolves an initial point cloud over T evolution steps and determines an output as a nearest attractor point to a centroid of an evolved point cloud") → "the nearest attractor point"/"the initial point cloud"/"the evolution" dayanak buldu; bağımsız claim korundu. |
| K3 | abstract (:905) | 249 → **139 kelime** (USPTO/EPO ~150); paragraf atıfları + sayma listeleri atıldı, çekirdek + ölçülen 7.8×/16×/1.770× korundu. |
| K4 | [0031] (:82) | "It cannot be miscalibrated..." kaldırıldı → "structural measure rather than a softmax probability ... (measured calibration: paragraph [0286])" ([0286] ECE 0.937 çelişkisi giderildi). |
| O1 | [0038] (:96) | "infeasible for conventional" koşulla değişti: d_model'e bağlandı (d=512 → [0010] 25.6M head; d=256 → [0250] 22.8 MB bütçe içinde). |
| O2 | [0251] (:548) | %50 (embedding hariç) ↔ [0282] %34 (dahil) uzlaştırıldı: "(excluding the identical token embedding ...; the parameter-count comparison including the embedding is approximately 34%, paragraph [0282])". |

**Vekil kararı (dokunulmadı):** O3 claim 16 KMeans-init'i bağımlı claim'e taşıma (kapsam↓/icra↑)
· O4 claim 7 OTDP/terminal disclaimer · claim 21/25 kalabalık prior-art seti (arXiv:2406.10579,
US12494052B2, MCM/PALM/PROTON, DDEQ 2503.01140, PointODE 2506.00438) vekilin USPTO/EPO/CPC
arama listesine. Kaynak: `docs/patent/V2_2_VEKIL_GOZU_DEGERLENDIRME.md`.

## Gönderim turu düzeltmeleri (Ö1–Ö3, 2026-12-16)

Bağımsız "gönderim-paketi" denetimi (`docs/patent/V2_2_GONDERIM_DEGERLENDIRME.md`, hüküm:
**ÖNCE DÜZELT** — 0 KRİTİK, 3 ÖNEMLİ) artifact kusurları buldu; hepsi uygulandı:

| # | Nerede | Değişiklik |
|---|---|---|
| Ö1 | `patent_v2.md` [0037]/[0098]/[0144]/[0211]/[0230] sonları | 5 literal `**` markdown kalıntısı (eşleşmeyen bold) silindi → pdf+docx yeniden üretildi. Doğrulama: PDF/DOCX/zip-ici `**` = **0**. |
| Ö2 | mektup §1 manifest ↔ zip | manifest zip'te olmayan dosyaları listeliyordu → `vekil_yanit_taslak.md`, `v2/patent_v2.md`, `v2/DOGRULAMA_RAPORU_v2.2.md`, `LITERATUR_TARAMASI.md`, `v2/inceleme/` (2 inceleme) zip'e eklendi (54→**61 girdi**); paket kendi-kendine yeter. |
| Ö3 | kanıt zinciri | `DOGRULAMA_RAPORU_v2.2.md` C-düzeltmelerini (`913bb72`) doğrular; K1–K4/O1–O2 + Ö1–Ö3 **final metinde** yeniden doğrulandı (GONDERIM raporu, 2026-12-16). Mektup §1'de açık. |
| K4 (çizim) | [0053] (:136) | "system 100" → "system" (FIG 1'de 100 rakamı yok; 110 serisi var). |

**Build notu:** `build_pdf.py` python-docx ister — çıplak `python3` (miniforge-base) docx'siz;
`/opt/homebrew/bin/python3` (3.14, docx VAR) + `/opt/homebrew/bin/soffice` kullanılmalı.
Zip: extract→replace→re-zip (staging), `--delete` yok.

**Küçük (bekleyen, engel değil):** K5 wiki2 80/10/10 split JSON'da `n_train/n_val/n_test: null`
(log'dan teyit edilebilir — sebep uydurulmadı) · S1/N1 FIG 2–6 detailed description'da çapalanmamış
(cila; vekile bırakıldı). Kaynak: `docs/patent/V2_2_GONDERIM_DEGERLENDIRME.md`.