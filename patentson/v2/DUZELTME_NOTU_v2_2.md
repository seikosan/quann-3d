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