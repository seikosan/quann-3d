# patentson/v2 — Geometric Convergence Neural System (v2.1) — Final

Başvuru-yeşili final sürüm (v2.1 = vekil geri bildirimi sonrası revizyon).
CROSS-REFERENCE yer tutucuları (`[XXXXXXX]` / `[DATE]`) **kaldırıldı**;
yerine eş zamanlı dosyalanacak related application ifadesi geldi ([0001]–[0002]).

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `patent_v2.md` | **Final kaynak** (893 satır, 30 claim) |
| `patent_v2.pdf` | **Son PDF** (29 sayfa, A4, TNR 12pt, sayfa numaralı) |
| `patent_v2.docx` | Düzenlenebilir DOCX (ara çıktı) |
| `FIG_1.png` … `FIG_10.png` | 10 şekil (300 dpi, siyah-beyaz patent çizimi stili); FIG. 8 v2.1'de yeniden çizildi |
| `figures_contact_sheet.png` | 10 figürün tek sayfadaki görünümü (inceleme için) |
| `build_pdf.py` | Markdown → DOCX → PDF hattı |
| `draw_figures.py` | FIG. 1–10 çizimi |
| `make_contact_sheet.py` | figures_contact_sheet.png üretimi (PIL) |
| `Prototype_Validation_Kayitlari/` | [0284]–[0289] sayılarının ham kayıtları (15 JSON + 2 log + 1 tanı txt + okuma rehberi = 19 dosya) |
| `NOTLAR.md` | Paket notu (v2.0 → v2.1 değişiklikleri) |
| `DUZELTME_NOTU_vekil_geribildirimu.md` | Vekil geri bildirimi düzeltme notu |

## v2.0 → v2.1 (vekil geri bildirimi, 2026-12-05)

1. **QUANN:** [0175]–[0178], [0252]–[0258], FIG. 8, claim 7 → kodla örtüşen
   türevsiz aday-kabul yöntemi (`quann_cloud/src/qcloud_quann.py:207-234`).
   Sign-formülü yalnızca "gradient-free olmayan alternatif" olarak kaldı.
2. **Parametre matematiği:** Tablo 1 "illüstratif" etiketli; point head
   512×16 → 256×16=4K ([0221], [0281], [0283]); [0286]'ya çıkarım-zamanı
   muhasebesi eklendi (5,570,706 − 2,580,258 + 324,128 = 3,314,576 vs
   5,545,506 → ~%40; türetilmiş).
3. **[0224]:** max_dist tanımı koda hizalandı + "geometrik çıkarım yolunda
   olasılık dağılımı yok" açık cümlesi.
4. **CROSS-REFERENCE:** yer tutucular kaldırıldı; [0001] eş zamanlı
   başvuru ifadesi, [0002] öncelik-beyanı. Numaralar dosyalama anında.
5. **Prototype Validation:** ham kayıtlar `Prototype_Validation_Kayitlari/`.

## İçerik

- **30 claim**, 4 bağımsız:
  - Claim 1 — yöntem: T adım evrim operatörü + attractor kararı (`patent_v2.md:751`)
  - Claim 7 — gradyansız attractor güncellemesi (aday-kabul; `patent_v2.md:791`)
  - Claim 16 — dil modeli (`patent_v2.md:821`)
  - Claim 21 — OOD tespiti sistemi (`patent_v2.md:849`)
  - Claim 25 — açıklama yöntemi (`patent_v2.md:863`)
- **10 şekil** (FIG. 1–10).
- v2'nin anahtar kavramları metinde yoğun: attractor=175, evolution=80,
  converge=51, out-of-distribution=13, confidence=37
  (`grep -oi` ile `patent_v2.md` üzerinde sayıldı; çekimli formlar dahil).
  v1'de bu kavramlar 0 (ayrı icat; bkz. `patentson/v1/`).

## Yeniden üretim

```bash
python3 patentson/v2/draw_figures.py        # FIG_1.png .. FIG_10.png
python3 patentson/v2/make_contact_sheet.py  # figures_contact_sheet.png
python3 patentson/v2/build_pdf.py           # patent_v2.pdf + patent_v2.docx
```

Bağımlılıklar: `python-docx`, `matplotlib`, `Pillow`, LibreOffice (`soffice`).

## Not

- v1 ile ilişki: v1 ayrı bir icattır (statik bulut → küme temsili → reader;
  evrim/attractor yoktur). v2'nin CROSS-REFERENCE bölümü v1'i eş zamanlı
  dosyalanacak related application olarak referans alır ([0001]).
- 2026-12-05: v2.1 — vekil geri bildirimi düzeltmeleri (yukarıda).
