# patentson/v2 — Geometric Convergence Neural System (v2.0) — Final

Başvuru-yeşili (filing-ready) final sürüm. İç değişiklik takibi kaldırıldı;
`[XXXXXXX]` / `[DATE]` yer tutucuları vekilin doldurması için bırakıldı.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `patent_v2.md` | **Final kaynak** (891 satır, 30 claim) |
| `patent_v2.pdf` | **Son PDF** (28 sayfa, A4, TNR 12pt, sayfa numaralı) |
| `patent_v2.docx` | Düzenlenebilir DOCX (ara çıktı) |
| `FIG_1.png` … `FIG_10.png` | 10 şekil (300 dpi, siyah-beyaz patent çizimi stili) |
| `figures_contact_sheet.png` | 10 figürün tek sayfadaki görünümü (inceleme için) |
| `build_pdf.py` | Markdown → DOCX → PDF hattı |
| `draw_figures.py` | FIG. 1–10 çizimi |

## Final işlemi (çalışma taslağından ne kaldırıldı)

- `[REVISED]` (4) ve `[NEW]` (7) işaretleri — çevreleyen metin korundu
- "All 7 corrections integrated..." başlık notu
- `## DRAWINGS (Descriptions for Patent Draftsperson)` placeholder bölümü
- `## CHANGE LOG (v1.0 -> v2.0)` bölümü (bu README'de özetleniyor)

**Korundu:** `[XXXXXXX]` / `[DATE]` yer tutucuları (4 adet) —
CROSS-REFERENCE bölümündeki provisional/non-provisional başvuru numaraları.

## İçerik

- **30 claim**, 4 bağımsız:
  - Claim 1 — yöntem: T adım evrim operatörü + attractor kararı
    (`patent_v2.md:749`)
  - Claim 16 — dil modeli (`patent_v2.md:819`)
  - Claim 21 — OOD tespiti sistemi (`patent_v2.md:847`)
  - Claim 25 — açıklama yöntemi (`patent_v2.md:861`)
- **10 şekil** (FIG. 1–10).
- v2'nin anahtar kavramları metinde yoğun: attractor=170, evolution=79,
  converge=50, out-of-distribution=12, confidence=33
  (`grep -oi` ile `patent_v2.md` üzerinde sayıldı; çekimli formlar dahil).

## Yeniden üretim

```bash
python3 patentson/v2/build_pdf.py      # patent_v2.pdf + patent_v2.docx
python3 patentson/v2/draw_figures.py   # FIG_1.png .. FIG_10.png
```

Bağımlılıklar: `python-docx`, `matplotlib`, LibreOffice (`soffice`).

## Not

- v1 ile ilişki: v1 ayrı bir icattır (statik bulut → küme temsili → reader;
  evrim/attractor yoktur). v2'nin CROSS-REFERENCE bölümü v1'i related
  application olarak referans alır.
- 2026-12-04: [0284]–[0289] (Prototype Validation) gerçek prototip sayılarıyla
  yeniden yazıldı (kaynak `prototype_v2/results/`); avukat düzeltme notu
  `DUZELTME_NOTU_patent_v2.md` (zip'te `v2/` altında).
