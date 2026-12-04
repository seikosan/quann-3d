# patentson/v1 — CloudLM Patent Başvurusu (v1)

**Otoriter belge:** `patent_v1_original.pdf` (vekilin PDF'i, 35 sayfa).
Bu dizindeki diğer dosyalar, o PDF'in temiz markdown çevirisi ve v2 stiliyle
biçimlendirilmiş PDF/DOCX — inceleme ve karşılaştırma içindir.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `patent_v1_original.pdf` | **Otoriter** — vekilin PDF'i (35 sayfa) |
| `patent_v1.md` | Temiz markdown (satır/sayfa numaraları atıldı, satır sonu kırılmaları birleştirildi; 401 satır) |
| `patent_v1.pdf` | v2 stiliyle biçimlendirilmiş PDF (28 sayfa, A4, TNR 12pt, sayfa numaralı) |
| `patent_v1.docx` | Düzenlenebilir DOCX (ara çıktı) |
| `FIG_1.png` … `FIG_8.png` | 8 şekil (çizim PDF'inden çıkarıldı) |
| `figures_contact_sheet.png` | 8 şeklin tek sayfadaki görünümü (inceleme için) |
| `build_pdf.py` | Markdown → DOCX → PDF hattı |

## İçerik

- **18 claim**, 3 bağımsız:
  - Claim 1 — yöntem (`patent_v1.md:339`)
  - Claim 16 — sistem (`patent_v1.md:376`)
  - Claim 18 — kayıt ortamı (`patent_v1.md:387`)
- **Mekanizma:** statik nokta bulutu → simetrik küme temsili → reader.
  Açıklama = nokta kaldırma etkisi (122) / bölge adlandırma (124) /
  bölge payı değişimi (126).
- **8 şekil** (FIG. 1–8).
- v1 metninde v2'nin anahtar kavramları geçmez:
  attractor=0, evolution=0, converge=0, out-of-distribution=0, confidence=0
  (`grep -oi` ile `patent_v1.md` üzerinde sayıldı).

## Yeniden üretim

```bash
python3 patentson/v1/build_pdf.py   # patent_v1.pdf + patent_v1.docx
```

Bağımlılıklar: `python-docx`, LibreOffice (`soffice`).

## Not

- `patent_v1.md` otomatik temizlenmiştir (satır/sayfa numaraları, kırık
  satırlar). Vekilin PDF'i ile birebir metin karşılaştırması gerekiyorsa
  `patent_v1_original.pdf` esas alınır.
- v2 ile ilişki: v2'nin CROSS-REFERENCE bölümü v1'i "related application"
  olarak referans alır; iki başvuru ayrı icatlar olarak sunulur.
