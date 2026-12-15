# patentson/v2 — Geometric Convergence Neural System (v2.2)

Dosyalama-öncesi düzeltme sürümü (v2.2 = 15–16 Ara 2026): [0001] artık
dosyalanan v1'i resmî numarasıyla anıyor (PCT/TR2026/051780, 09 Ara 2026,
RO/TR — kanıt: `docs/patent/DOSYALAMA_KAYDI.md`); "[0039]/abstract ~100×"
açık tüetimli 16×/~1.770× oldu; claim 31 (sistem) sona eklendi. Değişiklik
listesi + gerekçeler: `DUZELTME_NOTU_v2_2.md`.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `patent_v2.md` | **Final kaynak** (905 satır, 31 claim) |
| `patent_v2.pdf` | **Son PDF** (A4, TNR 12pt, sayfa numaralı) |
| `patent_v2.docx` | Düzenlenebilir DOCX (ara çıktı) |
| `FIG_1.png` … `FIG_10.png` | 10 şekil (300 dpi, siyah-beyaz patent çizimi stili); FIG. 8 v2.1'de yeniden çizildi |
| `figures_contact_sheet.png` | 10 figürün tek sayfadaki görünümü (inceleme için) |
| `build_pdf.py` | Markdown → DOCX → PDF hattı |
| `draw_figures.py` | FIG. 1–10 çizimi |
| `make_contact_sheet.py` | figures_contact_sheet.png üretimi (PIL) |
| `Prototype_Validation_Kayitlari/` | [0284]–[0289] sayılarının ham kayıtları (15 JSON + 2 log + 1 tanı txt + okuma rehberi = 19 dosya) |
| `NOTLAR.md` | Paket notu (v2.0 → v2.1 → v2.2) |
| `DUZELTME_NOTU_vekil_geribildirimu.md` | Vekil geri bildirimi düzeltme notu (v2.0→v2.1) |
| `DUZELTME_NOTU_v2_2.md` | v2.1→v2.2 düzeltme notu (makbuz + türetim + claim 31) |
| `DOGRULAMA_RAPORU_v2.1.md` | v2.1 bağımsız doğrulama raporu (18 iddia, 16✓/2✗) |

## v2.1 → v2.2 (dosyalama-öncesi düzeltmeler, 2026-12-15/16)

1. [0001]: resmî PCT referansı (PCT/TR2026/051780, 09 Ara 2026, RO/TR) —
   "to be filed concurrently" ifadesi artık yanlış olduğundan kaldırıldı.
2. [0039]+abstract: "~100×" → 16× (düz store) / ~1.770× (hiyerarşik),
   açık türetimli; 7.8× ([0286]) ayrı metrik olarak işaretli.
3. Claim 31 (sistem) sona eklendi — mevcut numaralar/atıflar kaymadı.
4. Claim 7 korundu; OTDP/terminal-disclaimer notu vekilde (silme vekil kararı).
5. "4 bağımsız" belge hatası düzeltildi → 5 bağımsız (1, 16, 21, 25, 31).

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
   başvuru ifadesi, [0002] öncelik-beyanı. (Numaralar v2.2'de eklendi.)
5. **Prototype Validation:** ham kayıtlar `Prototype_Validation_Kayitlari/`.

## İçerik

- **31 claim**, 5 bağımsız:
  - Claim 1 — yöntem: T adım evrim operatörü + attractor kararı (`patent_v2.md:751`)
  - Claim 16 — dil modeli (`patent_v2.md:821`)
  - Claim 21 — OOD tespiti sistemi (`patent_v2.md:849`)
  - Claim 25 — açıklama yöntemi (`patent_v2.md:863`)
  - Claim 31 — sistem: claim 1'in cihaz karşılığı (`patent_v2.md:889`)
  - Bağımlı dikkat: claim 7 — gradyansız attractor güncellemesi (`patent_v2.md:791`;
    v1 claim 14 ile aynı mekanizma — OTDP notu vekilde)
- **10 şekil** (FIG. 1–10).
- v2'nin anahtar kavramları metinde yoğun: attractor=183, evolution=83,
  converge=52, out-of-distribution=13, confidence=38
  (`grep -oi` ile `patent_v2.md` üzerinde sayıldı; çekimli formlar dahil;
  v2.2'de claim 31 + [0039] genişlemesiyle arttı).
  v1'de bu kavramlar 0 (ayrı icat; bkz. `patentson/v1/`).

## Yeniden üretim

```bash
python3 patentson/v2/draw_figures.py        # FIG_1.png .. FIG_10.png
python3 patentson/v2/make_contact_sheet.py  # figures_contact_sheet.png
/opt/homebrew/bin/python3 patentson/v2/build_pdf.py  # patent_v2.pdf + patent_v2.docx
```

Bağımlılıklar: `python-docx` (homebrew python3), `matplotlib`, `Pillow`,
LibreOffice (`soffice`).

## Not

- v1 ile ilişki: v1 ayrı bir icattır (statik bulut → küme temsili → reader;
  evrim/attractor yoktur). v1 **dosalandı**: PCT/TR2026/051780, 09 Ara 2026
  (RO/TR) — [0001] numarayı veriyor; [0002] öncelik-beyanı değişmedi.
- 2026-12-15/16: v2.2 — dosyalama-öncesi düzeltmeler (yukarıda).
- 2026-12-05: v2.1 — vekil geri bildirimi düzeltmeleri.