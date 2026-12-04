# v1 — NOTLAR (inceleme için)

## Bu paket ne?

CloudLM patent başvurusunun **v1** sürümü. İki dosya var:

| Dosya | Rol |
|---|---|
| `patent_v1_original.pdf` | **Otoriter metin** — hazırlanan orijinal başvuru (35 sayfa) |
| `patent_v1.pdf` / `patent_v1.docx` | Orijinalin temizlenip biçimlendirilmiş kopyası (28 sayfa, A4, TNR 12pt) — karşılaştırma ve inceleme kolaylığı için |

İkisi aynı metindir; tek fark biçimlendirmedir (satır/sayfa numaraları
atılmış, satır sonu kırılmaları birleştirilmiştir). Esas alınacak belge
`patent_v1_original.pdf`'tir.

## İçerik özeti

- **18 claim**, 3 bağımsız:
  - Claim 1 — yöntem (context encoder → nokta projeksiyonu → çift-geometri
    encoder → simetrik küme temsili → reader → çıktı + açıklama motoru)
  - Claim 16 — sistem
  - Claim 18 — kayıt ortamı
- **8 şekil** (FIG. 1–8); `figures_contact_sheet.png` hepsini tek sayfada gösterir.
- Açıklama mekanizması üç operasyona dayanır: nokta kaldırma etkisi (122),
  bölge adlandırma (124), bölge payı değişimi (126).

## v2 ile ilişki

Bu başvuru, v2 ("Geometric Convergence Neural System") başvurusunun
**related application**'ı olarak referans verilecektir. İki icat ayrıdır:
v1'de nokta bulutu **statiktir** (evrim, attractor, OOD tespiti yoktur);
v2'de bulut T adım boyunca evrim operatörleriyle değişir ve karar
attractor'lara yakınlıkla alınır. Ayrı başvuru olarak sunulmalarının
nedeni budur.
