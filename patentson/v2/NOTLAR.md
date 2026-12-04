# v2 — NOTLAR (başvuru-yeşili, vekil geri bildirimi sonrası revize)

## Bu paket ne?

"Geometric Convergence Neural System: Task Output and Interpretation via
Point Cloud Evolution" başvurusunun **v2.1** sürümü. v2.0'e karşı tek fark:
vekil geri bildirimi üzerine yapılan düzeltmeler (ayrıntı:
`DUZELTME_NOTU_vekil_geribildirimu.md`).

| Dosya | Rol |
|---|---|
| `patent_v2.pdf` | **Son PDF** (29 sayfa, A4, TNR 12pt, sayfa numaralı) |
| `patent_v2.docx` | Düzenlenebilir DOCX |
| `FIG_1.png` … `FIG_10.png` | 10 şekil (300 dpi, siyah-beyaz patent çizimi stili); FIG. 8 bu revizyonda yeniden çizildi |
| `figures_contact_sheet.png` | 10 figürün tek sayfadaki görünümü |
| `Prototype_Validation_Kayitlari/` | [0284]–[0289] sayılarının ham kayıtları (JSON + log + tanı çıktısı) |

## v2.0 → v2.1 değişiklikleri (vekil geri bildirimi)

1. **QUANN (gradyansız) bölümü:** [0175]–[0178], [0252]–[0258], FIG. 8 ve
   claim 7, kodda gerçekten çalışan **türevsiz aday-kabul/geri-alma**
   yöntemine göre yeniden yazıldı (`quann_cloud/src/qcloud_quann.py:207-234`).
   Sign-formülü yalnızca "gradient-free olmayan alternatif embodiment"
   olarak kaldı ([0178], [0258]); "gradyansız" etiketi artık yalnızca
   gradyan hesaplanmayan yöntemi anlatıyor. v1 ile tutarlı.
2. **Parametre matematiği:** Tablo 1 "illüstratif" olarak etiketlendi;
   point head örneği 512×16 → 256×16=4K düzeltildi ([0281], [0221],
   [0283], [0240], [0251], [0038], abstract). [0286]'ya çıkarım-zamanı
   muhasebesi eklendi: 5,570,706 − 2,580,258 + 324,128 = 3,314,576 vs
   5,545,506 → ~%40 (türetilmiş; ham sayılar eğitim kayıtlarından).
3. **[0224]:** max_dist tanımı koda hizalandı (2 × max‖A_w − mean(A)‖) +
   "geometrik çıkarım yolunda olasılık dağılımı yok" açık cümlesi.
4. **CROSS-REFERENCE:** yer tutucular kaldırıldı; [0001] eş zamanlı
   dosyalanacak related application ifadesine, [0002] "önceden
   dosalanmış başvuruya öncelik iddiası yok" beyanına dönüştürüldü.
   Numaralar/tarihler dosyalama anında eklenecek.
5. **Prototype Validation:** sayılar gerçekti; ham kayıtlar bu pakete
   `Prototype_Validation_Kayitlari/` olarak eklendi.

## İçerik özeti

- **30 claim**, 4 bağımsız:
  - Claim 1 — yöntem: T adım geometrik evrim operatörü + attractor kararı
    (güven skoru: varyans + attractor mesafesi; OOD: diverjens /
    yakınsama başarısızlığı)
  - Claim 7 — gradyansız attractor güncellemesi (aday-kabul; v1 claim 14
    ile aynı mekanizma)
  - Claim 16 — dil modeli (hiyerarşik attractor deposu: cluster → word)
  - Claim 21 — OOD tespiti sistemi
  - Claim 25 — açıklama yöntemi (evrim trajektorisi + nokta kaldırma sorgusu)
- **10 şekil** (FIG. 1–10).

## v1 ile ilişki

v1 ayrı bir icattır (statik bulut → simetrik küme temsili → reader;
açıklama = nokta kaldırma / bölge adlandırma / bölge payı). v2'nin
CROSS-REFERENCE bölümü v1'i eş zamanlı dosyalanacak related application
olarak referans alır ([0001]); iki başvuru birlikte sunulacaktır.
