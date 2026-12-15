# v2 — NOTLAR (v2.2: dosyalama-öncesi düzeltmeler)

## Bu paket ne?

"Geometric Convergence Neural System: Task Output and Interpretation via
Point Cloud Evolution" başvurusunun **v2.2** sürümü. v2.1→v2.2 farkı: v1'in
PCT dosyalama makbuzuna dayalı düzeltmeler (ayrıntı:
`DUZELTME_NOTU_v2_2.md`). v2.0→v2.1: vekil geri bildirimi düzeltmeleri
(`DUZELTME_NOTU_vekil_geribildirimu.md`).

| Dosya | Rol |
|---|---|
| `patent_v2.pdf` | **Son PDF** (A4, TNR 12pt, sayfa numaralı) |
| `patent_v2.docx` | Düzenlenebilir DOCX |
| `FIG_1.png` … `FIG_10.png` | 10 şekil (300 dpi, siyah-beyaz patent çizimi stili); FIG. 8 v2.1'de yeniden çizildi |
| `figures_contact_sheet.png` | 10 figürün tek sayfadaki görünümü |
| `Prototype_Validation_Kayitlari/` | [0284]–[0289] sayılarının ham kayıtları (JSON + log + tanı çıktısı) |

## v2.1 → v2.2 değişiklikleri (2026-12-15/16 — dosyalama-öncesi düzeltmeler)

Kaynak hüküm: `docs/patent/V2_2_HAZIRLIK.md` (C1–C5 + D1–D4) +
`docs/patent/V2_1_PATENT_DEGERLENDIRME.md` (tester 16✓/2✗ kapalı).

1. **[0001] resmî referans (C2/D1):** v1 dosalandı → "co-pending U.S.
   application ... to be filed concurrently ... will be inserted upon filing"
   yerine: **International Application No. PCT/TR2026/051780, filed on
   December 9, 2026** (RO/TR, ePCT). Kaynak + sha256 + limit tablosu:
   `docs/patent/DOSYALAMA_KAYDI.md`. Tarih çelişkisi: V2_1 notu "13 Ara"
   demişti; resmî makbuz "09 Ara 2026" → **makbuz esas** (sebep
   doğrulanmadı; §13.4). [0002] değişmedi (öncelik-beyanı hâlâ doğru).
2. **"[0039] + abstract ~100×" düzeltmesi (C3/D2):** hiçbir türetmeye
   uymayan "~100×" → açık tüetimli **16×** (düz store: 50.000×256=12,8M MAC
   vs 50.000×16=800K) / **~1.770×** (hiyerarşik: (256+195)×16≈7.216;
   12,8M/7.216=1.773,8). 7.8× ([0286]) "farklı metrik (parametre sayısı,
   V=20.002)" olarak işaretlendi — karıştırılmamalı.
3. **Claim 31 eklendi (D4, sona):** claim 1'in sistem karşılığı (cihaz
   üreticisine karşı kapsam — V2_1 değerlendirme §2 önerisi). 1–30
   numaraları + "of claim N" atıfları kaymadı.
4. **Claim 7 KORUNDU (C4/D3):** v1 claim 14 ile aynı gradyansız
   aday-kabul/geri-alma mekanizması → OTDP riski vekile işaretli
   (terminal disclaimer koşulları: skill `patent-prior-art-assessment` →
   `references/abd-uygunluk-ve-icatcilik-odp.md`). Silme/daraltma vekil
   kararı; spec'teki QUANN bölümü ([0175]–[0178], [0252]–[0258]) kalıyor.
5. **Belge hatası (C5):** "4 bağımsız" başlığı altında 5 claim
   listeleniyordu (claim 7 BAĞIMLI) → "31 claim, 5 bağımsız (1, 16, 21,
   25, 31)"; claim 7 bağımlı notuna taşındı.
6. **Başlık (C1):** "(v2.0)" → "(v2.2)".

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
   (Numaralar/tarihler v2.2'de eklendi — bkz. yukarı madde 1.)
5. **Prototype Validation:** sayılar gerçekti; ham kayıtlar bu pakete
   `Prototype_Validation_Kayitlari/` olarak eklendi.

## İçerik özeti

- **31 claim**, 5 bağımsız:
  - Claim 1 — yöntem: T adım geometrik evrim operatörü + attractor kararı
    (güven skoru: varyans + attractor mesafesi; OOD: diverjens /
    yakınsama başarısızlığı)
  - Claim 16 — dil modeli (hiyerarşik attractor deposu: cluster → word)
  - Claim 21 — OOD tespiti sistemi
  - Claim 25 — açıklama yöntemi (evrim trajektorisi + nokta kaldırma sorgusu)
  - Claim 31 — sistem: claim 1'in cihaz karşılığı (v2.2'de eklendi)
  - Bağımlı dikkat: claim 7 — gradyansız attractor güncellemesi (aday-kabul;
    v1 claim 14 ile aynı mekanizma; OTDP notu vekilde)
- **10 şekil** (FIG. 1–10).

## v1 ile ilişki

v1 ayrı bir icattır (statik bulut → simetrik küme temsili → reader;
açıklama = nokta kaldırma / bölge adlandırma / bölge payı). v1 **dosalandı**:
PCT/TR2026/051780, 09 Aralık 2026, RO/TR (ePCT; kanıt:
`docs/patent/DOSYALAMA_KAYDI.md`). [0001] artık dosyalanan başvuruyu
numarasıyla anıyor; [0002] öncelik-beyanı değişmedi (farklı icat).
v2.2'nin dosyalama yolu (PCT mi, doğrudan ulusal mı) vekil/kullanıcı kararı.