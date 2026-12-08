# Vekil — CloudLM_Degisiklikler.pdf Taslak İnceleme ve Ek Öneriler (Tur 3)

**Tarih:** 2026-12-07 · **Kapsam:** `CloudLM_Degisiklikler.pdf` (taslak metin) + `CloudLM_Sekiller.pdf`
**Yöntem:** tam metin taraması (1461 satır extract) + her teknik iddia için kod/kayıt çapraz kontrol + tester doğrulama kapısı.
**Kapı sonucu:** 34 iddia → **32✓ · 1✗ · 1 KANITSIZ** (tester, `dogrulama2_sonuc.md`, 2026-12-07).
*(Not: tester özet satırı "33✓" yazmış; madde-madde tabloda ✓ sayısı 32 — atırlanan tablo esas alınmıştır.)*

---

## 1. Teknik düzeltmeler (aksiyon gerekli)

### 🔴 RED-1 — [0040] "D is an integer selected from 3 to 64" → D=128 ile çelişiyor
- **İddia:** `degisiklikler.txt:308` — "D is an integer selected from 3 to 64."
- **Çelişki:** `checkpoints/wiki_checkpoints_r2_cloud_attn_200k_d128/wiki_cloud_best.pt`
  → `config.d_cloud_dim = 128`, `epoch = 10`, `ppl = 58.554`, projeksiyon ağırlığı `to_nd.proj.2.weight` shape `(128, 256)`.
  Yani iddia aralığının **dışında eğitilmiş** bir dil koşusu repoda mevcut.
- **Öneri (üç seçenek, vekilin tercihi):**
  1. Aralığı genişlet: "3 to 128" (veya "for example 8 to 128").
  2. Aralığı 3–64 bırak ama D=128'yi "raporlanan örnekler dışında keşif varyantı" diye açıkça işaretle.
  3. Üst sınırı kaldır: "an integer selected according to the task."
- **Destekleyen örnekler sağlam:** D=32 (`wiki_checkpoints_32d`, d_cloud_dim=32, ppl 4.077) ve D=64
  (`r10_200k_d64`, d_cloud_dim=64, ppl 85.261) checkpoint config'leriyle doğrulandı; D=8 tabular
  (`fraud/src/qcloud_fraud.py:49` + `deploy/manifest.json` `"D": 8`).

### 🟠 KANITSIZ (2. tur devri) — [0115] sayısal kayıt
- **Metin:** `degisiklikler.txt:952-961` — w≈0.30972, aralık [−2.061, 2.680], sigma≈0.168,
  aday≈1.107, sonrası üst sınır≈0.708, sigma≈0.205.
- **Durum:** depo geneli grep — `0.30972` yalnız patent metinlerinde (bu dosya + `patent_v1.md`) ve
  `aml/data/elliptic/.../elliptic_txs_features.csv:235` (`0.3097225062937962`) — bu son isabet Elliptic ham
  veri setinde rastgele bir özellik değeri; `[−2.061, 2.680]` aralığı veya σ≈0.168 ile eşleşmiyor, **geçersiz kanıt**
  (sayısal tesadüf, QUANN eğitim izi değil). **Ölçüm/log kaydı yok.** İç tutarlılık ✓:
  `(0.30972+1.107)/2 = 0.70836 ≈ 0.708`; `0.168×1.22 = 0.20496 ≈ 0.205`.
- **Öneri:** ya kaynağı (log/JSON) ver, ya da spesifik sayıları çıkarıp genel kural tarifiyle bırak.

### 🟡 SARI — [0114] "1.22 times sigma" (yuvarlama)
- **Metin:** `degisiklikler.txt:945`; **kod:** `quann_cloud/src/qcloud_quann.py:63` `grow = 1.0/0.82 ≈ 1.21951`.
- Fark ~%0.04; metin zaten "exemplary motor settings" diye hedge ediyor (`:946`) → **kabul edilebilir**.
- **İsteğe bağlı:** "approximately 1.22" veya "the reciprocal of 0.82".

---

## 2. Format / tracked-change artefaktları (nihai PDF'te temizlenmeli)

**Paragraf-içi çift varyant (eski/yeni) — yalnız NEW kalmalı:**
| Paragraf | Satır | Not |
|---|---|---|
| [0019] | 128-134 | "delivered package sizes" vs "deploy-graph storage footprints" |
| [0035] | 266-267 | cümle birebir iki kez + "relationships.Each" |
| [0049] | 382+388 | iki varyant birleşik |
| [0071] | 556+558 | iki varyant birleşik |
| [0106] | 846+851 | iki [0106] bloğu |
| [0111] | 897+905 | iki varyant birleşik |
| [0112] | 915-916 | iki varyant birleşik |
| [0114] | 933+938 | iki varyant birleşik |
| [0115] | 952-956 | iki varyant birleşik |

**Boşluk kayıpları:** [0029]:216 "chain.In" · [0035]:267 "relationships.Each" · [0108]:879 "embodiment.The latter"

**🔴 Claim düzeyinde (hukuki metin — kritik):**
- **Claim 1(c):** `:1239` — iki varyant birleşik ("…selected point pairs;(c) calculating… comprising… difference vector… Euclidean distance")
- **Claim 4:** `:1286` — varyant çifti + "pairs.The" boşluk kaybı
- **Claim 14:** `:1345` — varyant çifti + "candidate.The" boşluk kaybı
- **Claim 16(c):** `:1374` — iki varyant birleşik
- **Claim 18(c):** `:1416-1417` — iki (c) maddesi birleşik
- NEW varyantlar daha spesifik (difference vector + Euclidean distance). Her claim için **tek varyant** seçilmeli.

---

## 3. Yeşil liste — doğrulandı, vekil güvenle kullanabilir
| İddia | Kanıt |
|---|---|
| [0029] sinusoidal PE + Transformer + LayerNorm, projeksiyondan önce | `cloudlm/model.py:182-198, 234-240, 305-312` |
| [0035] T = Linear→GELU→Linear→Tanh | `cloudlm/model.py:30-33` |
| [0040] D=8 tabular / D=32 / D=64 dil | `qcloud_fraud.py:49` + `manifest.json`; checkpoint config'leri |
| [0084] ilk-8 sembol + stopword filtresi + ilk-3 ad | `complaints/src/explain_region.py:66-71` |
| [0086] iki bölge aynı etiketi taşıyor (gerçek) | `complaints/results/region_map.json` region 2 & 4 |
| [0106] 528.9/138.2 KB | `fraud/results/edge_eval.json:15-16` |
| [0106] 548.4/5.4/16.5 KB | `fraud/results/deploy/manifest.json:18,21,23` |
| [0112] aday = w + d·σ·(U−L), [L,U]'ya clip | `qcloud_quann.py:193-202` |
| [0114] kabul `max(0.02, 0.82σ)` / red flip + `(w+c)/2` + `min(0.6, ·)` | `qcloud_quann.py:217-228, 60-63` |
| FIG 8 W=5 H=2 | `contextcloud/model.py:127-128, 258-259` |

---

## 4. 2. tur devri (zaten `VEKIL_SORU_CEVAP2.md`'de işaretli)
- **[0129] "eight fields" → "twelve raw fields"** (12 ham IBM kolonu → 13 nokta; `manifest.json` `K=13`).
- **v2 notu:** "eight fields" `docs/patent/pct_v2/DESCRIPTION_EN_ADAY.md:98,142,230`'da da geçiyor — v2 dosyalamada düzeltilecek.