# v2.1 patent değerlendirmesi (2026-12-13)

> Değerlendirme notu — yenilik/hukuki hüküm DEĞİLDİR; §102/103 değerlendirmesi ve dosyalama kararı vekilindir.
> Tetik: v1'in dosalanması (2026-12-13) + v2.1'in vekile gönderim öncesi son turu.
> İncelenen belge: `patentson/v2/patent_v2.md` (v2.1; 893 satır, 30 claim).
> Kardeş notlar: `patentson/v2/NOTLAR.md`, `patentson/LITERATUR_TARAMASI.md`,
> `docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md`, `docs/patent/FRAUD_EXPLAIN_PATENT_DEGERLENDIRME.md`.

## 1. Hüküm (kısa)

**DİZ — v2.1 dosalanmalı; ama portföyün ana kalesi v1'dir, v2.1 onun üstüne oturan mimari katmandır.**
Dört bağımsız claim (1, 16, 21, 25) mimari aileyi kapatıyor ve spec teknik olarak sağlam
(tester 16✓/2✗, `DOGRULAMA_RAPORU_v2.1.md:9`). Dosyalama öncesi **4 düzeltme** ve vekile
**1 yeni prior-art paketi** şart (§5, §4). Beklenti: §103 itirazına açık, daraltma pazarlığı
olağan; LM embodiment'ı ölçümde baseline'ın gerisinde — patent bunu dürüstçe yazıyor, bu korunmalı.

## 2. Claim yapısı

| Claim | Tip | Kapsam | Satır |
|---|---|---|---|
| 1 | Bağımsız (yöntem) | T adım evrim + en yakın attractor kararı + varyans/mesafe güveni | `patent_v2.md:751` |
| 7 | Bağımlı (1) | Attractor'ın gradyansız aday-kabul ile güncellenmesi | `:791` |
| 16 | Bağımsız (LM) | Hiyerarşik attractor deposu (C→V/C) + KMeans başlatma + geometric lookup | `:821` |
| 21 | Bağımsız (sistem) | Varyans/mesafe eşiğiyle OOD | `:849` |
| 25 | Bağımsız (yöntem) | Trajektori + nokta kaldırma açıklaması | `:863` |

- NOTLAR "4 bağımsız" derken claim 7'yi de listeliyor (`NOTLAR.md:42-51`); claim 7 bağımlıdır — belge hatası.
- Claim 1'in **sistem karşılığı yok** (yalnız yöntem); cihaz üreticisine karşı sistem claim'i eklenmesi önerilir.

## 3. Ölçülen etki (spec §N — ham kayıt `prototype_v2/results/`)

| Etki | Sayı | Kaynak | Yorum |
|---|---|---|---|
| Çıkarım head'i | 330.352 vs 2.580.258 → ~7,8× küçük | `patent_v2.md:727` | Sağlam, ölçülmüş mimari kazanç |
| Çıkarım toplam parametre | ~%40 küçük (3.314.576 vs 5.545.506) | `:728` | Türetilmiş, aritmetiği doğrulandı (tester ✓) |
| LM PPL (paylaşılan word head) | 343,18 vs 318,89 | `:722` | Geometric yol baseline'ın gerisinde |
| LM top-1 (word head kaldırılmış) | %0,87 vs %17,57 | `:723` | En zayıf nokta; spec "research challenge" diyor |
| LM ECE | 0,937 vs 0,011 | `:726` | Yapısal güven kalibre değil (spec açık) |
| LM OOD AUROC | 0,716 vs 0,643 (5 varyant ort.) | `:724-725` | Varyantlar karışık: bazıları şans düzeyinde |
| SST-2 doğruluk / ECE / OOD | %85,45 vs %86,30 / 0,052 vs 0,090 / 0,583 vs 0,620 | `:710-713` | ECE iyi, OOD zayıf |

Not: [0039]/abstract'daki "~100× çıktı-katmanı hesap azalması" (`:98`, `:893`) kendi formülüyle
uyuşmuyor: V=50.000, d_model=256 → standart 12,8M; düz store (K=V) 800k → **~16×**; hiyerarşik
lookup (C+V/C=451) → ~7,2k → ~1.700×. "100×" ikisinin arasında, türetimi gösterilemiyor.

## 4. Yeni prior-art (2026-12-13, bu not; Dec 5 taramasında YOK)

| Referans | Kimlik | v2.1'e eşleme | Fark |
|---|---|---|---|
| **PRISM: Prototype Language Models** | arXiv:2607.00510, gönderim 1 Tem 2026 (başlık+özet 2026-12-13'te doğrulandı) | LM tahmini yoğun yol yerine **öğrenilmiş prototip deposundan**; prototipler eğitim örneklerine kümeleme hedefiyle bağlanıyor; 130M–1,6B, rakip doğruluk → **claim 16 + 20** | Karar "sparse mixture", argmin değil; hiyerarşik C→V/C store yok; evrim/güven/OOD yok. Ama "head yerine prototip yolu" artık tek başına ayrıştırıcı değil |
| Proto-LM | ACL 2023 Findings, `2023.findings-emnlp.261` | LLM fine-tuning'de prototip tabanlı içsel açıklanabilirlik → claim 25 | Karar mekanizması değil, embedding yorumu; kaldırma sorgusu yok |
| ProtoPNet ("This Looks Like That") | arXiv:1806.10574 (NeurIPS 2019) | Prototip mesafesiyle sınıflandırma + açıklama → claim 1/11/25 | Statik parça prototipleri; bulut evrimi/varyans güveni/OOD yok |
| Modern Hopfield ("Hopfield Networks is All You Need") | arXiv:2008.02217 (2020) | Saklı desen = attractor; güncelleme yakınsar; dikkat ile denklik → claim 1/5/29 | Tek durumlu ilişkisel geri çağırma; nokta bulutu, varyans güveni, head değişimi yok |

Patent tarafında en yakın aday değişmedi: **US10755188B2** (NxGen, "attractor assisted AI",
prio 2017-10-18; `LITERATUR_TARAMASI.md:26,58`) + AtomBeam attractor-laten ailesi.
Tam metin taraması (EPO/PCT/USPTO) hâlâ yapılmadı (`LITERATUR_TARAMASI.md:14-16`) — vekilin işi.

## 5. Dosyalama öncesi düzeltmeler

1. **[0001] artık yanlış** (`:10`): "to be filed concurrently herewith" — v1 bugün dosalandı;
   gerçek başvuru no + tarih yazılmalı ("filed on ... and assigned application no. ...").
2. **[0039] + abstract "~100×"** (`:98`, `:893`): ya ~16×'e çekilmeli ya da hiyerarşik lookup
   varsayımı açık yazılmalı (o zaman ~1.700×). Sayı formülsüz kalmamalı.
3. **Başlık satırı** (`:3`) hâlâ "(v2.0)"; v2.1 olarak düzeltilmeli (vekil yazışması v2.1 diyor).
4. **Claim 7 ↔ v1 claim 14**: mekanizma birebir aynı (v1: "without calculating gradients ...
   same mini-batch ... acceptance ... restored", `patentson/v1/patent_v1.md:372`; v2: `:791`);
   hedef farklı (attractor vs nokta konumu) ama OTDP/çift-patent riski gerçek. Karar: claim 7'yi
   bırak **veya** terminal disclaimer'ı kabul et — disclaimer iki patentin süresini ve icrasını birbirine bağlar.

## 6. Strateji

- v1 ana kale (statik bulut çekirdeği + açıklama + INT8 + tabular/fraud); v2.1 mimari hat.
  Bütçe kısıtı varsa v1 prosecution'ı öncelikli.
- **Yayın kapısı:** v2.1 dosalanana kadar CloudLM/mimari makalesi yayımlanmamalı —
  EPO'da fiilen grace period yok; ABD'de yalnız kendi ifşasına 1 yıl istisna.
- v1'in statüsü (provisional/non-provisional) [0001] metnini ve 12 ay takvimini belirler; vekile sorulmalı.
- Claim 20 (eğitimde word head, çıkarımda kaldırma) en az kapsanmış özellik; ilk office action'da
  bağımsızlaştırmaya hazır tutulmalı.

## 7. Sınır

Bu not uzman/hukuki görüş değildir. İç sayılar spec + ham kayıtlardan (file:line verildi);
dış referanslar arXiv/ACL kimlikleriyle 2026-12-13'te doğrulandı. Nihai değerlendirme vekilindir.
