# DUZELTME NOTU — v2.0 → v2.1 (vekil geri bildirimi, 2026-12-05)

Vekilin v1/v2 metinlerine ilişkin dört maddesi üzerine yapılan düzeltmeler.
Tüm sayısal değişimler depo kayıtlarından doğrulanarak yapıldı.

## 1. QUANN: "gradyansız" iddiası ile sign-formülü çelişkisi

**Sorun:** v2.0 [0176]/[0254] `p_i ← p_i − η_q·sign(∂L/∂p_i)·step_size`
formülünü verip "gradient-free" diyordu; [0255] ise gradyanın backprop'la
hesaplandığını itiraf ediyordu. Claim 7 aynı hatayı taşıyordu.

**Düzeltme:** Ana embodiments, kodda gerçekten çalışan türevsiz
aday-kabul/geri-alma yöntemi olarak yeniden yazıldı
(`quann_cloud/src/qcloud_quann.py:207-234`: aday adım → aynı mini-batch'te
tek forward → kabul/ret → sigma küçült/büyüt → aralık ikiye böl).
Bölümler: [0175]–[0178], [0252]–[0258], FIG. 8 (yeniden çizildi), claim 7.
Sign-formülü yalnızca "gradient-free OLAYAN alternatif embodiment" olarak
kaldı ([0178], [0258]). v1'in anlatımıyla ([0041], [0108], [0117], claim 14)
aynı mekanizma artık v1=v2=kod.

## 2. Parametre / paket boyutu matematiği

**Sorun:** Tablo 1 illüstratif mi ölçülmüş mü belirsizdi; point head örneği
(512×16) tablonun kendi d_model'i (256) ile çelişıyordu; toplam n_params
karşılaştırması eğitim-only word head'i dahil edip store buffer'larını
dışarıda bırakıyordu.

**Düzeltme:**
- Tablo 1 + [0240] + [0251] + [0038] + abstract: "illüstratif mimari"
  etiketi; point head 256×16=4K ([0281], [0221], [0283]).
- [0286]'ya çıkarım-zamanı muhasebesi: geo 5,570,706 parametre (word head
  2,580,258 DAHİL, store 324,128 buffer DIŞARIDA — `train.py:200` sadece
  learnable parameters sayar) → çıkarımda 5,570,706 − 2,580,258 + 324,128
  = 3,314,576 vs baseline 5,545,506 → ~%40 küçülme (türetilmiş değer; ham
  sayılar `prototype_v2/results/train_prototype_v2_wiki2_d16t5c256*.json:37`).
- Ölçülen head küçülmesi değişmedi: 330,352 vs 2,580,258 (~7.8×,
  `prototype_v2/results/lm_head_params.json`).

## 3. [0224]: güven tanımı + olasılık açıklaması

max_dist tanımı koda hizalandı (2 × max_w ‖A_w − mean(A)‖, store
başlatmada bir kez — `prototype_v2/lm/model.py:294-297`). Ek cümle:
geometrik çıkarım yolunda sözlük üzerindeki olasılık dağılımı ÜRETİLMEZ;
yalnızca top-1 token + geometrik güven + d_min döner
(`prototype_v2/lm/model.py:528-547`). Olasılık dağılımı yalnızca eğitimde
kullanılan word head'de ([0228], claim 20 — çıkarımda kaldırılır).

## 4. CROSS-REFERENCE

[0001]/[0002]'deki `[XXXXXXX]`/`[DATE]` yer tutucuları kaldırıldı —
dosalanmış başvuru yoktu. [0001]: v1 eş zamanlı dosyalanacak related
application (gerçek başlık: "System and Method for Producing Task Outputs
and Explanation Data from a Geometric Point Cloud"); [0002]: önceden
dosalanmış başvuruya öncelik iddiası yok beyanı + v1/v2 ayrı-icat cümlesi.
Numaralar/tarihler dosyalama anında eklenecek.

## 5. Prototype Validation kayıtları

[0284]–[0289] sayıları GERÇEK deneysel kayıtlardan; ham kayıtlar
`Prototype_Validation_Kayitlari/` olarak bu pakete eklendi (15 JSON +
2 eğitim log'u + lookup tanı çıktısı + okuma rehberi).
