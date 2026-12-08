# VEKİLE SORU–CEVAP — 2. Tur (v1 Güncel Taslak, 6 Soru)

**Konu:** v1 başvurusunun (CloudLM) güncel taslağı (`CloudLM_Degisiklikler.pdf`,
değişilik-izli; paragraf numaraları [00xx] bu taslağa ait) hakkında vekilin
ilettiği 6 soru + dosalanma öncesi 2 kırmızı not.
**Biçim:** 1. turla aynı (`VEKIL_SORU_CEVAP.md`): her yanıt **kısa cevap** →
**teknik ayrıntı (kanıt)** → **METNE ETKİSİ**. Hakem kuralı: kod ile metin
çelişirse kod hakemdir.
**Doğrulama beyanı:** Bu dokümandaki her sayı bağımsız doğrulayıcı turdan
(37 iddia / 37 ✓ / 0 ✗, 2026-12-07) geçti; her sayı `dosya:satır` veya
"canlı çalıştırma" ile bağlı. Soru 4/5/6'ya eklenen 4 kod parçası kaynak
satırlarıyla birebir satır-diff'ten geçti (2026-12-07; girintiler listeye
göre ofsetli, içerik aynı). Depo atıfları mucit tarafı kanıtıdır; vekilin
depoya erişmesi gerekmez.

---

## Soru 1 — Çift geometrisi: |i|, |j| skalar mı D-vektörü mü; genişlik D+4 mü 3D+2 mi?

**Kısa cevap:** İkisi de kodda var — sürüme bağlı. Güncel dil kodu 3D+2 kullanır;
eski (fraud) sürüm D+4. Taslağın [0047]'deki "iki alternatif" ifadesi kod
geçmişi tarafından desteklenir. Tek nüans: güncel kodda |i|, |j| **skalar normlar
D slota replike edilir** — bilgi olarak skaldır, genişlik olarak 3D+2.

**Teknik ayrıntı:**

- Güncel formül: `cloudlm/model.py:63-64`
  ```python
  pair_input_dim = 3 * d_cloud_dim + 2  # diff(D)+dist(1)+cos(1)+|i|(D)+|j|(D)
  ```
  Bileşenler sırası: fark vektörü (D) + Evklid mesafesi (1) + kosinüs (1) + |i| (D) + |j| (D).
- |i|, |j| skalar normların D slota açılması: `cloudlm/model.py:163-168`
  (`norm_i.unsqueeze(-1).expand(-1, d_cloud_dim)` → `torch.cat`).
- Legacy D+4 yolu: `cloudlm/model.py:90-91` (`old_pair_in = d + 4`); eski
  checkpoint ağırlıklarının yeni katmana uyarlanması `:104-106`.
- Fraud checkpoint'inde fiili genişlik D+4: D=8 → `cloud_encoder.pair_mlp.0.weight`
  shape `(64, 12)` (`fraud/results/quann_full_hybrid.pt`, torch.load ile doğrulandı).
- Dil checkpoint'lerinde 3D+2: R4-d32 → `(256, 98)` = 3·32+2; R4-d64 → `(256, 194)`
  = 3·64+2 (`checkpoints/wiki_checkpoints_r4_d32_200k`, `..._r4_d64_200k`).
- Formül değişikliği commit **41b9ff2**'de (`git log -S "3 * d_cloud_dim + 2"` tek
  commit gösterir). Not: `RESEARCH.md:36-37`'deki 814a468 atfı yanlış — o commit
  yalnız legacy-ağırlık düzeltme refactor'ü.

**METNE ETKİSİ:** [0047] iki alternatifi (skalar norm → D+4; D-vektör → 3D+2)
olduğu gibi kalabilir. İsteğe bağlı hassaslaştırma: "D-dimensional vector" yerine
"each additional component occupies D input slots of the pair-transformation
input" — çünkü güncel uygulamada skalar norm D slot kaplar (replika). İddia
kapsamı değişmez.

---

## Soru 2 — Maskeleme: max-pool'da hariç tutma (negatif feature), çiftler hem toplamda hem paydada mı, self-pair?

**Kısa cevap:** Evet — maskelenmiş nokta pooling'e **geçerli nokta olarak
katılmaz**; onunla ilişkili tüm çiftler **hem toplamdan hem paydadan** çıkar.
Yöntem, negatif feature değerlerinde de güvenli olan "min-float ile doldurma"
(0-fill değil). Geçerli noktaların self-pair'i (k,k) **dahildir**.

**Teknik ayrıntı:**

- Max-pool maskesi: `cloudlm/model.py:152`
  ```python
  pf = pf.masked_fill(~mask.unsqueeze(-1), torch.finfo(pf.dtype).min)
  ```
  `0` yerine dtype'ın en küçük float'ı ile doldurulur → negatif feature'lar
  maskelenmiş slot tarafından ezilmez.
- Tüm slotları geçersiz olan nokta → 0 vektörü (`cloudlm/model.py:155`).
- Çift yolu (`cloudlm/model.py:171-177`): çift geçerliliği iki uç maskesinin
  dış çarpımı (`pmask`, `:172`) — **diagonal dışlama yok, self-pair dahil**;
  geçersiz çiftler 0-fill (`:173`) ve **paydadan da çıkarılır**:
  ```python
  pair_count = pmask.sum(...).clamp(min=1)   # :174 — bölünen
  ```
  `mask=None` → çift sayısı N² (`:176`).
- Sonuç: nokta k maskelenince (k,k), (k,j), (j,k) üçü de hem toplamdan hem
  paydadan düşer; geçerli noktaların kendi self-pair'i kalır.

**METNE ETKİSİ:** [0070] ("The disabled position must not participate in
pooling as a valid point, and pairs associated with it must also be excluded")
kod ile birebir tutarlı — düzeltme gerekmez. İsteğe bağlı ekleme: "pairs whose
both endpoints are valid are retained, including pairs of a point with itself"
(self-pair davranışını açık kılar; mevcut metin bunu zımnen doğru bırakıyor).

---

## Soru 3 — Hibrit kural: aday üretimi + red sınır denklemleri + sayısal adım

**Kısa cevap:** Fraud/AML'de gerçekten çalışan sürüm `QCloudWeight` +
`narrow_search`: aday, aralık genişliğinin σ ile ölçekli Uniform(0,1) çekirdeği
kadar mevcut noktadan kaydırılır. **Red:** value yerinde kalır, aralık adayın
olduğu tarafta adayda kesilir, yön döner. **Kabul:** value adaya taşınır,
aralık [value, aday] segmentine daralır. Sayısal adım gerçek kodla canlı
çalıştırıldı (aşağıda).

**Teknik ayrıntı:**

- Yönlendirme: hybrid konfigürasyon `narrow_search`'ı seçer
  (`fraud/src/train_quann.py:160`: `search_rule="search" if cfg == "hybrid"`;
  `fraud/src/qcloud_fraud.py:278-281` dispatch; klasik `narrow()` alternatif).
- Aday üretimi (`quann_cloud/src/qcloud_weight.py:83-86`):
  ```python
  width = self.high - self.low
  step = np.random.uniform(0.0, self.sigma, size=self.D) * width
  candidate = np.clip(self.value + self.direction * step, self.low, self.high)
  ```
- Kabul/red eşikleri: aday hatası `err_c < base_error − 1e-6` ise ödül
  (`fraud/src/qcloud_fraud.py:225`); ters yöndeki alternatif aday da
  `err_o < base_error − 1e-6` ile ödül (`:255`).
- **Red sınırı** (`narrow_search`, c>v durumu, `qcloud_weight.py:178-181`):
  `high ← min(high, c)`, `direction ← −1`, **value değişmez**; c<v aynası
  `:189-191` (`low ← max(low, c)`, `direction ← +1`). Güvenlik: aralık
  bozulursa `v ± 1e-3` (`:195-197`).
- **Kabul** (`:173-177`): aralık [v, c] segmentine daralır (`low ← max(low, v)`,
  `high ← min(high, c)`), `value ← c` yalnız ödülde (`:199-200`).
- σ kuralı (`:253-267`): son 10 denemenin penceresi; başarı oranı > 0.2 →
  σ × 0.82, değil → σ ÷ 0.82; clamp [0.02, 0.5]; pencere < 5 ise dokunmaz.

**Sayısal adım (gerçek kod, canlı çalıştırma; seed=123/456; bağımsız
doğrulayıcı ikisini de yeniden koştu — birebir):**

| Adım | Değer |
|---|---|
| Başlangıç | v=0, [L,U]=[−1,1], σ=0.25, dir=+1, width=2 |
| Aday | c = 0 + 1·0.174117·2 = **0.348235** (u=0.174117 ∈ (0, σ) ✓) |
| RED (c>v) | U ← min(1, 0.348235) = **0.348235**; dir ← −1; v=0 kalır; width **1.348235** |
| KABUL (c₂=−0.083845, dir=−1) | v ← c₂; aralık ← [c₂, 0] = **[−0.083845, 0]**; width **0.083845** |
| 10 ardışık red | σ her adımda ÷0.82 büyür, tavanda kilitlenir: 0.25 → **0.5** |

- Motor alternatifi (taslak [0114]'ün andığı kural): red'de sınır
  `mid=(old+cand)/2` (`quann_cloud/src/qcloud_quann.py:222-226`), σ tavanı 0.6
  (`:61`), büyüme `grow = 1/0.82 ≈ 1.2195` (`:63`), eps 1e-4 (`:64`).
  Klasik `narrow()` ödülde aralığı **genişletir** (`qcloud_weight.py:115-122`)
  — [0114]'ün "klasik alternatif kabul sonrası genişletir" cümlesi bunu doğrular.

**METNE ETKİSİ:**

- [0111]–[0113] (hibrit aralık semantiği, aday formülü): kod ile tutarlı — düzeltme yok.
- [0114] (motor tarifi): doğru; "1.22" literal değeri kodda yok (1/0.82≈1.2195)
  — taslağın "exemplary" temkinli ifadesi yeterli; isteğe bağlı "≈1.22".
- 🔴 **[0115] KANITSIZ:** sayısal kayıt (w≈0.30972, [−2.061, 2.680], σ≈0.168,
  cand≈1.107→U≈0.708, σ≈0.205) repoda **yok** — metin/log/binary taraması ve
  `git log -S "0.30972"` yalnız patent metninin kendisini gösterir (commit
  fc33743, 4 Ara). Aritmetik tutarlı ((0.30972+1.107)/2=0.70836≈0.708;
  0.168/0.82=0.204878≈0.205) ve kural atfı (motor/midpoint) doğru — ama ham
  kaynak gösterilemiyor. **Öneri: kaynağı (run/log) sunun ya da spesifik
  sayıları çıkarıp yalnız kural tarifini bırakın:**
  *"Upon rejection, the upper bound is moved to the midpoint between the
  current value and the rejected candidate, and the search parameter grows
  by a factor of approximately 1.22 subject to its cap."*

---

## Soru 4 — Deploy paketi: INT8 model + eşleme + kod-çözüm dosyalarının toplamı; nokta çıkarma çıktısı

**Kısa cevap:** Paket üç dosya: model 548.4 KB + eşleme (quantizer) 5.4 KB +
çözüm (decoder) 16.5 KB = **toplam 570.3 KB**. "138.2 KB INT8" ise ayrı bir
kavram: paket dosya boyutu değil, parametre başına bit hesabıyla çıkarılan
**ayak izi** (FP32 528.9 KB ↔ INT8 138.2 KB). Nokta çıkarma örneği: base
logit ≈11.5, amount noktası kaldırılınca ≈5.9.

**Teknik ayrıntı:**

- Paket dosyaları (`fraud/results/deploy/manifest.json:18,21,23-24`; baytlar
  `stat` ile doğrulandı): `model.onnx` 561,598 B (548.4 KB) + `quantizer.json`
  5,558 B (5.4 KB) + `token_decoder.json` 16,927 B (16.5 KB, 221 girdi).
  Toplam 584,083 B = 570.39 KB; taslağın 570.3'ü yuvarlanmış bileşen toplamı.
- Ayak izi (`fraud/results/edge_eval_full_scale.json:15-16`): `deploy_fp32_kb:
  528.9`, `deploy_int8_kb: 138.2` — parametre sayısından hesap
  (`fraud/src/edge_eval.py:176` fp32 = (125,312+8,321+1,768)×4 B; `:188` int8
  karışık hassasiyet: MLP lineerleri 1 byte, LayerNorm+geometri+QUANN tablosu
  4 byte; `:194-195` KB yuvarlama).
- Kod parçası (birebir, `fraud/src/edge_eval.py` — `:176` ve `:188`; aradaki
  `:177-187` döngüsü Linear yaprakları `lin_n`, diğer yapraklar `oth_n` sayar,
  yorum satırı `:177`):
  ```python
      fp32 = (reader + head + table_f) * 4
      int8 = lin_n * 1 + oth_n * 4 + table_f * 4
  ```
- Kantizasyon değerlendirmesi (`edge_eval_full_scale.json:59-64`): n_test
  4,700,000; n_fraud 6,110; oran 0.0013; AUC fp32 0.9450745846→**0.9451**,
  per-tensor INT8 0.9364812→**0.9365**, per-channel INT8 0.9367114→**0.9367**.
- Nokta çıkarma örneği (`fraud/results/explain_pilot.json`, case[0]): base
  p=0.9999902 → logit 11.536≈**11.5**; amount katkısı 5.6430; maskeli logit
  11.536−5.643=5.893≈**5.9**; Δ≈5.6; sigmoid(5.9)=**0.99727**. Yöntem:
  leave-one-point-out logit farkı (`fraud/src/explain_pilot.py:102-110`).
  Örnek PyTorch checkpoint üzerinden (`:260`) — taslak bunu "INT8 oturumu"
  diye iddia etmiyor; doğru.

**METNE ETKİSİ:** [0098]–[0100] (paket bileşenleri), :852-862 (footprint ile
dosya boyutunu ayıran cümleler), [0130]–[0133] (sayılar) — tamamı kod/kayıt
ile tutarlı; düzeltme gerekmez. Tek dikkat: "INT8 model" ifadesi dosya olarak
 Kantize-ONNX demek olmasın — paketlenen `model.onnx` FP32 grafik; INT8
hem quantizer eşlemesiyle çıkarılan 138.2 KB'lik ayak izi kavramı. Taslak
mevcut haliyle bu ayrımı zaten kuruyor.

---

## Soru 5 — Dil tarafı tarifi: bağlam bulutu korunur + bir token noktası ve çiftleri maskelenir + aynı reader'dan aynı hedef token skoru

**Kısa cevap:** Evet — taslağın [0134] ifadesi bu çerçevenin ta kendisi ve kodla
tutarlı. Ayrıca taslak, PPL'in "token-removal açıklamasını ölçmediğini" açıkça
yazıyor; ölçülmüş bir dil-taraflı çıkarma artifact iddiası **yok** — bu,
patent açısından doğru ve güvenli kurulmuş bir iddia.

**Teknik ayrıntı:**

- Mekanizma kodda mevcut: `CloudLM.forward(tokens, mask)` — maskelenmiş token
  ve ilişkili çiftler Soru 2'deki pooling/çift yolundan geçer; skor aynı
  reader/head üzerinden hesaplanır.
- Kod parçası (birebir, `cloudlm/model.py:305-314`):
  ```python
      def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None):
          x = self.embedding(tokens) * math.sqrt(self.embedding.embedding_dim)
          x = self.pos_enc(x)
          if mask is not None:
              x = x.masked_fill(~mask.unsqueeze(-1), 0)
          x = self.encoder(x, src_key_padding_mask=~mask if mask is not None else None)
          x = self.norm(x)
          points = self.to_nd(x)
          cloud_state = self.cloud(points, mask)
          return self.word_head(cloud_state), self.point_head(cloud_state), points
  ```
  Maske hem encoder'a (`src_key_padding_mask`) hem buluta (`self.cloud(points,
  mask)`) girer; skor aynı `word_head`'den çıkar — base/maskeli karşılaştırma
  bu imza üzerinden yapılır.
- Taslak metni (paragraf [0134]): context cloud korunur → bir token noktası +
  çiftleri maskelenir → aynı hedef token skoru aynı reader'dan karşılaştırılır;
  "PPL does not measure token-removal explanation" cümlesi mevcut.
- Dil tarafındaki mevcut ölçüm yalnız PPL: 61.94 / 61.19
  (`logs/run_r4_resume.log:67,70`) — bu, çıkarma açıklaması değil.

**METNE ETKİSİ:** Düzeltme gerekmez. Not: gelecekte dil tarafında somut bir
nokta-çıkarma **örneği** (sayısal çıktı) verilirse o örnek için ayrı ölçüm
şart — şu an repoda böyle bir ölçüm yok, taslak da yok. Mevcut haliyle
mekanizma tarifi beyan edilebilir düzeyde güvenli.

---

## Soru 6 — Ham alan eşlemesi: taslak "eight fields → 13 points" diyor; kod 12 ham kolon → 13 nokta diyor

**Kısa cevap:** Kod **12 farklı ham IBM kolonundan 13 aktif nokta** üretir
(Day kolonu 2 özellik doğurur: dayofweek + is_weekend). "Eight fields" iddiasının
repoda hiçbir ölçüm/kod kaynağı yok — yalnız patent anlatısında tekrarlıyor.
Muhtemel karışma: nokta boyutu **D=8** ile "8 alan". Öneri: "twelve".

**Teknik ayrıntı — eşleme tablosu (kaynak: `fraud/src/quantize.py:35-47`
QUANT_SPECS + `fraud/src/features.py:64-125` derive_base + `token_decoder.json`
id aralıkları, 221 girdi doğrulandı):**

Kod parçası 1 (birebir, `fraud/src/quantize.py:34-39` — 13 slotluk tablonun
ilk 5 satırı; kalan 8 slot `:40-47`: year, zip, Use Chip, MCC, Merchant
State/City/Name, error_type):
  ```python
  QUANT_SPECS = [
      ("amount",         "quantile", 8),
      ("hour",           "int", 24),
      ("month",          "int", 12),
      ("dayofweek",      "int", 7),
      ("is_weekend",     "int", 2),
  ```
Kod parçası 2 (birebir, `fraud/src/features.py:93-95` — Day kolonu iki
özellik doğurur; "12 kolon → 13 nokta"nin kaynağı):
  ```python
      dow = dt.dt.dayofweek  # 0=Mon .. 6=Sun  (Series -> .dt accessor)
      out["dayofweek"] = dow.fillna(0).astype(np.int16)
      out["is_weekend"] = (dow.fillna(0) >= 5).astype(np.int8)
  ```

| # | Ham kolon (IBM) | Türetilen özellik | Token id aralığı | Adet |
|---|---|---|---|---|
| 1 | Amount | amount (quantile) | 2–9 | 8 |
| 2 | Time | hour (ilk 2 karakter, `features.py:75-76`) | 10–33 | 24 |
| 3 | Month | month | 34–45 | 12 |
| 4 | Day | dayofweek (`features.py:93-94`) | 46–52 | 7 |
| 5 | Day | is_weekend (`features.py:95`) | 53–54 | 2 |
| 6 | Year | year (quantile) | 55–58 | 4 |
| 7 | Zip | zip (quantile + missing) | 59–74 | 16 |
| 8 | Use Chip | cat | 75–78 | 4 |
| 9 | MCC | cat_topn (32 + other) | 79–111 | 33 |
| 10 | Merchant State | cat_topn (32 + other) | 112–144 | 33 |
| 11 | Merchant City | cat_topn (32 + other) | 145–177 | 33 |
| 12 | Merchant Name | cat_topn (32 + other) | 178–210 | 33 |
| 13 | Errors? | error_type (birincil token, `features.py:112-123`) | 211–220 | 10 |

Toplam 219 + pad(0) + eos(1) = **221** ✓ (`manifest.json:12,24`). Yapı sabittir:
13 slot'un özellik sırası ve her slot'un id aralığı eğitim/paketleme anında
donar; her işlemde yalnızca slot'ların işaret ettiği nokta satırı (eğitilmiş
214 satırlık QUANN tablosu, `manifest.json:13`) kaydın ham değerlerine göre
değişir.

**METNE ETKİSİ:**

- 🔴 **[0129] "eight fields / eight raw transaction fields" → "twelve raw
  transaction fields"** (veya "twelve raw fields of a credit-card transaction
  were represented by 13 active points"). Aynı ifade pct_v2 anlatımında da
  geçiyor (`docs/patent/pct_v2/DESCRIPTION_EN_ADAY.md:98,142,230`) — v2
  dosalanırken orada da düzeltilmeli.
- Alternatif (önerilmez): "eight" korunacaksa alan gruplaması (ör.
  Date={Month,Day,Year}, Merchant={State,City,Name} → 8 grup) **kodda yok** —
  bu gruplama icatçı tarafınca da doğrulanmadı; tarife uydurulmuş grouping
  yazılmaz. En güvenli yol "twelve".

---

## Başvuru öncesi özet — 2 kırmızı + 3 sarı

### 🔴 Kırmızı (dosyalamadan önce çözülmeli)

1. **[0115] kanıtsız sayısal kayıt.** w≈0.30972, [−2.061, 2.680], σ≈0.168,
   cand≈1.107→U≈0.708, σ≈0.205 — repoda karşılığı yok (tüm dosya tipleri +
   `git log -S`; yalnız patent metni, fc33743). Aritmetik ve kural atfı doğru,
   ama kaynak gösterilemiyor. **Aksiyon:** kaynağı sunun ya da sayıları çıkarıp
   genel kural tarifini bırakın (alternatif cümle Soru 3'te).
2. **[0129] "eight fields" ↔ kod 12 ham kolon.** **Aksiyon:** "twelve raw
   fields" yapın; v2'deki aynı ifadeyi de not edin.

### 🟡 Sarı (opsiyonel, fatal değil)

3. **[0114] "1.22":** kodda literal yok (1/0.82≈1.2195); "exemplary" hederi
   mevcut → isteğe bağlı "≈1.22".
4. **[0139] "nearest label":** kayıt "nearest **name**" diyor (prototip adı,
   `aml/results/e5_stability.json:29-30`); kavram farkı minimal → isteğe
   bağlı "nearest prototype label".
5. **[0047] "D-dimensional vector":** güncel kodda |i|, |j| skalar normların
   D-slot replikası; genişlik iddiası (3D+2) doğru → isteğe bağlı slot dili.

### 🟢 Yeşil (doğrulandı, dokunmayın)

[0129] sayıları (threshold 0.8976581→"≈0.89766", AUC 0.935145→0.9351, recall
0.730769→0.7308, train 1,020,000/20,334 — `fraud/results/full_scale_hybrid.json:5-16`,
`duels_quann.json:111-126`; "test set, not the training set" düzeltmesi doğru);
[0130] (4.7M/6,110/0.0013; 0.9451/0.9365/0.9367); [0132] (827/27/0.03265/0.8286
— `explain_pilot.json:6-9,32`); [0133] (11.5→5.9, Δ5.6, 0.99727); [0136]
(400/40/0.75/0.7833/0.45 — `aml/results/e2_explain.json:14-19`); [0137]
(0.8167/1,064/853/0.01172/0.02814/2.4× — `maintenance/results/e1_cmapss.json:23-24,187-192`);
[0138] (14,000=`complaints/results/region_map.json:3`; 6,000=
`complaints_scale_stability.json:4`; 8 delta=`share_delta_drift_minus_train`
birebir; TV=½·0.814=0.407; haftalık 0.09037/0.03414/0.02469/0.00190=
`drift_report.json:33-34,49-50`); [0139] (5 seed/400/0.325=
`e5_stability.json:6,14,29`); paket boyutları (548.4/5.4/16.5 KB); footprint
(528.9/138.2 KB); [0111]–[0114] kural tarifleri; iddialar 1–16 yapısı;
8 şeklin referans işaretleri/sayıları (görsel doğrulama).

**Parity/tolerans iddiası taslakta yok** → manifest'in 1.28e-06 self-test
değeriyle çelişki bulunmuyor (grep doğrulandı).

---

## Doğrulama zinciri

- Bağımsız doğrulayıcı tur: `tester` agent, 37 iddia / **37 ✓ / 0 ✗ / 0 kanıtsız**
  (2026-12-07). A16 sayısal adım seed'li betikle ikinci kez çalıştırıldı;
  checkpoint'ler `torch.load` ile (salt okunur) açıldı; "yok" iddiaları
  (kanıtsız kayıt, eight-fields) bağımsız grep + `git log -S` ile teyit edildi.
- Bu doküman salt-okunur kanıt derlemesidir; kod değişikliği içermez.
- 1. tur soru–cevap: [`VEKIL_SORU_CEVAP.md`](VEKIL_SORU_CEVAP.md); paket
  stratejisi: [`VEKIL_GONDERIM_NOTU.md`](VEKIL_GONDERIM_NOTU.md).
