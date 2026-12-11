# hybridgate — CloudLM + entropi kapısı + eğitimsiz indeks (R11 hibrit kol)

## Hipotez

R10 s42 combined+cap CloudLM (val PPL 83.76, test PPL 84.38 —
`logs/run_r10_combined_cap_s42.log:82`) bazı token'larda emin, bazılarında
emin değildir. Varsayım: **emin olmadığı (yüksek entropili) token'larda
eğitimsiz indeks-retrieval dağılımı görece daha iyidir.**

Kapı kuralı (per-example, doğal logaritma = nat):

```
H(p_cloud) >  τ  →  p = (1−λ)·p_cloud + λ·p_index
H(p_cloud) ≤  τ  →  p = p_cloud   (birebir)
```

`p_index` = train split'in ilk N cümlesinden kurulan BPE-takipçi
retrieval dağılımı (`gate.py`; mekanizma `indexscale/jump.py`'den taze
adapte, import edilmez). İndeks **aynı 20000'lik BPE vocab'ında** yaşadığı
için p_index ile p_cloud aynı uzaydadır; harmanlama doğrudan tanımlıdır.

## Neden ② dersi burada farklı işliyor

R11c indexscale: indeks **tek başına** kullanıldığında büyüdükçe PPL
monoton kötüleşti (913 → 1753 → 2463; `logs/metrics_indexscale_1200k.json`).
"Indeks büyüdükçe iyileşir" varsayımı çürütüldü. Hibrit kol bu dersi
kabul eder: indeks **seçici** kullanılır — yalnız CloudLM'in emin
olmadığı token'larda harmanlanır, emin olduklarında CloudLM birebir
kazanır. Kapı hiç açılmasa (λ=0 veya τ çok yüksek) sonuç pure CloudLM'e
eşittir; yani tasarım gereği "en kötü durum" pure'dur, ②'nin monoton
çöküşünden farklı bir risk profili vardır.

## Protokol (kapalı kol)

1. **Corpus + split:** `data/turkish_sentences.txt`, `--max-texts 200000`,
   20–300 karakter filtresi → 199860 cümle; 80/10/10, seed=42
   (`training/train_wiki.py:117-132` replikası, `common.py`).
   Train 159888 / val 19986 / test 19986.
2. **Checkpoint:** `checkpoints/r10_200k_d64/combined_cap_s42/wiki_cloud_best.pt`
   (epoch 18, val PPL 83.76 = seçim metriği) + `wiki_bpe.json` (kanonik
   `baseline_s42` ile bit-eşleşme doğrulanır, run log'unda raporlanır).
   Yükleme `step_test` yolunun replikası: `CloudLMWithMemory(vocab, **config,
   **memory_config)` + `load_ego_trace` + `eval()` + `map_location="cpu"`.
3. **Örnekler:** ≥11 BPE token; pencereler `(tokens[i:i+10], tokens[i+10])`;
   batch 64 (R10 koşusuyla aynı: `run_r10_seeds4344.sh:19`).
4. **VAL geçişi:** her örnek için p_cloud entropisi + hedef log-p_cloud
   (+ gated modda hedef log-p_index). Tek geçiş; ızgara bu önbellek üzerinden
   hesaplanır (ızgara noktası başına yeniden model çalışmaz).
5. **τ/λ seçimi (VAL):** ızgara τ ∈ {1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0} ×
   λ ∈ {0.1, 0.3, 0.5, 0.7, 0.9}. Seçim kuralı TEST'TEN ÖNCE sabit:
   **en düşük VAL PPL; eşitlikte (1e-9) daha küçük λ, o da eşitse daha
   küçük τ** — muhafazakâr bağ, pure CloudLM'e en yakın nokta kazanır.
   Tüm ızgara tablosu + kazanan run log'una yazılır.
   Görevin asgarisi τ ∈ {2,3,4} × λ ∈ {0.3,0.5,0.7}; ızgara geniş
   tutuldu çünkü (a) per-example önbellekleme sonrası maliyeti ~0,
   (b) entropi dağılımı a priori bilinmiyor — VAL entropi kuantilleri
   (p10..p90) log'lanır, τ'nin distributionün neresinde oturduğu görülür.
6. **TEST: TEK evaluation.** Pure taban AYNI test örnekleme üzerinden
   yeniden ölçülür (84.38 MPS'de ölçüldü; CPU + deterministik shuffle
   nedeniyle bit-eşleşme beklenmez — kıyas iç tutarlıdır).
7. **SAMPLE:** val bağlamlarından GREEDY+SAMPLE üretimi (T=0.8, seed=42),
   `genmetrics/metrics.py` MODÜLÜ import edilerek ölçülür (kopya yok);
   `genmetrics/results/hybridgate_<tag>.json`.

**Sapma kaydı (dürüstlük):** orijinal `step_test` eval'de global
`random.shuffle` kullanır ve tohum set edilmez (`train_wiki.py:70`,
`set_seeds` yalnız step_train'de). 84.38 bit-yeniden-üretilemez bir
sayıdır. hybridgate örnek kümesini aynı tutar, sıra/paket sınırlarını
`random.Random(42)` ile sabitler (README değil — `common.py` docstring).
Ayrıca orijinal test cümle filtresi karakter sayısına (`len(t) ≥ 11`)
dayanır; corpus 20–300 karakter olduğundan bu filtre hiç elemez —
token filtresiyle üretilen örnek kümesi birebir aynıdır.

## CPU-only taahhüdü

MPS'te R10 seed kuyruğu koşar. Bu paket:
- `DEVICE = "cpu"` sabiti; `load_model_and_tokenizer` `device != "cpu"`
  çağrısını `ValueError` ile reddeder,
- hiçbir torch çağrısında `device="mps"` / `torch.mps.*` yoktur,
- `map_location="cpu"`, `model.eval()`, tüm geçişler `no_grad`.

## Kullanım

```bash
# duman (protokol dışı kısaltma: test 2K cümle, indeks 5K)
bash hybridgate/shell/run_hybridgate.sh --smoke

# tam protokol (pure + gated 50K + gated tam-train)
bash hybridgate/shell/run_hybridgate.sh

# tek faz manuel
python3 -u hybridgate/run_eval.py --mode pure  --tag pure_r10s42
python3 -u hybridgate/run_eval.py --mode gated --tag gated_50k  --index-size 50000
python3 -u hybridgate/run_eval.py --mode gated --tag gated_full --index-size 159888
```

Çıktılar (append-only; `logs/`'e dokunulmaz, yeni dosya yazılır):
`logs/run_hybridgate_<tag>.log` (adım başlıklı), `logs/metrics_hybridgate_<tag>.json`,
`hybridgate/results/samples_<tag>.txt`, `genmetrics/results/hybridgate_<tag>.json`.

## İndeks boyutları

- **50K:** `--index-size 50000` — train split'in ilk 50000 cümlesi.
- **tam train:** `--index-size 159888` — split doğrulaması: corpus 199860
  cümle → train `int(199860*0.8) = 159888` (run log'unda split boyutları
  print edilir; `n > len(train)` verilirse tüm train kullanılır).

İndeks cümleleri ham train ön-eki üzerinden BPE'lenir (≥11 token filtresi
YOK — kısa cümleler az çift katkısı olur; `jump.py`'nin word-level
çift sayımı semantiği korunur). Mekanizma sabitleri kapalı kol
(`gate.py` sabitleri; `indexscale/run_scale.py:85-96` değerleri).

## Süre tahmini (CPU)

Duman koşusu (test 2K cümle, indeks 5K; `logs/metrics_hybridgate_smoke.json`
`step_seconds`/`total_seconds`, ikinci koşu — determinizm doğrulandı,
iki koşu birebir aynı PPL'leri üretti):

| Faz | Ölçüm/tahmin | Kanıt |
|---|---|---|
| smoke (val+test 2K+2K cümle, indeks 5K) | **31.9 s** toplam (val geçişi 13.71 s, test 13.57 s, indeks 3.25 s) | `logs/metrics_hybridgate_smoke.json:297-306` |
| pure (tüm test ~19986 cümle ≈ 283K örnek ≈ 9.9× smoke) | ~4 dk | smoke test_pass 13.57 s × 9.9 + yükleme/örnek |
| gated 50K | ~6-8 dk | smoke geçişleri × 9.8 + indeks kurulum (~10 s) |
| gated tam train (~159888 cümle, ~3.7M çift) | ~8-10 dk | geçişler × 9.8 + indeks (~20-30 s) |
| **Sürücü toplamı (3 faz)** | **~20-25 dk** | yukarı üç fazın toplamı + yuvarlama payı |

Not: gated geçişte örnek başına bir `score()` çağrısı vardır
(~280K test örneği); smoke'da bu çağrılar test_pass'a DAHİLDİR
(13.57 s içindedir) — ölçekleme bu yüzden doğrusaldır. MPS kuyruğu
CPU çekirdeklerini dataloading için kullandığından gerçek süre
%20-30 uzayabilir (R10 run'ı MPS'de; bu koşu CPU-only).

## Karantina âdeti: `*_INVALID-split42`

Model seed-X split'inde eğitilmişken seed-Y split'inde değerlendirilen
koşular kontamine olur (ilk s43 koşusu: test diliminin ~%79,7'si train
verisi → pure 38.31 ezber artefaktı; RESEARCH.md "Son Deneyler" 2026-12-10).
Bu çıktılar silinmez: aynı `results/` dizininde, dosya adına
`_INVALID-split42` sonekiyle durur ve "split tohumu = modelin eğitim tohumu"
dersinin (`--split-seed`, `tests/test_split.py`) kanıtı olarak repoya girer.
Kod bu dosyaları glob'lamaz (hybridgate/ + genmetrics/ içinde glob/listdir
dizin-taraması yok — 11 Ara denetiminde doğrulandı); karantina yalnız bu
adlandırma âdetidir, ayrı bir dizin mekanizması yoktur.

## Testler

`python3 -m pytest hybridgate/tests -q` (22 test, hermetik — ağır corpus
yüklenmez):
- `test_split.py`: split determinizmi (seed=42, AGENTS §4.1 kodbloğuyla
  birebir eşitlik), load_txt filtresi, pencereleme, paket determinizmi.
- `test_gate.py`: kapı formülü (H≤τ → p_cloud birebir; H>τ → harman;
  H==τ kapı açmaz; λ=0 → pure), entropi sınırları, paket-ortalama PPL
  + exp(min(·,20)) tavanı, VAL seçim kuralı + tie-break, retriever
  dağılım özelliği (toplamı 1, deterministik, son-3-token bağlamı).
- `test_samples.py`: sample dosyası `genmetrics.parse_sample_file` ile
  uyum (modül import, kopya değil).
