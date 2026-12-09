# indexlm — İndeks + Zıplama LM (deneysel kol)

Eğitilmiş transformer yerine: corpus cümleleri kelime çifti indeksi olarak
tutulanır; çıkarımda bağlamın en yakın indeks kelimeleri "zıplayıp" takipçi
kelimelere oy verir. İki fazlı, CPU-only, tamamen deterministik (seed=42).

## Dosyalar

- `common.py` — yükleme, AGENTS §4.1 80/10/10 bölmesi, tokenizer, vocab.
- `phase0_ngram.py` — n-gram tabanı (Jelinek-Mercer iç içe interpolasyon).
- `phase1_jump.py` — zıplama modeli (kelime gömme + k-means + komşu oylaması).
- `phase2_jump.py` — zengin zıplama: V1 konum+IDF oy, V2 bölge-katmanı,
  V3 cümle-eşikli kapı + birleşimler; 16 aday TAM val'de taranır.
- `phase3_jump.py` — öğrenilmiş gömme kök-neden testi (BPE + next-word LM).
- `phase4_joint.py` — gömme × hiperparametre birlikte val-seçimi (learned
  + random çapraz kontrol, 17 aday).
- `tests/test_indexlm.py` — split determinizmi, PPL, oy verme birim testleri.
- `tests/test_phase2.py` — konum monotonluğu, IDF, kapı oy dışarlama testleri.
- `tests/test_phase3.py` — gömme determinizmi + UNK/vocab-dışı yol testleri.
- `tests/test_phase4.py` — birlikte-ızgara kurulumu + LM-BPE parametre
  paylaşımı (regression guard) testleri.

## Koşum

```bash
python3 -m pytest _archive/indexlm/tests -q          # birim testler
python3 _archive/indexlm/phase0_ngram.py --max-texts 20000   # duman
python3 _archive/indexlm/phase0_ngram.py                     # tam 200K + val alpha seçimi
python3 _archive/indexlm/phase1_jump.py --max-texts 20000 --n-clusters 64  # duman
python3 _archive/indexlm/phase1_jump.py                     # tam 200K + val param seçimi
python3 _archive/indexlm/phase2_jump.py --max-texts 2000 --n-clusters 64  # duman
python3 _archive/indexlm/phase2_jump.py                     # tam 200K + val varyant seçimi
# --no-select: val taramasını atla, argümanları sabit kullan
```

## Çıktılar

- `logs/metrics_indexlm_phase0_val.json` / `logs/run_indexlm_phase0_val.log`
  (val-seçimli tam koşu; alpha ızgarası SELECT satırları burada)
- `logs/metrics_indexlm_phase1_val.json` / `logs/run_indexlm_phase1_val.log`
- `logs/metrics_indexlm_phase{0,1}.json` / `logs/run_indexlm_phase{0,1}.log`
  (İLK tam koşu — hiperparametre seçimi val'de DEĞİL, 20K smoke val'inde
  yapılmıştı; bkz. aşağıdaki düzeltme notu. Silinmedi, karşılaştırma için duruyor.)
- `logs/metrics_indexlm_phase2.json` / `logs/run_indexlm_phase2.log`
  (Faz 2 varyant taraması: SELECT satırları + seçilen varyantın tek test koşusu)
- `_archive/indexlm/results/phase1_samples.txt` — val split'ten 5 bağlam × 20 token.
- `_archive/indexlm/results/phase2_samples.txt` — 8 bağlam × (greedy + T=0.8) × 30 token.

## Yöntem kararları (özet)

- **Faz 0:** saf backoff yerine JM interpolasyonu (nadir bağlamda bağlam
  bilgisi korunur). Sayaç anahtarları tamsayı kodlu (bellek).
- **Faz 1 gömme:** seed=42 rastgele projeksiyon (L2 normalize) — BPE/eğitim
  yok, deterministik. Bu uzayda FARKLI kelimeler arası mesafe anlam taşımaz;
  bu yüzden bağlam gömmesi reddiyeye ağırlıklı (`--ctx-decay`), oy ağırlığı
  düşük sıcaklıkla (`--temperature`) son kelimeye yoğunlaşır.
- **Faz 1 oy:** p = (1-uni_mix)·[komşu takipçi oyu] + uni_mix·unigram.
  Laplace floor'u uniform yayıldığı için frekanslı unigram karışımı gerek.
  T, uni_mix, follower_alpha VAL split'te taranır (`select_params` /
  `select_alpha`; SELECT satırları `*_val.log`'da), ctx_decay=0.1 sabit.
- Hiyerarşi: k-means bölgeleri (`--n-clusters`, varsayılan 512) komşu
  aramasını hızlandırır. 20K smoke val taramasında top_m ∈ {5,20,50} ve
  bölge sayısı {2,4,8} PPL'i etkilemedi (hepsi ≈416; o tarama yalnızca
  stdout'ta görünürdü, append-only log'da DEĞİL — kanıt zayıf, bkz. düzeltme
  notu). Ağırlık son kelimeye yoğunlaşınca beklenen sonuç.

## Düzeltme notu (2026-12-08, tester bulgusu)

İLK tam koşuda (metrics_indexlm_phase{0,1}.json) hiperparametreler val'de
değil, 20K smoke'un val %10'unda seçilmişti; "val'de seçildi" help/README
cümleleri o koşuda YANLIŞTIR. Düzeltme: `select_alpha` (Faz 0) ve
`select_params` (Faz 1) ızgaraları artık TAM val split'te tarıyor, seçim
log'ları `*_val.log`'a yazılıyor, test değerlendirmesi seçimden sonra ve
bir kez yapılıyor. Sonuç dosyaları: `metrics_indexlm_phase{0,1}_val.json`.

## Faz 3 — öğrenilmiş gömme kök-neden testi (2026-12-08)

- `phase3_jump.py`: rastgele-projeksiyon gömme yerine minik next-word LM
  (d=64, pool=4, BPE 8000 parça, YALNIZ train split; torch CPU); zıplama
  faz2-v2 ile birebir, top_r {2,4,8} tam val'de seçilir.
- Sonuç: test PPL 1568.25 (`logs/metrics_indexlm_phase3.json:65`) — faz2
  655.68'in ÜZERİNDE kötüleşti; 10-epoch probe val 1510.20
  (`logs/run_indexlm_phase3.log`, DIAG satırı) "az eğitildi" açıklamasını
  eledi; greedy <unk>/tekrar döngüsü sürüyor (`results/phase3_samples.txt`).
- Çıktılar: `logs/run_indexlm_phase3.log`, `logs/metrics_indexlm_phase3.json`,
  `_archive/indexlm/results/phase3_samples.txt`, `_archive/indexlm/checkpoints/wiki_bpe.json` (§4.2 kopya).

## Faz 4 — gömme + hiperparametre birlikte val-seçimi (2026-12-09)

- `phase4_joint.py`: 17 aday (top_r×T + uni_mix/f_alpha tekli) İKİ hatada
  taranır — learned (faz3 gömme hattı) + random çapraz kontrol.
- İlk koşu GEÇERSİZ (payda alpha hatası → 8385/5007); düzeltme sonrası
  learned #2 = faz3'ün 1559.4941'i birebir (`run_indexlm_phase4.log:86`).
- Sonuç: learned en iyi test 1353.19 (`metrics_indexlm_phase4.json:339`),
  random 655.68 (`:526`) — öğrenilmiş gömme en iyi hâliyle faz2 tabanını
  (~655) geçemedi; confounder kapandı. Örnekler: `results/phase4_samples.txt`.

## Kurallar

- Veri bölmesi AGENTS.md §4.1 (seed=42); test yalnız değerlendirme.
- `logs/` append-only; bu kol mevcut `cloudlm/`, `contextcloud/`,
  `quann_cloud/`, `training/` dosyalarına dokunmaz.
- CPU-only: MPS'te ayrı eğitim koşarken torch yalnız `device=cpu` (Faz 3);
  MPS kullanılmaz.
