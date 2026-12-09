# indexscale — indeks ölçekleme eğrisi (kol ②)

Kapalı `indexlm` kolunun açık kalan sorusu: **indeks corpus'u büyüdükçe
(held-out) test PPL iyileşiyor mu?** Bu kol tek değişkeni indeks boyutu
tutarak o eğriyi çizer. Mekanizma kapalı kolun en iyi konfigürasyonundan
(faz2-v2, top_r=8) TAZE kodla adapte edildi; `_archive/`'den import yok.

## Protokol (kapalı kolundan çıkarıldı)

- **Corpus:** `data/turkish_wiki_1500k.txt` — 1,500,000 satır
  (`wc -l` ile doğrulandı, 2026-12-09); ortalama ~14.1 token/cümle
  (ilk 20K dolu satır ölçümü).
- **Split:** AGENTS §4.1 — %80/%10/%10, seed=42 deterministik shuffle →
  train 1,200,000 / val 150,000 / test 150,000. Test **asla** indekste ve
  tuning'de değil; val/test tüm boyut noktalarında aynı kalır.
- **İndeks kaynağı:** train split'in **ilk N cümlesi** (N = boyut noktası).
  Train zaten karıştırılmış olduğundan ön ek rastgele alt kümedir; eğri
  noktaları birbirini ve val/test'i sabit tutar.
- **Mekanizma:** kelime çifti indeksi (kelime → takipçileri) + k-means
  hiyerarşisi (512 bölge) + bağlam gömmesinin en yakın top_r=8 bölgesinden
  top_m=100 komşu → softmax(-d²/T) ağırlıkla takipçi oyu + Laplace floor +
  unigram karışımı. Kaynak: `indexscale/jump.py` docstring.
- **Parametreler sabit** (kapalı kol val seçimi; yeniden taranmaz):
  dim=128, n_clusters=512, ctx_k=3, top_r=8, top_m=100, T=0.1,
  follower_alpha=1e-4, uni_mix=0.2, ctx_decay=0.1, unigram_alpha=1.0,
  min_freq=2. Kaynak: `logs/metrics_indexlm_phase2.json` (fixed_params +
  selected v2/top_r=8; test PPL 655.68, satır 155) +
  `logs/metrics_indexlm_phase1_val.json`.
- **Değerlendirme:** teacher-force test PPL, TEK evaluation (hiperparametre
  taraması yok → val seçimi adımı gerekmez; `--eval-val` yalnız referans).
- **BPE: kullanılmaz.** Kapalı kol protokolü kelime-seviyesi tokenizasyon
  (`_archive/indexlm/common.py:52-54`); BPE yalnız kapalı kolun faz3/4
  öğrenilmiş-gömme testindeydi ve o hat 655.68'i geçemedi. AGENTS §4.2
  BPE kopyalama kuralı bu kolda gündeme gelmez.

## Boyut noktaları ve 1.2M tavanı gerekçesi

| Nokta | İndeks cümlesi | Etiket |
|---|---|---|
| 50K | 50,000 | `50k` |
| 200K | 200,000 | `200k` |
| Azami dürüst | **1,200,000** | `1200k` |

**Neden 1.5M değil 1.2M:** Yol haritasındaki "1.5M" indeksi, corpus'un
tamamının indekse girmesini gerektirir — bu da val+test cümlelerinin
indekse sızması demektir. AGENTS §4.1 zorunlu 80/10/10 split'i ve
"test asla indekste değil" kuralı altında indeks kaynağı yalnızca train
split'tir; 1,500,000 × %80 = **1,200,000** tavandır. 1.5M ile koşulsaydı
test PPL'i "hatırlama" olur, ölçekleme eğrisi anlamsızlaşırdı. Sapma
SESSİZ DEĞİL: bu paragraftır + `shell/run_indexscale.sh` yorumu.

**Karşılaştırma notu:** 200K noktası kapalı kolun 200K'lık sonuçlarıyla
(YAKLAŞIK değil) karşılaştırılamaz — kapalı kol `turkish_sentences.txt`
(200K) kullanmıştı, bu kol `turkish_wiki_1500k.txt` kullanıyor. 655.68
yalnızca kapalı kol içi kıyas için geçerlidir.

## Dosyalar

- `common.py` — yükleme, §4.1 split, tokenizer, vocab, log (repo-kökü
  görelisi; arşivdeki `_archive/` yol kusuru yok).
- `jump.py` — mekanizma: gömme, indeks, takipçi matrisi, k-means,
  JumpModel, teacher-force PPL, örnek üretimi.
- `run_scale.py` — tek boyut noktasının uçtan uca koşusu.
- `shell/run_indexscale.sh` — tam koşu kuyruğu (ana oturum başlatır).
- `tests/` — split determinizmi, indeks boyutu, sample/parse uyumu.
- `results/samples_<tag>.txt` — ham üretim örnekleri (GREEDY + SAMPLE).

## Çıktılar

- `logs/run_indexscale_<tag>.log` — adım başlıklı append-only log.
- `logs/metrics_indexscale_<tag>.json` — test PPL + protokol parametreleri.
- `genmetrics/results/scaling_<tag>.json` — örnek metrikleri; `genmetrics`
  MODÜLÜ import edilerek ölçülür (kopyalama yok).

## Koşum

```bash
# duman (protokol dışı kısaltma — yalnız boru hattı testi):
python3 -u indexscale/run_scale.py --index-size 2000 --tag smoke \
    --max-eval-sentences 500
# tam koşu (ana oturum):
bash indexscale/shell/run_indexscale.sh
```

## Kısıtlar

- CPU-only: MPS kullanılmaz (eğitim kuyruğu MPS'te koşuyor).
- `training/`, `cloudlm/`, `contextcloud/`, `quann_cloud/` dondurulmuş —
  bu kol onlara dokunmaz.
- Bu kol bir ölçekleme study'sidir; SOTA iddiası taşımaz. Beklenti:
  kapalı kol dört zenginleştirme ekseniyle tabanı aşamadı; eğri düzleşirse
  "indeks büyütme tek başına yetersiz" hükmü kanıtlanmış olur.
