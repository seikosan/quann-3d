# genmetrics — üretim kalitesi ölçüm katmanı

indexlm'in dört fazındaki "anlam kopuk / `<unk>` döngüsü" hükümlerini
gözle vermek yerine sayıya çeviren ölçüm modülü (saf Python, stdlib;
eğitim yok, CPU only). Sonraki denemeler bu ölçülerle kıyaslanacak.

## Metrikler (`metrics.py`)

| Metrik | Formül | Not |
|---|---|---|
| `distinct_n(tokens, n)` | benzersiz n-gram / toplam n-gram (kaydiran pencere) | n>uzunluk → 0.0 |
| `distinct_n_per_gen(gens, n)` | her üretimin distinct-n'i ortalanır | n'den kısa üretim atılır |
| `repetition_rate(tokens, n=4)` | (toplam − benzersiz)/toplam = 1 − distinct_n | 0=hiç yinelenmiyor, 1=tam tekdüze |
| `max_repeat_run(tokens)` | ardışık en uzun TEK-token zinciri | "ve ve ve" → 3 |
| `type_token_ratio(tokens)` | benzersiz token / toplam token | ≡ distinct-1 |
| `compression_ratio(text)` | len(zlib.compress(t,9))/len(utf-8 bayt) | düşük=tekrarlı |
| `parse_sample_file(path)` | `BAĞLAM: … \|\|\| MOD: …` satırları | `#` başlık atlanır, bozuk satır → warning |

Not: "a b a b" için distinct-1 = 0.5 (2/4), standart distinct-2 = 2/3
(bigramlar (a,b),(b,a),(a,b)); iki değer de testte doğrulanır.

## Baseline (`run_baseline.py`)

`_archive/indexlm/results/phase{1,2,3,4}_samples.txt` (SADECE OKUNUR)
parse edilir; faz × mod başına: distinct-1/2 ve rep-4/ttr üretim-ortalaması,
max_repeat_run grup maksı, zlib birleşik metin. Faz1 tek modlu (`ÜRETİM`,
T=1.0); faz2-4'te `GREEDY` + `SAMPLE`.

Çıktılar: `genmetrics/results/baseline_samples.json` (ham) +
`genmetrics/results/baseline_samples.txt` (tablo).

## Testler

`python3 -m pytest genmetrics/tests -q` — 5 test: toy distinct-n, döngü
olgusu (max_repeat_run + rep-4), TTR sınırları, parser fixture, zlib
determinizmi. Ağır hesap yok.
