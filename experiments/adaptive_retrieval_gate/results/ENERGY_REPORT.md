# A3 — Enerji/maliyet muhasebesi

Tarih: 2026-12-11T22:41:02Z
Kapsam: aynı A2 TEST soruları ve CloudLM checkpoint'i; yalnız CPU çıkarımı, eğitim yok, MPS kullanılmadı.

## Ne yaptık
A2'nin kapısız retrieval, yüksek entropi eşiği ve hata yakalama safety-net kollarını aynı test kümesinde koşturduk. Model ve sorular sabit tutuldu; her kolun inference süresi, retrieval sayısı, token işlemi proxy'si ve varsayımsal enerji proxy'si kaydedildi.

## Sonuçlar
| Kol | Retrieval çağrısı | Toplam token proxy | Inference süresi (s) | Enerji proxy (J, tahmini) | Doğruluk |
|---|---:|---:|---:|---:|---:|
| Kapısız (her soruda retrieval) | 256/256 | 3584 | 0.391279 | 5.869186 | 72/256 (0.281) |
| Kapılı (A2 high eşiği) | 65/256 | 3011 | 0.232058 | 3.480873 | 73/256 (0.285) |
| Safety-net (oracle ikinci pass) | 192/256 | 3392 | 0.347688 | 5.215313 | 74/256 (0.289) |

Aynı kalite ölçütü (kapısız retrieval ile soru-bazında aynı doğru/yanlış maskesi) karşılanmadıysa retrieval tasarrufu için 'aynı kalitede' iddiası kurulmaz. Kapı kolu: aynı maske = False; safety-net kolu: aynı maske = False.
Kapı kolunun retrieval sayısı kapısız kola göre 74.61% az; fakat kalite maskesi eşit değil, dolayısıyla bu aynı-kalite kazancı değildir.
Safety-net oracle kolunun retrieval sayısı kapısız kola göre 25.00% az; bu kol gold yanıtla yanlış negatifleri tespit ettiğinden üretimde uygulanabilir tasarruf iddiası değildir.

## Teknik yanıtlar
- LM/checkpoint: `/Users/serkankose/Documents/quann-3d/checkpoints/r10_200k_d64/combined_cap_s42/wiki_cloud_best.pt`; PyTorch CPU; BPE `/Users/serkankose/Documents/quann-3d/checkpoints/r10_200k_d64/combined_cap_s42/wiki_bpe.json`.
- Mimari künye: giriş 10 BPE token; gizli katmanlar Transformer 4×256 + cloud hidden 512; çıkış 20000 token; toplam parametre 22,341,697; FS group 1 / FSG group 3: N/A (CloudLM, QUANN kolu değil); bütçe B: N/A.
- Gate: H(p) > τ; τ=5.850259780883789 nat (A2 VAL high eşik); retrieval karışım katsayısı λ=0.3.
- Enerji: 15.0 W × ölçülen inference wall time. Bu yalnızca 15.0 W varsayımına dayalı hesap proxy'sidir; wattmetre/cihaz güç ölçümü değildir. USD maliyeti ölçülmedi.
- Soru kümesi: 256 A2 TEST cloze sorusu; token işlemi proxy = LM girdi tokenı + tek çıktı tokenı + retrieval anahtar tokenları. Aynı ölçülmüş LM forward süresi üç kola ortak uygulandı; yükleme, indeks kurma ve bir adet ısınma geçişi süreye katılmadı.
- Safety-net sınırlaması: fallback, gate'in atladığı soruda gold yanıtla CloudLM tahminini karşılaştırır. Bu etiket-oracle üst sınırıdır; gerçek kullanımdaki bağımsız hata algılayıcı ölçülmedi ve bu koşulda tasarruf deployment iddiası kurulamaz.

### HÜKMÜ
SONUÇSUZ: bu testte kapı için aynı kaliteyi korurken daha az retrieval yaptığı gösterilemedi. Safety-net kolu gold cevap kullanan oracle olduğundan uygulanabilir kazanç kanıtı değildir. Tek seed/tek test kümesi sonuç-genellemesi sağlamaz.

## Sade Anlatım
Aynı metin parçalarını ve aynı modeli kullanıp, her soruda arama yapmayı, yalnız model kararsız görünürse arama yapmayı ve kaçırılan yanlış cevapları ikinci aramayla yakalamayı karşılaştırdık. Beklentimiz, daha az aramanın doğru cevapları korurken işlem yükünü azaltmasıydı. Süre doğrudan bilgisayarda ölçüldü; enerji sayısı gerçek elektrik ölçümü değil, süreyi varsayılan 15 watt ile çarparak elde edilen kaba bir tahmindir. Bu küçük denemede kapı daha az arama yapsa bile doğru-yanlış cevapların aynı kaldığı gösterilmedi; safety-net ise hatayı altın cevapla bildiği için gerçek üründe hazır bir çözüm sayılmaz. Böylece arama sayısı azalmasının tek başına kaliteyi koruduğunu varsaymıyoruz. Sonraki adım, gold cevaba bakmadan yanlış cevabı bulabilen gerçek bir denetleyiciyi ayrıca ölçmektir.
