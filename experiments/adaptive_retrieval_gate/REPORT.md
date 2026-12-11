# Entropi kapısı: küçük çıkarım taraması

Tarih: 2026-12-11T22:29:02Z
Kapsam: CPU'da çıkarım; eğitim yapılmadı. Tablo ve sayısal hükümler `results/gate_sweep.json` içinden üretilmiştir.

## Ne yaptık
CloudLM'in sıradaki BPE parçası tahminindeki entropisini kullanıp, entropi eşiği aşılınca küçük bir takipçi dizinine başvuran kapıyı test ettik. Eşikler VAL'de seçildi; aynı sabit TEST soruları üzerinde sıklık, doğruluk ve işlem yükünü karşılaştırdık.

## Sonuçlar
| Eşik | τ (nat) | Retrieval sıklığı | Test doğruluğu | Baseline-doğru sorular | Token işlemi proxy | Lookup süresi (s) |
|---|---:|---:|---:|---:|---:|---:|
| low (VAL q=0.25) | 2.516238 | 0.699 (179/256) | 0.285 (73/256) | 70/72 (0.972) | 3353 | 0.183354 |
| medium (VAL q=0.5) | 4.323705 | 0.512 (131/256) | 0.289 (74/256) | 71/72 (0.986) | 3209 | 0.130882 |
| high (VAL q=0.75) | 5.850260 | 0.254 (65/256) | 0.285 (73/256) | 71/72 (0.986) | 3011 | 0.053240 |

Pure baseline: 0.281 (72/256); always-retrieve: 0.281 (72/256).
VAL başa baş adayı: high; VAL retrieval sıklığı 0.25; VAL'de baseline-doğru soruların korunması True.
TEST kontrolü: toplam doğruluk kaybı yok = True; baseline-doğru soruların tümü korundu = False; toplam frekans azalması always-retrieve'e göre 0.746; sıkı başa baş geçti = False .
Sıkı başa baş tasarrufu: ölçülmedi (eşik TEST'te baseline-doğru soruların 71/72'ini korudu).

## Teknik yanıtlar
- LM / çalışma zamanı: `/Users/serkankose/Documents/quann-3d/checkpoints/r10_200k_d64/combined_cap_s42/wiki_cloud_best.pt`; repository CloudLM, PyTorch CPU. BPE: `/Users/serkankose/Documents/quann-3d/checkpoints/r10_200k_d64/combined_cap_s42/wiki_bpe.json`. Yerel Qwen API kullanılmadı: `127.0.0.1:8086` logprobs/top_logprobs isteğini HTTP 400 ile reddetti.
- Mimari künye: giriş 10 BPE token; Transformer 4×256; bulut boyutu 64, bulut gizlisi 512; çıkış 20000 token; toplam parametre 22,341,697 (yüklenen modelden sayıldı). FS/FSG: N/A, QUANN kolu değil; B: N/A, FS/FSG ölçüm bütçesi uygulanmıyor.
- Kapı: tam vocab logits entropisi `H(p)=-Σp ln p`, nat; retrieval `H > τ`; eşik quantile'ları VAL entropisinden, λ=0.3 sabit.
- Altküme: soru, held-out cümle penceresinin ilk 10 BPE tokenı; yanıt sonraki tek BPE tokenı. Validation/test QA benzeri kayıtlar, tam query text ve token ID'leriyle JSON'da.
- Veri/retriever: `/Users/serkankose/Documents/quann-3d/data/turkish_sentences.txt`; filtreli cümleler 159888/19986/19986 (%80/%10/%10, seed 42); index train'den 2000 cümle, `hybridgate.BpeIndexRetriever: train-split BPE follower distribution; no external documents or web retrieval`, anahtar son 3 token. Bütün indeks ayarları JSON'da.
- Maliyet: her politika için 256 aynı model ileri geçişi; token proxy'si giriş + tek çıktı + retrieval anahtar tokenlarıdır. USD/enerji maliyeti ölçülmedi; lookup duvar süresi tabloya ham saniye olarak yazıldı.
- Sınırlamalar: bu doğal dil QA veya belge RAG değil, sonraki-token cloze prototipidir; checkpoint'in aynı corpus ailesini önceden görmüş olma olasılığı dışlanmadı; tek test örneklemi kalibrasyon veya taşınabilirlik kanıtı değildir.

### HÜKMÜ
VAL'de `high` eşiği 0.254 test retrieval sıklığıyla seçildi ve toplam TEST doğruluğu pure baseline'dan düşük çıkmadı (0.285 karşı 0.281). Ancak baseline'ın doğru bildiği sorularda 71/72 yanıt korundu; bu nedenle sıkı kalite-kaybı-yok başa başı TEST'te geçmedi. Gözlem keşifsel ve cloze görevine sınırlı; gerçek belge RAG için eşik yeniden VAL'de seçilmelidir.

## Sade Anlatım
Modelin bir metindeki sıradaki kelime parçasını bulduğu küçük bir deneme yaptık. Beklentimiz, model kararsızsa küçük dizine bakıp değilse bakmamasıydı. Her soru için doğru parçayı bulup bulmadığını ve kaç kez dizine başvurduğunu saydık; bu sayılar yalnızca bu sınırlı örneklerdeki başarıyı ve başvuru yükünü gösterir. Eşiği cevaplara bakmadan ayrı bir ayar bölümünden seçtik. Modelin bildiği bazı cevaplar korunurken bir cevap kayboldu; toplam doğru sayısının artması tek başına hiçbir cevabın zarar görmediğini göstermez. Bu yüzden daha az arama yapmanın bu testte kaliteyi hiç düşürmediğini söyleyemiyoruz. Sonraki adım, aynı yöntemi gerçek sorular ve belgelerle sınamak; buradaki eşik o yeni görev için doğrudan kullanılamaz.
