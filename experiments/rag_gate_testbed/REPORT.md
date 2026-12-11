# Mini TF-IDF RAG ve A2 entropi kapısı
Koşu UTC: 2026-12-11T22:44:31Z. CPU inference-only; eğitim yapılmadı.
Sayısal ölçümlerin kaynağı: `/Users/serkankose/Documents/quann-3d/results/rag_gate_compare.json`; çalıştırma komutu: `PATH=/opt/homebrew/opt/python@3.14/bin:$PATH python3 experiments/rag_gate_testbed/run_rag_gate.py`.

## Ne yaptık
A2'nin aynı held-out cloze sorularında, eğitim bölümünden alınmış yerel cümleleri TF-IDF ile arayan küçük bir retrieval kolunu CloudLM'in sıradaki BPE tahminiyle birleştirdik. Her-soruda retrieval ve A2'nin sabit yüksek entropi eşiğiyle retrieval'i, aynı sorular/model/indeks üzerinde ölçtük.

## Sonuçlar
| Kol | Retrieval sıklığı | Süre (model + retrieval, s) | Kalite (exact match) | Maliyet |
|---|---:|---:|---:|---|
| Her soruda retrieval | 256/256 (1.000) | 0.316738 s | 71/256 (0.277) | 32558 token işlemi proxy; toplam 0.791653 CPU s; USD ölçülmedi |
| Entropi kapılı | 65/256 (0.254) | 0.174292 s | 72/256 (0.281) | 10334 token işlemi proxy; toplam 0.649207 CPU s; USD ölçülmedi |

Saf CloudLM referansı: 72/256 (0.281) exact match. Sıkı başa-baş ölçütü: 72/72 baseline-doğru yanıt korundu; toplam doğruluk baseline'dan düşük değil = True; geçti = True. Kapılı kol her-soruda retrieval'e göre çağrı azaltımı = 0.746.
Ortak hazırlık/indeks kurulum süresi: 0.474915 s; iki politika için de aynıdır ve bağımsız sistem kurulum maliyeti olarak ilgili kol toplamına eklenmiştir (kollar arasında toplanmaz).

Kalite ölçütü exact match seçildi: her soru tek bir beklenen BPE tokenına sahiptir; bu nedenle deterministik ve LLM-judge gerektirmeyen ölçüttür. Maliyet sütununda hesaplama proxy'si gösterilir. Yerel para/enerji fiyatı yok, USD maliyeti ölçülmedi.

## Teknik yanıtlar
- Soru kaynağı: `/Users/serkankose/Documents/quann-3d/experiments/adaptive_retrieval_gate/results/gate_sweep.json`; validation/test soru metinleri ve gold tokenlar A2 JSON'undan aynen alındı. Test soruları belge dizinine konmadı.
- Corpus/retriever: `/Users/serkankose/Documents/quann-3d/data/turkish_sentences.txt`; 80/10/10 seed=42 bölmesinin yalnız train tarafında bulunan A2 ile aynı 2000 satır indeksi; sklearn TF-IDF unigram+bigrams, top-k=5. Retrieval çıktısındaki token frekansı, eşleşen 3-token devamları varsa onların ağırlıklı sayımıdır; aksi halde getirilen doküman token frekansıdır.
- Kapı: `H=-Σp ln p` nat, tam vocab next-token CloudLM dağılımı; A2'nin VAL seçimi `tau=5.850259780883789` nat, retrieval iff `H > tau`; harmanlama λ=0.3. Eşik yeni göreve göre ayarlanmadı.
- Aynı model: `/Users/serkankose/Documents/quann-3d/checkpoints/r10_200k_d64/combined_cap_s42/wiki_cloud_best.pt`; `CloudLMWithMemory`, CPU; vocab=20000, parametre=22,341,697. Mimari künye: giriş=10 BPE token; gizli katmanlar=Transformer 4×256; CloudLM cloud=64, hidden=512; çıkış=20000 token; toplam parametre=22,341,697; kol: FS grup 1 / FSG grup 3 uygulanmıyor (bu CloudLM kıyası QUANN FS/FSG eğitimi değil); B: N/A (FS/FSG ölçüm bütçesi yok).
- Maliyet: süre, politika başına ortak hazırlık/indeks kurulum süresi + aynı CPU model ileri geçiş zamanı + ölçülen TF-IDF retrieval zamanıdır; token işlemi proxy'si JSON'da ayrıştırıldı. Gerçek USD/enerji maliyeti ölçülmedi.
- Sınır: A2 altkümesi doğal dilli soru-cevap değil; her kayıt 10 BPE tokenlık cloze bağlamı ve sonraki token gold değeridir. Bu nedenle sonuç, serbest biçimli üretken belge-RAG kalitesini kanıtlamaz. TF-IDF dokümanları arama için kullanılır; retrieved-doc continuation prior, CloudLM next-token dağılımına karıştırılır.

### HÜKMÜ
Sıkı başa-baş sonucu: True. Bu hüküm yalnız A2'nin cloze görevine ve bu CPU/TF-IDF indeksine aittir; bir doğal dil RAG başarısı veya genellenebilir eşik kanıtı değildir. A2 eşiğini değiştirmeden taşıdık; retrieval altyapısı değiştiği için olumlu ya da olumsuz sonuç yalnız bu kombinasyonu değerlendirir.

## Sade Anlatım
Aynı küçük soru grubunu iki biçimde denedik: birinde her defasında yerel yazılara baktık, diğerinde model kararsız görünürse baktık. Depo dışı servise bağlanmadan doküman aramasını sınayabilmek için bu basit arama yolunu seçtik. Beklentimiz, daha az aramayla aynı cevapları korumaktı. Her iki yöntemin doğru bulduğu cevapları, kaç arama yaptığını ve bilgisayarda geçen süreyi ölçtük; doğru cevap sayısı bu soru grubundaki başarıyı, arama sayısı ise ne sıklıkta ek bilgiye başvurulduğunu gösteriyor. Yerel arama bu yolu sisteme ekledi, ancak serbest biçimli yanıt üretimini sınamadık. Gerçek para harcamasını ölçmedik. Sonraki adım, gerçek soru-belge çiftleriyle ayrı bir ölçüm yapmaktır.
