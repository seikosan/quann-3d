# Belirsizlik kapısı: A2–C2 köprü notu

## Karar özeti

İki işte de bir belirsizlik puanı karar sıralamasını/eylemini etkiliyor; fakat aynı puan veya doğrulanmış ortak “pahalı yol” motoru değiller. A2’de eşik aşılınca retrieval çağrılıyor; seçilen eşik toplam doğruluğu düşürmedi, ancak zaten doğru olan yanıtların tümünü korumadı. C2’de belirsizlik, işlemleri analist kuyruğunda sıraladı; şüphe puanına göre sıralamadan belirgin biçimde zayıf kaldı. Bu nedenle ortak motorun faydası kanıtlanmış sayılmaz.

**Öneri:** Şimdilik tek çalışan `uncertainty_gate` modülü çıkarmayın. Arayüz fikrini ortak tutun; sinyal üretimi, eşik kalibrasyonu ve eylem politikalarını ürünlerde ayrı bırakın. C2 bir “derin inceleme tetikleme” testi değildir.

## Ortak soyutlama, farklı sinyaller

Soyut akış şu şekilde ifade edilebilir: **bağlama özgü sinyal → doğrulama/kalibrasyonla seçilmiş karar sınırı → eylem**. Bu, ortak bir tasarım ailesidir; ham ölçümler aynı ölçek veya aynı anlamda değildir.

- **A2 / CloudLM:** tüm kelime-parçası olasılık dağılımının entropisi `H=-Σp ln p` (nat); `H > τ` ise takipçi dizinine bakılıyor. Yüksek eşik `τ=5.850260` VAL dağılımının 0,75 quantile’ından seçildi; testte 65/256 sorguda retrieval oldu. Bu, cloze/sonraki-parça prototipidir; doğal soru-cevap RAG değildir. Kaynak: `experiments/adaptive_retrieval_gate/REPORT.md:22-28`, `:10-19`.
- **C2 / fraud triage:** tek bir ikili sınıflandırma çıktısının Bernoulli logit entropisi veya `min(p,1-p)` belirsizlik bandı; kayıtlar bu puana göre top-K analist kuyruğunda sıralandı. JSON, iki puanın aynı ikili sıralamanın monoton dönüşümleri olduğunu belirtir; ayrı sinyaller değiller. Bu sıralama, retrieval ya da daha pahalı model çağrısı yapmadı. Kaynak: `fraud/results/uncertainty_triage.json:232-237`; rapor `fraud/results/uncertainty_triage.md:26-33`.

Dolayısıyla ikisi “model kararsızlığından yararlanma” ailesinde olsa da entropinin tanımı, birimi, görev ve seçilen eylem farklıdır. A2’nin nat cinsinden τ değeri fraud triage’a taşınamaz; fraud sıralama kesimleri de A2 retrieval eşiği değildir.

## Ölçülen sonuçlar ve köprünün sınırı

| Bağlam | Gözlenen sonuç | Tasarım açısından anlamı |
|---|---|---|
| A2, yüksek eşik | Pure doğruluk 72/256; kapılı 73/256. Baseline’da doğru 72 yanıtın 71’i korundu; retrieval 65/256. | Toplam doğru sayısı arttı ama “hiç doğru yanıt kaybetmeme” koşulu başarısız. Sıkı kalite-korumalı tasarruf kanıtı yok; para/enerji maliyeti ölçülmedi. Kaynak: `experiments/adaptive_retrieval_gate/REPORT.md:14-19,27-31`. |
| C2, belirsizlik sıralaması | Lift: kuyruğun %1’inde 3.365×, %5’inde 3.562×, %10’unda 3.692×, %20’sinde 3.302×. Aynı kesimlerde `P(fraud)` sıralaması sırasıyla 67.650×, 16.610×, 8.727×, 4.592×. | Belirsizlik rastgele sıradan daha iyi fraud yoğunluğu buldu; fakat fraud olasılığı sıralamasına ek değer göstermedi. Sonuç offline sıralamadır; analist performansı veya otomatik ret güvenliği ölçülmedi. Kaynak: `fraud/results/uncertainty_triage.md:7-24,35-41`. |

C2’nin lift’i “belirsizlik-kapılı pahalı inceleme kazanç sağladı” diye yorumlanamaz: ölçülen şey, zaten mevcut test kayıtlarından sabit boyutlu kuyruk seçmekti; inceleme maliyeti, inceleme sonrası karar kalitesi veya işlem süresi karşılaştırılmadı. Birlikte okunduğunda A2 yalnızca sınırlı cloze koşulunda bir olasılık sinyali verir; C2 ise belirsizliği birincil sıralama ölçütü yapmak yerine `P(fraud)` puanını öne çıkarır.

## Mimari künyesi

| Ölçüm | Girdi | Gizli katman(lar) | Çıkış | Toplam parametre | Kol / bütçe |
|---|---|---|---|---:|---|
| A2 CloudLM | 10 BPE token | 4×256 Transformer; bulut boyutu 64, bulut gizlisi 512 | 20.000 token | 22.341.697 | FS/FSG: uygulanamaz; B: uygulanamaz (çıkarım ölçümü) |
| C2 fraud triage | 13 özellik | genişlikler 8, 128, 64 | 1 | 143.050 (aktif çıkarım 134.658) | FS/FSG: uygulanamaz; B: uygulanamaz (çıkarım ölçümü) |

Kaynaklar: `experiments/adaptive_retrieval_gate/REPORT.md:22-27`; `fraud/results/uncertainty_triage.json:30-51`. Bu notta yeni model/eğitim/deney yapılmadı.

## Patent v2.1 kapsam notu

`patentson/v2/NOTLAR.md:5-7` v2.1’i vekil geri bildirimi düzeltmeleri olarak tanımlıyor; ancak taranan `patentson/v2/patent_v2.md:3` başlığı “v2.0” diyor. Sürüm etiketi farkı belge sahibince teyit edilmeli.

Taranan claim’lerde yakın mekanizmalar var: claim 4’te bulut varyansına dayalı **evrim adımı sayısının** uyarlanması (`patentson/v2/patent_v2.md:773`); claim 10’da varyans/attractor mesafesi eşikleriyle **OOD işaretleme** (`patentson/v2/patent_v2.md:807-809`). Açıklama [0093] ve [0261]–[0263] de yakınsamada erken durmayı anlatıyor (`patentson/v2/patent_v2.md:216,576-580`). Ancak taranan claim metninde belirsizlik puanının pahalı/ucuz iki çıkarım yolundan birini seçmesi veya retrieval tetiklemesi açıkça yer almıyor. Bunlar eşik kullanımı bakımından komşu kavramlar; yol seçimiyle aynı mekanizma oldukları varsayılmamalı. Ayrı claim adayı olarak vekil incelemesine sunulabilir; bu not yenilik, patentlenebilirlik veya hukuki kapsam hükmü değildir.

## Sonraki adım

Önce uygulama değil, sözleşme ortaklaştırılsın: `signal(input)`, `threshold(validation_data)`, `choose_action(score, threshold)`, ayrıca seçilen eylem ve gerekçesinin kaydı. Sinyal adaptörleri ve kalibrasyon her görevde ayrı kalmalı; yalnız bu arayüzün taşınabilirliği tasarlanabilir. Tek modül kararını erteleyin: A2’de kalite-korumalı fayda gösterilmedi, C2’de belirsizlik sıralaması güçlü fraud puanını geçmedi ve pahalı inceleme eylemi sınanmadı. Sonraki deney ayrı kapsamla, gerçek QA/RAG ve analist iş akışında kalite ile maliyeti birlikte ölçmelidir; bu kartta deney yapılmamıştır.

## Sade Anlatım

İki farklı işte, modelin ne kadar emin görünmediğine bakarak ne yapılacağını karşılaştırdık. Birinde model kararsız görünürse küçük bir bilgi dizinine bakıldı; ötekinde işlemler analiste gösterilme sırasına kondu. İlk işte toplam doğru cevap sayısı azalmadı, ama modelin önceden doğru bildiği bir cevap kayboldu. İkinci işte kararsız işlemler, rastgele seçime göre daha iyi görünse de dolandırıcılık ihtimali yüksek olanları öne almaktan çok daha kötüydü. Bu yüzden bugün tek ortak çalışan parça yazmak yerine yalnızca ortak bir karar biçimi tarif ediyoruz; her iş kendi ölçüsünü ve sınırını ayrı seçmeli. Daha sonra gerçek belge soruları ve analist değerlendirmeleriyle hem doğruluğu hem harcanan işi ölçmek gerekir.
