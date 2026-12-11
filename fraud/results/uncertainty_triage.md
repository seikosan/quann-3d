# Belirsizlikle Fraud Analist Kuyruğu Sıralaması

Bu rapor yalnız doğal test katındaki sıralama ölçümüdür; otomatik ret iddiası değildir.

## Lift Eğrisi Tablosu

| K | Sıralama | Kuyruk satırı | Yakalanan fraud | Yakalama oranı | Kuyruk precision | Lift |
|---:|---|---:|---:|---:|---:|---:|
| 1% | P(fraud), yüksekten düşüğe | 23,723 | 2131.00 | 67.6508% | 8.9828% | 67.650x |
| 5% | P(fraud), yüksekten düşüğe | 118,613 | 2616.00 | 83.0476% | 2.2055% | 16.610x |
| 10% | P(fraud), yüksekten düşüğe | 237,226 | 2749.00 | 87.2698% | 1.1588% | 8.727x |
| 20% | P(fraud), yüksekten düşüğe | 474,452 | 2893.00 | 91.8413% | 0.6098% | 4.592x |
| 1% | Logit entropisi, yüksekten düşüğe | 23,723 | 106.00 | 3.3651% | 0.4468% | 3.365x |
| 5% | Logit entropisi, yüksekten düşüğe | 118,613 | 561.00 | 17.8095% | 0.4730% | 3.562x |
| 10% | Logit entropisi, yüksekten düşüğe | 237,226 | 1163.00 | 36.9206% | 0.4902% | 3.692x |
| 20% | Logit entropisi, yüksekten düşüğe | 474,452 | 2080.00 | 66.0317% | 0.4384% | 3.302x |
| 1% | P(fraud) belirsizlik bandı | 23,723 | 106.00 | 3.3651% | 0.4468% | 3.365x |
| 5% | P(fraud) belirsizlik bandı | 118,613 | 561.00 | 17.8095% | 0.4730% | 3.562x |
| 10% | P(fraud) belirsizlik bandı | 237,226 | 1163.00 | 36.9206% | 0.4902% | 3.692x |
| 20% | P(fraud) belirsizlik bandı | 474,452 | 2080.00 | 66.0317% | 0.4384% | 3.302x |
| 1% | Rastgele (tek sabit seed) | 23,723 | 30.00 | 0.9524% | 0.1265% | 0.952x |
| 5% | Rastgele (tek sabit seed) | 118,613 | 150.00 | 4.7619% | 0.1265% | 0.952x |
| 10% | Rastgele (tek sabit seed) | 237,226 | 329.00 | 10.4444% | 0.1387% | 1.044x |
| 20% | Rastgele (tek sabit seed) | 474,452 | 640.00 | 20.3175% | 0.1349% | 1.016x |

## Ölçüm Kapsamı

- Test satırı: 2,372,258; fraud: 3,150; doğal fraud oranı: 0.132785%.
- Checkpoint SHA-256: `c2476b883b977f6f800714b82688c09f01fc9339b9ec2e222d5ed503b64b9ade`.
- Model künyesi: giriş 13 özellik; gizli/ara genişlikler 8, 128, 64; çıkış 1; toplam parametre 143,050 (aktif çıkarım parametresi 134,658); kol Uygulanamaz: fraud triage sıralama ölçümü; FS/FSG eğitim kolu değil; bütçe B Uygulanamaz: çıkarım ölçümü; FS/FSG arama bütçesi değil.
- Lift, analist kuyruğundaki fraud yüzdesinin doğal test fraud yüzdesine oranıdır. Top-K kesiminde eşit puanlı satırlar kesirli dağıtılır.
- Entropi ve olasılık bandı aynı ikili belirsizlik sıralamasının dönüşümleridir; ayrı sinyaller değildir.
- Karşılaştırma uyarısı: kartta anılan eski 120.2x değer, `fraud/results/explain_upper_slice_prefix_20261026.json:42` içindeki eşik-liftidir; güncel `fraud/results/explain_upper_slice.json:43` değeri 169.559x'tir. Farkın nedeni bu ölçümde doğrulanmadı. Her ikisi de eşik ölçüsüdür; burada raporlanan sabit top-K sonuçlarıyla doğrudan karşılaştırılamaz.

## Hükmü

Belirsizlik sıralaması P(fraud) sıralamasından her dört kuyruk boyutunda da zayıf kaldı: 1% kuyruğunda 3.365x'e karşı 67.650x, 5%'te 3.562x'e karşı 16.610x, 10%'da 3.692x'e karşı 8.727x ve 20%'de 3.302x'e karşı 4.592x (`fraud/results/uncertainty_triage.json:59-188`). Rastgele sıralama bu koşuda yaklaşık 1x lift verdi (`:189-228`). Belirsizlik rastgeleden biraz daha iyi fraud yoğunluğu sağladı, ama analist kuyruğunda fraud bulmak için P(fraud)'a ek, yararlı bir sıralama sinyali göstermedi; otomatik ret kararı için de kanıt değildir.

## Sade Anlatım

İşlemleri, dolandırıcılık olabileceği en yüksek görünenlere göre ve modelin kararsız kaldıklarına göre ayrı ayrı sıraya dizdik. Beklentimiz, kararsız kalanları analiste önce göstermenin rastgele seçimden ve en şüpheli görünenleri öne almaktan daha çok dolandırıcılık buldurmasıydı. Bütün test grubunda işlemlerin yaklaşık yüzde 0,13'ü dolandırıcılıktı. Kararsızlık sırasındaki ilk yüzde 1'de oran yüzde 0,45 oldu; yani tüm gruptakinden yaklaşık 3,4 kat yüksekti. Yüzde 5, 10 ve 20'lik kuyruklarda oranlar sırasıyla yüzde 0,47, 0,49 ve 0,44 oldu; tüm gruba göre yaklaşık 3,6, 3,7 ve 3,3 kat daha yüksekti. En şüpheli görünenleri öne aldığımızda aynı kuyrukların oranları yüzde 8,98, 2,21, 1,16 ve 0,61 oldu; bunlar tüm gruba göre yaklaşık 67,7, 16,6, 8,7 ve 4,6 kattı. Kararsızlığa göre sıralama rastgele seçimden biraz daha iyi çıktı, ama şüpheli görünenleri öne almaktan belirgin biçimde geride kaldı. Bu nedenle kararsız işlemleri öne almak, daha güçlü şüphe uyandıran işlemleri analist kuyruğunda geriye itebilir. Model yapısı değişmedi, yalnızca sıralama ölçümü eklendi. Sonraki adım, seçilen sırayı insan analistlerin değerlendirmesiyle sınamak; bu sonuçlar otomatik ret gerekçesi değildir.
