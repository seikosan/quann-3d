# τ/λ TF-IDF Yeniden Kalibrasyonu ve Gold-Bağımsız Hata Denetleyicisi

## Ne yaptık
TF-IDF belge araması için eşik τ ve karışım ağırlığı λ değerlerini yalnız VAL üzerinde karşılaştırdık; önceden belirlenen kuralla tek konfigürasyon seçip TEST'i bir kez değerlendirdik. Ardından yalnız çıkarım anında mevcut sinyallerle bir hata denetleyicisi VAL'de eğitilip donduruldu ve aynı TEST sonuçları üzerinde bir kez ölçüldü.

## Sonuçlar
| Ne | Değer | Basit anlam |
|---|---:|---|
| VAL seçimi | τ=4.323705 nat; λ=0.3 | VAL'de en çok doğru yanıt; eşitlikte az çağrı ve düşük müdahale ağırlığı |
| VAL seçilmiş kol | 67/256 doğru; 128 arama | Yalnız seçim verisindeki sonuç |
| TEST donmuş kapı | 72/256 doğru; 131/256 arama | Seçimden sonra bir kez ölçülen sonuç |
| TEST CloudLM, retrieval yok | 72/256 doğru | Kapı etkisini karşılaştırma tabanı |
| Önceki A2 sabit yüksek eşik (τ=5.850260, λ=0.3) | 72/256 doğru; 65 arama | Önceden kaydedilmiş aynı TEST dilimindeki A2 ölçümü |
| Yeniden kalibrasyon − önceki A2 | EM farkı +0; arama farkı +66 | Daha çok arama kaliteyi artırdı mı? |
| TEST AUROC | 0.8011; bootstrap %95 aralık [0.7311, 0.8647] | Hataları doğru yanıtlardan sıralama gücü; 0,5 şans düzeyidir |
| TEST denetleyici operating point | 84/256 bayrak (%32.8); 77/184 hata yakalama (%41.8) | VAL'de en çok %25 bayrak bütçesiyle seçilmiş eşikteki TEST görünümü |
| TEST zararlı flip | 0 | CloudLM'in doğru yanıt verip kapının bozduğu sorular |

## Teknik yanıtlar
- Kaynaklar: A2 `experiments/adaptive_retrieval_gate/results/gate_sweep.json`; önceki A2/RAG karşılaştırması `results/rag_gate_compare.json` (τ/λ: `gate`; önceki TEST karşılaştırması: `test.policies`); koşu çıktısı `experiments/gate_recalibration/results/gate_recalibration.json`; komut `/opt/homebrew/bin/python3 experiments/gate_recalibration/run_recalibration.py`. Yeni ölçüm sayıları JSON içindeki `selection.validation_selected_metrics`, `test_frozen_policy` ve `detector_test` alanlarından alınmıştır.
- Protokol: validation sorularında genişletilmiş quantile τ ızgarası + A2 q=.25/.50/.75 eşikleri; λ∈{0.3,0.5}. Seçim kuralı test açılmadan sabitlendi: maks VAL exact-match; eşitlikte az retrieval; sonra küçük λ; son eşitlikte yüksek τ. Seçim `maximize VAL exact-match; ties minimize retrieval calls, then lambda, then maximize tau`.
- Denetleyici özellikleri: `cloud_entropy_nats, cloud_top1_probability, cloud_top1_margin, retrieved, tfidf_similarity_top1, tfidf_similarity_top2, tfidf_similarity_top3, tfidf_similarity_top4, tfidf_similarity_top5, retrieved_top1_probability, retrieved_top1_margin, cloud_retrieved_top1_agreement`. Bunlar CloudLM entropy/top1 güveni, seçilmiş kapıdaki retrieval bayrağı, TF-IDF benzerlikleri, retrieved dağılım güveni ve iki top-token'ın uyuşmasıdır. `retrieval_continuation_matches` ve gold token/prediction eşitliği özelliklerden dışarıda bırakıldı; exact-match yalnız hedef etikettir.
- Denetleyici: VAL üzerinde StandardScaler + LogisticRegression (C=1, class_weight=balanced); VAL'de en çok %25 bayrak oranı kısıtı altında hata yakalamayı maksimize eden skor eşiği donduruldu. TEST'te AUROC=0.8011, bootstrap %95 aralık=[0.7311,0.8647]; operating point bayrak oranı=0.3281, hata yakalama=0.4185. AUROC aralığının alt sınırı 0,5'i aşıyor=True; bu, yalnız sabit test örneğinde sıralama sinyalini destekler.
- Mimari künye: giriş=10 BPE token; gizli katmanlar=Transformer 4×256; CloudLM cloud=64, hidden=512; çıkış=20000 token; toplam parametre=22,341,697; kol=FS grup 1 / FSG grup 3 uygulanmıyor (CloudLM inference); bütçe B=N/A (FS/FSG ölçümü değil). CPU-only, eğitim yok.
- Sınır: 256 soruluk tek cloze test grubu, serbest biçimli QA değil. AUROC ve operating point bu örnek ve bu TF-IDF/CloudLM bileşimine aittir; dış geçerlilik veya dağıtım güvenliği kanıtı değildir.

## HÜKMÜ
Yeniden kalibrasyon, önceki A2 sabit yüksek eşiğine göre kalite artışı vermedi: yeni kapı 72/256, A2 72/256 doğru yanıt verdi. Yeni seçim 131 arama yaptı; önceki A2 yalnız 65 aramayla aynı kaliteyi korumuştu (`results/rag_gate_compare.json`). Denetleyici TEST AUROC=0.8011, bootstrap %95 aralığı=[0.7311,0.8647]; alt sınır 0,5'i aşıyor. Bu sabit testte sıralama sinyali var; ancak operating point soruların %32.8'ini işaretleyerek hataların %41.8'ini yakaladı ve VAL'deki %25 bayrak bütçesini aştı. Küçük cloze örneği nedeniyle genellenebilir veya deployable safety-net hükmü **kurulmuyor**.

## Sade Anlatım
Önce yalnız eğitim/ayar için ayrılmış küçük soru grubunda aramanın ne zaman açılacağını ve arama sonucuna ne kadar ağırlık verileceğini seçtik. Sonra bu ayarı değiştirmeden ayrı test sorularında bir kez denedik. Ayrıca modelin kendi güveni ve arama sonuçlarının benzerliği gibi cevap anahtarını bilmeden görülebilen işaretlerden, modelin yanlış yapabileceği soruları önceden işaretleyen bir yardımcı kurduk. Arama doğru cevap sayısını artırmadıysa bu, ek aramanın bu örneklerde kalite kazancı getirmediği anlamına gelir. Denetleyicinin başarı ölçüsü, yanlışları doğru yanıtlardan ne kadar iyi ayırdığı ve kaç soruyu işaretleyerek hataların ne kadarını yakaladığıdır. Bu yapı mevcut modele eğitim yaptırmaz; yalnızca hangi sorularda arama yapılacağını ve hangi çıktının gözden geçirileceğini belirler. Sonraki adım, yeterli sinyal varsa daha geniş ve gerçek kullanıcı sorularıyla bağımsız doğrulamadır.
