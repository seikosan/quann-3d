# RAG'de adaptif retrieval: QUANN için konumlanma

## Kapsam ve kısa hüküm

Bu tarama yalnızca retrieval'in ne zaman/kaç kez çağrılacağı eksenindedir; retrieval kalitesini düzelten veya belge seçen yöntemleri ayrı işaretler. Literatürde kapı sinyalleri zaten çeşitlidir: varlık popülerliği, soru karmaşıklığı, üretilen token olasılığı/entropisi, modelin öğrenilmiş kontrol token'ı, iç katman temsilleri ve semantik belirsizlik. Bu nedenle yenilik iddiası “belirsizliğe göre retrieval” olamaz.

Hedefli taramada QUANN/nokta-bulut kaynaklı bir belirsizlik sinyalinin RAG retrieval kapısı olarak kullanıldığı bir çalışma bulamadım. Bu, tüm yayınlar için yokluk kanıtı değil; benzer görünen yöntemler (özellikle LLM iç-durum belirsizliği ve nokta bulutu belirsizlik kestirimi) QUANN sinyalinin kendisi değildir. Konumlanabilecek dar fark: nokta-bulut/QUANN belirsizliğinin RAG kapısında, token-logit ve model iç-durum kapılarına karşı kontrollü sınanması.

Bu dosya literatür sentezidir; QUANN deneyi/ölçümü veya kod değişikliği yapılmadı. Aşağıdaki yüzdeler ve süreler yalnızca atıf yapılan makalelerin kendi kurulumlarındandır; doğrudan ortak benchmark sonucu gibi okunmamalı.

## Karşılaştırma tablosu

| Sistem | Retrieval sinyali | Benchmark'lar | Frekans × kalite sonucu |
|---|---|---|---|
| Mallen et al., Adaptive Retrieval (ACL 2023) | Sorudaki varlıkların Wikipedia sayfa görüntülenmesi/popülerliği; nadir varlığa retrieval | PopQA (14K soru), EntityQuestions | PopQA'da performans en çok %10'a kadar artarken GPT-3 API maliyeti yarıya indi; EntityQuestions'ta benzer performansla maliyet %15 azaldı. Çağrı oranı bu özet sonuçlarda yüzde olarak verilmez. [Makale §6, Şekil 11–12](https://arxiv.org/html/2212.10511v4) |
| FLARE (EMNLP 2023) | Gelecek cümlenin geçici taslağındaki düşük olasılıklı token/span; belirsiz kısmı sorguya çevirip tekrar üretir | 2WikiMultiHopQA, StrategyQA, ASQA, WikiAsp | Dört uzun-biçimli bilgi görevinde sabit/çok-zamanlı retrieval karşısında üstün veya rekabetçi kalite raporlanır. Ana özet çağrı oranı/kalite eğrisini tek bir sayıyla vermez; token eşiğiyle sıklık ayarlanır. [Makale](https://arxiv.org/html/2305.06983v2), [ACL](https://aclanthology.org/2023.emnlp-main.495/) |
| UniWeb (Findings ACL 2023) | Üretilen yanıtın token olasılıklarından hesaplanan çıktı entropisi; eşik üstüyse web araması | 16 bilgi-yoğun görev; tek bir QA benchmark'ına indirgenmiyor | Seçici Google araması ve web destekli öğrenme ile geniş görevlerde iyileşme bildirilir; burada erişilen ana metin özetinde retrieval oranı ile kalite eşleşmesi sayısal verilmez. [Makale](https://arxiv.org/html/2305.10998v2) |
| Self-RAG (ICLR 2024) | Eğitimli modelin `Retrieve` yansıtma/kontrol token'ı; token olasılığı eşiğiyle retrieval sıklığı ayarlanabilir | PopQA, TriviaQA, PubHealth, ARC-Challenge, ASQA ve biyografi üretimi | Retrieval azaltılınca PopQA doğruluğu göreli %40 düşebilirken PubHealth'te düşüş %2 düzeyinde raporlanır: fayda göreve bağlıdır. Eşik-sıklık eğrisi gösterilir; tek evrensel çağrı oranı yoktur. [Makale](https://arxiv.org/html/2310.11511v1), [yazarların proje sayfası](https://selfrag.github.io/) |
| Adaptive-RAG (NAACL 2024) | Küçük, eğitilmiş sınıflandırıcı soruyu basit / tek-adım / çok-adım olarak sınıflar; etiketler model başarısı ve veri kümesi varsayımından üretilir | SQuAD, Natural Questions, TriviaQA, MuSiQue, HotpotQA, 2WikiMultiHopQA | FLAN-T5-XL tablosunda ortalama retrieval-adım sayısı 2.17; her soruda çok-adım yaklaşımında 4.69. F1 sırasıyla 46.94 ve 48.85. Sınıflandırıcı dağılımı: retrieval yok %8.60, tek-adım %53.33, çok-adım %38.07. Adaptasyon sabit çok-adım maliyetini azaltır; tek retrieval'den daha az çağrı yaptığı anlamına gelmez. [Makale, Tablo 1 ve 3](https://arxiv.org/html/2403.14403v2) |
| SeaKR (ACL 2025) | LLM'nin FFN/iç katman temsillerinden çoklu üretimler arası tutarlılık; yüksek belirsizlikte çağrı. Aday belge, belirsizliği en çok azaltmasına göre yeniden sıralanır | 2WikiMultiHopQA, HotpotQA, IIRC; Natural Questions, TriviaQA, SQuAD | Çok-adım QA'da F1: 2Wiki 36.0, HotpotQA 39.7, IIRC 23.5; baselines üstünde sonuç bildirir. Ana sonuç tabloları çağrı oranını vermediğinden frekans-kalite yüzdesi çıkarılamaz. [ACL 2025 makalesi](https://aclanthology.org/2025.acl-long.1312/) |
| SUGAR (2025, arXiv önbaskı) | Anlamı aynı farklı yanıtları kümeler ve semantik entropi hesaplar; düşükte retrieval yok, ortada tek, yüksekte çok-adım | SQuAD, Natural Questions, TriviaQA, HotpotQA, 2WikiMultiHopQA | TriviaQA'da ortalama adım 0.77 ve F1 64.25; tek-adım satırı F1 62.40 / 1.00 adımdır. HotpotQA'da SUGAR F1 49.85 / 2.31 adım, çok-adım baseline F1 56.54 / 5.53 adımdır. Adım azalması her veri kümesinde kaliteyi korumaz; hesaplama süresi de SUGAR'da artabilir. [Makale, Tablo I–II ve §III](https://arxiv.org/html/2501.04899v1) |
| TARG (2025, arXiv önbaskı) | Kısa, retrieval'sız taslak logitlerinden ortalama token entropisi, ilk-iki logit farkı (margin) veya birkaç taslağın değişkenliği | NQ-Open, TriviaQA, PopQA; ayrıca MuSiQue ve ASQA | Qwen2.5-7B tablosu: TriviaQA'da margin EM/F1 62.2/62.6, retrieval oranı 0.338; Always-RAG 57.6/57.2, oran 1.000; Variance 61.8/62.2, oran 0.006. PopQA'da margin 23.0/23.1, oran 0.124; Always 14.6/14.6. NQ-Open'da margin 39.6/38.8, oran 0.304; Always 37.4/36.7. Aynı tabloda Never-RAG de karşılaştırılır; bunlar bu backbone/kurulumun sonuçlarıdır. [Makale, Tablo 1](https://arxiv.org/html/2511.09803v1) |
| CRAG (2024) — ayrım notu | İlk retrieval'den sonra getirilen belgelerin kendi alaka/güven puanı; zayıf kanıtta arama düzeltme veya web araması | Kısa/uzun üretim görevleri; PopQA, Bio, PubHealth, ARC | Bir ilk retrieval'i kalite puanıyla denetler; retrieval çağrısını baştan atlayan bir kapı değildir. Dolayısıyla “her soruda retrieval”e karşı frekans düşüşü sonucu olarak sayılmamalı. [Makale](https://arxiv.org/abs/2401.15884) |

## Literatürde sinyal aileleri ve ne anlama geldikleri

- **Logit/çıktı belirsizliği:** FLARE düşük token olasılığını üretim sırasında izler; UniWeb çıktı entropisini eşikler. TARG, entropi yanında top-1/top-2 logit aralığı ve kısa örnekler arası değişkenliği karşılaştırır. TARG'da talimatla eğitilmiş daha keskin modellerde entropinin ayırt ediciliği zayıflayabilir; tek bir sinyalin her modelde iyi olduğu varsayılmamalı.
- **Modelin kendi yargısı / eğitimli yönlendirme:** Self-RAG kontrol token'ı üretir; Adaptive-RAG önceden soru karmaşıklığı sınıflandırır. Birincisi ek eğitim ister, ikincisi etiket/sınıflandırıcıya dayanır.
- **İç temsil / semantik belirsizlik:** SeaKR iç FFN temsillerindeki üretimler arası tutarlılığı; SUGAR yüzey biçimini değil anlam kümelerini kullanır. Bunlar belirsizlik sinyalidir, fakat QUANN veya nokta-bulut geometrisi değildir.
- **Soru/veri istatistiği:** Mallen varlık popülerliği kullanır; soru metni ve dış popülerlik ölçüsü üzerinden parametre bilgisi için vekil kurar. Soru zorluğu da bu ailede sınıflandırılabilir, ama “model emin mi?” ölçümüyle aynı şey değildir.
- **Retriever'ın skoru:** CRAG'de relevance/confidence, belge geldikten sonra hesaplanır. Bu, baştan çağrı kararından ziyade retrieval sonrası düzeltme/filtre kapısıdır.

## QUANN/nokta-bulut sinyali için hüküm

**Literatürde var:** RAG'de token olasılığı/entropisi, üretilen kontrol işaretleri, soru karmaşıklığı, varlık popülerliği, iç model temsilleri ve semantik belirsizlikle retrieval'i koşullandırma örnekleri var. Ayrıca 3B nokta bulutlarında belirsizlik kestirimi ve nokta temsillerinden belirsizlik çıkarımı ayrı bir bilgisayar-görüsü literatürü.

**QUANN için bulunmayan:** Hedefli web taramasında QUANN/nokta-bulut belirsizliğini RAG'in “retrieve / skip” kararına bağlayan doğrudan bir yayın bulunmadı. Exact “QUANN” araması benzer isimli set-fonksiyonu mimarisi çalışmalarına da gidiyor; bunlar adaptif-RAG kanıtı değil. “Bulunmadı” sonucunu kapsamlı bibliyografik yokluk ispatı olarak değil, tarama sınırı içinde negatif bulgu olarak okuyun.

**Tahmin / araştırma konumu:** QUANN belirsizliği yeni bir karar sinyali olabilir; bunun retrieval'e yaradığı henüz ölçülmüş değildir. Yenilik iddiası ancak QUANN kapısının, aynı model/veri/retriever ve aynı bütçede Never-RAG, Always-RAG, logit-margin/entropy ve (uygunsa) Adaptive-RAG karşısında kalite–retrieval oranı–gecikme eğrisiyle sınanmasıyla desteklenir. Bu kartta deney yapılmadı.

## Kaynaklar

1. Mallen et al. (2023), *When Not to Trust Language Models*, ACL 2023: https://aclanthology.org/2023.acl-long.546/ ; tam metin https://arxiv.org/html/2212.10511v4
2. Jiang et al. (2023), *Active Retrieval Augmented Generation* (FLARE), EMNLP 2023: https://aclanthology.org/2023.emnlp-main.495/ ; tam metin https://arxiv.org/html/2305.06983v2
3. Li et al. (2023), *The Web Can Be Your Oyster for Improving Large Language Models* (UniWeb), Findings ACL 2023: https://aclanthology.org/2023.findings-acl.46/ ; tam metin https://arxiv.org/html/2305.10998v2
4. Asai et al. (2024), *Self-RAG*, ICLR 2024: https://arxiv.org/html/2310.11511v1 ; https://selfrag.github.io/
5. Jeong et al. (2024), *Adaptive-RAG*, NAACL 2024: https://aclanthology.org/2024.naacl-long.389/ ; tam metin https://arxiv.org/html/2403.14403v2
6. Yao et al. (2025), *SeaKR*, ACL 2025: https://aclanthology.org/2025.acl-long.1312/
7. Zubkova et al. (2025), *SUGAR*, arXiv:2501.04899: https://arxiv.org/html/2501.04899v1
8. Wang et al. (2025), *Retrieval as a Decision: Training-Free Adaptive Gating for Efficient RAG* (TARG), arXiv:2511.09803: https://arxiv.org/html/2511.09803v1
9. Yan et al. (2024), *Corrective Retrieval Augmented Generation* (CRAG): https://arxiv.org/abs/2401.15884
10. Cai et al. (2023), *Uncertainty Estimation for 3D Dense Prediction via Cross-Point Embeddings*: https://arxiv.org/abs/2209.14602 (3B belirsizliği; RAG kapısı değil).

## Sade Anlatım

- **Ne yaptık:** RAG sistemlerinin dış kaynağa ne zaman başvurduğunu anlatan çalışmaları karşılaştırdık.
- **Ne bekliyorduk:** QUANN/nokta-bulut belirsizliği daha önce bu kararda kullanılmış mı diye doğrulamayı.
- **Neyi ölçtük:** Bu belgede kendi modelimizi ölçmedik; makalelerin bildirdiği retrieval oranı, yanıt kalitesi ve maliyet sayılarını yan yana koyduk.
- **Neden bu yolu seçtik, neyi feda ettik:** Literatür taramasıyla mevcut yöntemleri ayırdık; aynı koşullarda kendi karşılaştırmamızı yapmadık.
- **Yapısal olarak ne değişti ve faydası:** Araştırma klasörüne kaynaklı bir konumlanma belgesi eklendi; benzer fikirleri QUANN'e aitmiş gibi sunma riski azaltıldı.
- **Sırada ne var:** QUANN belirsizliğinin gerçekten daha az aramayla benzer ya da daha iyi yanıt verip vermediği, ayrı bir deneyde karşılaştırılmalı.
