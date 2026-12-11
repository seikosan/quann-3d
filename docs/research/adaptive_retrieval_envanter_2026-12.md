# Entropi/belirsizlik envanteri ve adaptif retrieval konumu

Tarih: 2026-12-12
Kapsam: `cloudlm/`, `quann_cloud/`, `hybridgate/` kod taraması; ilgili mevcut `fraud/results/` kalibrasyon artefaktlarının ayrımı; adaptif retrieval literatürü. Kod, deney veya commit yapılmadı.

## Kısa hüküm

- Entropi hesabı depoda **var**: `hybridgate` CloudLM logits'lerinden token-sonrası dağılım entropisini nat cinsinden çıkarıyor ve eşiğe göre indeks dağılımını harmanlıyor (`hybridgate/gate.py:1-7,61-68,225-244`).
- Bu, “entropiyle retrieval açma” fikrinin genel ilke olarak yeni olduğu anlamına gelmiyor. FLARE, DRAGIN, ETC ve özellikle TARG aynı geniş sinyal ailesinde; TARG doğrudan entropi-eşikli, eğitimsiz ve hesap/erişim bütçesini amaçlayan kapı sunuyor.
- Bizim ayırt edici tarafımız şu an **sinyal değil, kapının neyi ve nasıl yönettiği**: her sonraki-token adımında, yerel BPE takipçi indeksini CloudLM dağılımıyla karıştırmak. Bu standart belge getiren RAG'den farklı bir arayüzdür; tek başına bilimsel yenilik iddiası değildir (`hybridgate/README.md:10-20`; `hybridgate/run_eval.py:152-188`).
- Mevcut iki-seed sonucu seçici harmanlamanın faydalı olabileceğine işaret ediyor; entropinin doğru/yanlış bilgiyi iyi kalibre ettiğini veya dış kaynaklı yerel LM maliyetini düşürdüğünü **kanıtlamıyor** (`RESEARCH.md:22,24`).

## 1. Depo envanteri

| Alan | Ölçülen / bulunan | Bulunmayan veya karıştırılmaması gereken |
|---|---|---|
| `cloudlm/` | Sonraki-token logits ve softmax üretimi var (`cloudlm/model.py:211,328-334`). | Bu taramada entropi, güven kalibrasyonu (ECE/Brier gibi) veya logit-belirsizlik metriği bulunmadı; logits üretmek tek başına entropi ölçümü değildir. |
| `quann_cloud/` | Dil-modeli çapraz entropi kaybı/evaluasyonu var (`quann_cloud/src/qcloud_quann.py:44-52`; `quann_cloud/src/qcloud_network.py:268-274`). | Eğitim/eval kaybı, örnek başına tahmin belirsizliği kalibrasyonu değildir; bu taramada entropy/logit-uncertainty ölçümü yok. |
| `hybridgate/` | `H(p_cloud)=-Σp log p` doğal logla hesaplanıyor, dağılım entropisi nat biriminde (`gate.py:61-68`). VAL'de entropi ortalaması/quantile'ları ve kapı oranı raporlanıyor (`run_eval.py:331-359,447-450`). | Doğru/yanlış tahminle entropi ilişkisi, ECE/Brier, OOD ayırımı veya belirsizlik kalibrasyonu raporlanmıyor. Entropi yüksekliği “model bilmiyor” garantisi değil. |
| `fraud/results/qat_gate.json` | Eşik, dolandırıcılık sınıflandırıcısının operasyonel karar eşiği; INT8 aktivasyon ölçekleri ayrıca max-abs kalibre ediliyor (`qat_gate.json:6,9-20,37-75`). | Bu dosya dil modeli belirsizliğini ya da tahmin güveninin kalibrasyonunu ölçmüyor. `fraud/` istenen üç kökün dışındadır. |
| `fraud/results/edge_bench_calib_sweep.json`, `..._seeds.json` | INT8 aktivasyon kalibrasyon örnek sayısı/seed değişince skor kayması ve AUC izleniyor (`edge_bench_calib_sweep.json:1-5,7-75`; `edge_bench_calib_seeds.json:1-48`). | “Calibration” burada nicemleme/aktivasyon ölçeği kalibrasyonu; LM'nin doğru cevap olasılığına dair kalibrasyon değil. |

### Bizdeki kapının tam tanımı

`hybridgate` için kural `H(p_cloud)>τ` ise `p=(1−λ)p_cloud+λp_index`, değilse CloudLM dağılımını aynen kullanmaktır; `τ` ve `λ` yalnız VAL'de seçilir, TEST tek değerlendirmedir (`hybridgate/gate.py:1-7,225-244,270-291`; `run_eval.py:331-379,430-450`). Eşik, önceden sabit evrensel bir “belirsizlik sınırı” değil: VAL PPL'sini en aza indiren ızgara noktasıdır; eşitlikte daha küçük `λ`, sonra küçük `τ` seçilir (`gate.py:54-58,270-291`).

İndeks, dış web/doküman araması değil; eğitim bölümünden kurulan, aynı BPE söz varlığında sonraki-token takipçi dağılımı olarak tanımlanmıştır (`hybridgate/README.md:17-20`; `gate.py:106-108`). Test/eval sırasında model logits entropisi her örnek için hesaplanıp varsa indeks skoru ile harmanlanır (`run_eval.py:95-109,112-149`). Bu yüzden mevcut uygulama “retrieval çağrısı yapmalı mıyım?” ikili kararı değil, yerel dil-modeli ve yerel indeks dağılımı arasında **token-adımı harmanlama** kapısıdır (`run_eval.py:152-188`).

**Depoda ölçüldü:** R11d ve split düzeltmeli R11e iki ayrı seed'de test PPL iyileşmesi rapor ediyor: s42 pure 84.39 → tam-train kapılı 68.03; s43 pure 85.03 → 67.98; her ikisinde seçilen `τ=1.5, λ=0.3` (`RESEARCH.md:22,24`; ham sonuçlar `logs/run_hybridgate_gated_full.log:94`, `logs/run_hybridgate_gated_full_s43split43.log:94`). Bunlar test PPL sonuçlarıdır, entropy calibration sonucu değildir. İlk s43 değerlendirmesi split tohumu uyuşmazlığı nedeniyle geçersiz sayılmış; yalnız düzeltilmiş s43 raporu kıyasa alınmalıdır (`RESEARCH.md:22`).

**Ölçüm künyesi (CloudLM, iki seed):** Girdi 10 BPE-token bağlamı, embedding/model genişliği 256; gizli yapı Transformer 4 katman × 256, bulut temsili 64 boyut ve bulut gizli genişliği 512; çıkış 20.000 vocab logiti (`hybridgate/common.py:31-36`; `logs/run_hybridgate_gated_full.log:4-5`; `logs/run_hybridgate_gated_full_s43split43.log:4-5`; mimari tanımı `cloudlm/model.py:216-255`). Toplam parametre: **DOĞRULANMADI** (bu araştırmada sayılmadı; kaynaklarda doğrudan toplam verilmemiş). Kol: **N/A** — ölçüm geri yayılımla eğitilmiş CloudLM+memory dil-modelidir, FS grup 1 / FSG grup 3 QUANN ölçümü değildir; bütçe B: **N/A** — FS/FSG ileri-geçiş bütçesi bu LM test-PPL kıyasında uygulanmıyor.

**Literatürde var / bizde ölçülmedi:** Entropi/eşik ilişkisi literatürde yaygın; bizim sistemde entropinin doğruluk veya “retrieval faydası”nı ne kadar iyi sıraladığına dair ayrıştırılmış bir ölçüm bu taramada bulunmadı. Burada yeni deney yapılmadı.

## 2. Adaptif retrieval literatürü

| Çalışma | Sinyal ve karar/eşik | Başarısızlık sınırı / bizimle ilişkisi |
|---|---|---|
| **FLARE** — [Jiang et al., 2023, arXiv:2305.06983](https://arxiv.org/abs/2305.06983), §§3.2, 6 | Geçici gelecek cümleyi üretir; cümlede herhangi bir token olasılığı `θ` altındaysa retrieval edip cümleyi yeniden üretir. `θ` dev setinde ayarlanır; `θ=0` retrieval yok, `θ=1` her cümlede retrieval (paper §3.2). | Yüksek eminlikle yanlış taslak, yanlış arama sorgusu üretebilir; düşük güvenli token'ları maskeleme bunun için önerilir (§3.2.2). Fazla retrieval StrategyQA'da performansı düşürebilir, 2Wiki'de kazanç bir noktadan sonra plato yapar (paper §6, Fig. 5). Bizimle ortak taraf confidence-trigger; farkı gelecek cümle/harici belge retrieval'ı ve yeniden üretim, bizde yerel indeksle token dağılımı harmanı. |
| **Self-RAG** — [Asai et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/25f7be9694d7b32d5cc670927b8091e1-Paper-Conference.pdf), §§3, 4, App. A.4 | Retrieval gerekliliğini modelin öğrendiği `Retrieve=Yes/No` yansıtma tokenlarıyla belirtir; seçmeli modda `P(Yes)/(P(Yes)+P(No))>δ` ise retrieval. Çoğu görevde `δ=0.2`, alıntı zorunlu ALCE'de `δ=0` (paper §4). **Entropi eşiği değil.** | Ek eğitim/special token gerekir; retrieval sıklığı ile kalite dengesi göreve bağlıdır. Paper'da retrieval azaltılınca PubHealth daha az, PopQA daha çok performans kaybeder (Fig. 3c). Yansıtma faydalıdır ama çıktı hâlâ kanıtla tam desteklenmeyebilir (paper limitations). |
| **Adaptive-RAG** — [Jeong et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.389/), §§1–3 | Soru karmaşıklığı sınıflandırıcısı, retrieval yok / tek adım / çok adım stratejilerinden birini seçer; daha küçük bir LM, otomatik üretilmiş etiketlerle eğitilir (abstract, paper §§3–4). **Logit entropisi/uncertainty kapısı değil.** | Güçlü yanı farklı karmaşıklıklara göre işlem bütçesini ayarlamak; zayıf noktası sınıflandırıcı ve üretilmiş karmaşıklık etiketlerine bağımlılık. Makalenin motivasyonu, tek tip basit yaklaşımın karmaşık çok-adımlı soruları kaçırması ve karmaşık yaklaşımın basit sorularda fazla maliyetli olması (abstract, §1). |
| **DRAGIN / RIND** — [Su et al., ACL 2024, arXiv:2403.10081](https://arxiv.org/abs/2403.10081), §3.1 | Her üretilen token için tahmin entropisi × sonraki bağlamdaki attention etkisi × anlamsal-token göstergesi hesaplanır; skor `θ` üstündeyse retrieval. Yani saf entropi eşiği değil, entropi-kapılı birden çok sinyalli karar. | Eşiği hâlâ önceden belirlenmiş bir eşiktir; makale HotpotQA'da eşik taraması raporlar (§§3.1, 5). Gereksiz retrieval gürültü ve çıkarım maliyeti getirir (§1). Bizim kapıyla aynı token-zamanlı uncertainty hattına yakındır; DRAGIN ek olarak attention ve semantik seçicilikle sorguyu tüm bağlamdan kurar. |
| **ETC** — [Li et al., AAAI 2026, arXiv:2511.09980](https://arxiv.org/abs/2511.09980), §§2–3 | Token entropisinin birinci/ikinci farklarını ve yumuşatmayı izler; `|smoothed Δ²H| ≥ α` olduğunda retrieval. `α` validation setinde ayarlanır (paper §3.2). | Makale, tek-token güven eşiklerinin yanlış yola sapıldıktan sonra geç tetiklenebildiğini savunur; 100 elle işaretlenmiş örneğin yaklaşık üçte birinde gecikme bildirilir (§2.2). Bizim statik `H>τ` eşiğinden farklı olarak entropi **değişim hızını** kullanır; kavramsal olarak yine entropi-temelli adaptive retrieval'dir. |
| **TARG** — [Wang et al., arXiv:2511.09803](https://arxiv.org/abs/2511.09803), §§3–4, 7 | Kısa, retrieval'sız taslağın ortalama token entropisi / top-1-top-2 logit farkı / küçük-örnekli taslak uyuşmazlığı hesaplanır; skor `τ` üstündeyse bir kez retrieval. `τ`, dev kümesinde istenen retrieval bütçesine göre quantile veya kaliteye göre seçilir (paper §3.3). | En yakın karşı örnek: training-free entropy-threshold retrieval ve bütçe ayarlı eşik zaten açıkça var. Paper, güçlü instruction-tuned modellerde entropy aralığının sıkışıp ayırt ediciliğini kaybedebileceğini; model/prompt/domain değişince eşik kayabileceğini ve OOD'de emin yanlışların retrieval'ı bastırabileceğini bildiriyor (§§1, 5, 7). TARG tek-shot retrieval kararıdır; bizim kapı her sonraki token'da yerel dağılım karıştırır. |

## 3. Konumlandırma — neyi iddia edebiliriz?

1. **“Entropi eşiğiyle retrieval yeni” denemez.** FLARE ve DRAGIN'den TARG/ETC'ye uzanan literatür, token confidence/entropy ile retrieval zamanlama veya başlatmayı inceliyor. Özellikle TARG, training-free entropi kapısını hesap bütçeli retrieval için doğrudan kullanıyor (kaynaklar yukarıda).
2. **Ayrışma sinyalde değil, uygulama noktasında.** `hybridgate`, yerel LM'nin her-token tahmin dağılımını yerel eğitim-indeksi dağılımıyla karıştırıyor; TARG gibi sadece “doküman ara / arama” anahtarı değil. Bu sistem farkı, henüz yöntemsel öncelik/özgünlük kanıtı değildir (`hybridgate/gate.py:225-244`; `run_eval.py:152-188`).
3. **Yerel/hesap-bütçeli LM iddiası ayrı ve şu an sınırlı.** Self-RAG ve TARG'nin raporlanan temel modelleri sırasıyla 7B/13B ve Qwen2.5-7B/Llama-3.1-8B'dir (ilgili paper abstract/§4). Bu, küçük yerel CloudLM'nin daha düşük maliyetli olduğunu göstermez. Bizdeki test-PPL kazanımları mevcut model+indeks düzeninin kalite sinyalidir; gecikme, enerji, bellek, işlem bütçesi veya aynı kaynakla karşılaştırma ölçümü bu araştırmada yapılmadı (`RESEARCH.md:22,24`; `hybridgate/run_eval.py:414-458`).
4. **Belirsizlik iddiası için açık boşluk:** aynı örneklerde entropi ile CloudLM doğruluğu/kayıp ve “indeks karışımı saf modele yaradı mı?” ilişkisini ölçen ayrıştırılmış analiz yok. Dolayısıyla “yüksek entropi, retrieval'ın yararlı olacağını gösterir” şu an tasarım varsayımıdır; test PPL farkı bu açıklamayı tek başına doğrulamaz (`hybridgate/README.md:3-8`; `run_eval.py:337-359,447-450`; `RESEARCH.md:22,24`).

**Literatürde var:** entropy/uncertainty-gated retrieval, dynamic token-level retrieval, threshold tuning ve retrieval-cost/quality trade-off.

**Depoda ölçüldü:** CloudLM–indeks harmanının iki seed'de test PPL iyileştirmesi; entropy dağılım özeti ve validation seçimi.

**Henüz gösterilmedi:** eşik değerinin başka model/domain/seed'e taşınabilirliği, entropy'nin yararlı retrieval'ı kalibre etmesi ve yerel çıkarım bütçesi kazanımı.

## Kaynaklar

- Repo: [`hybridgate/gate.py`](../../hybridgate/gate.py), [`hybridgate/run_eval.py`](../../hybridgate/run_eval.py), [`hybridgate/README.md`](../../hybridgate/README.md), [`RESEARCH.md`](../../RESEARCH.md), [`fraud/results/qat_gate.json`](../../fraud/results/qat_gate.json), [`fraud/results/edge_bench_calib_sweep.json`](../../fraud/results/edge_bench_calib_sweep.json), [`fraud/results/edge_bench_calib_seeds.json`](../../fraud/results/edge_bench_calib_seeds.json).
- FLARE: https://arxiv.org/abs/2305.06983
- Self-RAG: https://proceedings.iclr.cc/paper_files/paper/2024/file/25f7be9694d7b32d5cc670927b8091e1-Paper-Conference.pdf
- Adaptive-RAG: https://aclanthology.org/2024.naacl-long.389/
- DRAGIN: https://arxiv.org/abs/2403.10081
- ETC: https://arxiv.org/abs/2511.09980
- TARG: https://arxiv.org/abs/2511.09803

## Sade Anlatım

Yerel dil modelimizin emin olmadığı anlarda kendi küçük kelime diziniyle yardım alıp alamadığını araştırdık. Beklentimiz, bu yardımın yalnız model kararsız kaldığında devreye girerek tahminleri iyileştirmesiydi. Depoda bu kapı ve iki ayrı eğitim tohumu üzerinde daha düşük test hatası görülmüş; bu, yöntemin işe yarayabileceğini gösteriyor ama modelin ne zaman gerçekten yanıldığını bildiğini kanıtlamıyor. Başka araştırmacılar da eminlik veya kelime olasılığı düşükken arama yapıyor; bu yüzden yenilik iddiamız “entropi kullanmak” olamaz. Bizim farklı noktamız, dışarıdan belge aramak yerine yerel kelime dizinini model tahminiyle adım adım karıştırmak. Bu yolun bedeli, ek dizin işlemi ve henüz ölçülmemiş çalışma maliyeti; faydası ise arama yardımını her durumda eklemek zorunda olmamak. Sıradaki araştırma sorusu, bu eminlik ölçüsünün hangi örneklerde gerçekten yararlı olduğunu ve aynı işin yerel kaynak maliyetini düşürüp düşürmediğini ayırarak ölçmektir.
