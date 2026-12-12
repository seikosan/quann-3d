# G1 bağımsız doğrulama

Tarih: 2026-12-12. Rol: quann-tester. Yalnız doğrulama; model/kod değişikliği yapılmadı.

## İddia denetim tablosu

| # | Durum | Ham kanıt ve değerlendirme |
|---|---|---|
| 1. VAL seçimi | ✓* | `results/gate_recalibration.json:438-451`: seçilen τ=4.323704719543457 nat, λ=0.3; VAL 67/256 EM, 128 arama. `run_recalibration.py:88-100,360-385` kuralı VAL adayları üzerinde seçiyor; TEST değerlendirmesi `:390-403` sonrasında geliyor. Nüans: A2 JSON bütünü `:332-337`'de yükleniyor, dolayısıyla TEST kayıtlarının baytları seçimden önce belleğe alınmış; fakat seçim/fit aşaması TEST metriği veya etiketi kullanmıyor (`selection.test_used_for_selection=false`, JSON `:439-452`). Bu onay VAL-only ölçüm içindir, literal olarak TEST dosyasına hiç erişilmediği iddiası değildir. |
| 2. Dondurulmuş TEST ve A2 | ✓ | G1 `test_frozen_policy`: 72/256 EM, 131 çağrı; `results/gate_recalibration.json:547-555`. Bağımsız yeniden koşum aynı değerleri verdi. Önceki A2 sabit eşik için `results/rag_gate_compare.json:27046-27053`: τ=5.850259780883789, 72/256 EM, 65 çağrı. G1 girdisindeki A2 özeti de 65/72 (`gate_recalibration.json:17-23`). |
| 3. Denetleyici TEST | ✓ | Yeniden koşumda AUROC=0.8011020531400965; seed 42, 2.000 stratified bootstrap tekrarında %95 aralık [0.7311197916666667, 0.864741847826087]. Operating point: 84/256 bayrak (%32.8125), 77/184 hata yakalama (%41.8478), zararlı flip=0. Ham kayıt: `results/gate_recalibration.json:461-469,547-555`; bootstrap uygulaması ve sabit seed: `run_recalibration.py:155-171`. Nokta tahmini ve aralık kayıtlı değerlerle birebir aynı. |
| 4. A3 maske bulgusu ve G1 flip | ✓; konfigürasyonları ayır | A3 kendi eşiğinde (τ=5.850259780883789, λ=0.3; `experiments/adaptive_retrieval_gate/results/energy_accounting.json:32-39,75-99`) per-question doğruluk vektörleri, yeniden çalıştırmada `always_retrieve` tabanına karşı kapılı kolda 3 farklı indeks verdi: 159, 193, 255; 73/256 doğru ve 65 çağrı. Bunu doğrulamak için `/opt/homebrew/bin/python3 -c` ile `run_energy_accounting.evaluate_arm` sarıldı; fonksiyonun `correctness_by_question` dizisi, kaynak kod onu `:265`'te JSON'dan çıkarmadan önce yakalandı. Ham stdout: `per_question_check gated n= 256 correct= 73 mask_diffs_vs_always= 3 indices= [159, 193, 255]`. Kaynak karşılaştırmayı aynı vektör üzerinde yapıyor (`run_energy_accounting.py:243-268`); geçici JSON `/Users/serkankose/.hermes/profiles/quann-tester/cache/scratch/a3-audit.json`. G1'de per-question gated ve no-retrieval doğruluk maskeleri arasında 0 fark; harmful flip=0 ve helpful flip=0, 72/256 doğru, 131 çağrı (`gate_recalibration.json:547-556`; yeniden koşumda aynı). Bunlar çelişmez: A3'nin “maske” karşılaştırması her-soruda-retrieval koluna, G1'in flip ölçüsü ise kendi CloudLM retrieval-yok tabanına göredir; eşikler de farklıdır. Ek not: A3'nin kendi koşusu 73/256 verirken `results/rag_gate_compare.json` aynı τ/λ ve 65 çağrıda 72/256 raporlar. İki script farklı retrieval yolları kullanıyor; bir-soru farkının nedeni bu denetimde kanıtlanmadı. A3 sayısı RAG karşılaştırması yerine geçirilmemeli. |
| 5. Özellik hijyeni | ✓ | `run_recalibration.py:39-52,103-135`: özellikler entropi, top-1 güveni/marjı, retrieval durumu, TF-IDF benzerlikleri ve iki dağılımın uyuşmasından türetiliyor; fonksiyonun gold/target argümanı yok. JSON `:453-474` listesinde `retrieval_continuation_matches`, `gold_token_id`, `exact_match`, `predicted_token_id` dışlanmış. Gold yalnız hedef hata etiketini üretmek/eğitmek ve değerlendirmek için kullanılıyor (`:383-385,454-458`), özellik matrisine girmiyor. |
| 6. CPU-only / R10 | ✓ (kod yolu); donanım telemetry'si yok | `run_recalibration.py:352-354` modeli `device="cpu"` ile yüklüyor ve parametre cihazlarını CPU olarak doğruluyor; JSON `:2-11` `mode=cpu_inference_only`, `device=cpu`, eğitim yok. Kaynakta MPS seçimi/kullanımı yok; tek CUDA satırı `torch.cuda.is_available()` sorgusu (`:328-330`). `ps -p 17119 -o pid=,comm=,etime=` hem başlamadan hem son kontrolte PID 17119'u gösterdi. Scriptin MPS'e yönelmediği kod ve çıktı ile doğrulandı; süreç düzeyinde MPS etkinlik telemetrisi alınmadığından makine genelinde MPS etkinliği iddiası kurulmuyor. |

## Yeniden üretim ve ham çıktılar

Komut (çıktılar kaynak sonuçları ezmemek için profil scratch alanına yazıldı):

```text
/opt/homebrew/bin/python3 experiments/gate_recalibration/run_recalibration.py --output /Users/serkankose/.hermes/profiles/quann-tester/cache/scratch/g1-rerun.json --report /Users/serkankose/.hermes/profiles/quann-tester/cache/scratch/g1-rerun-report.md
```

Ham stdout:

```text
result_json=/Users/serkankose/.hermes/profiles/quann-tester/cache/scratch/g1-rerun.json
report=/Users/serkankose/.hermes/profiles/quann-tester/cache/scratch/g1-rerun-report.md
selection_rule=maximize VAL exact-match; ties minimize retrieval calls, then lambda, then maximize tau
selected_validation_config={"lambda": 0.3, "tau_nats": 4.323704719543457, "tau_origins": ["expanded_q0.5", "A2_medium_q0.5"]}
test_frozen_policy={"exact_match_count": 72, "flip_baseline_correct_to_gated_wrong_count": 0, "no_retrieval_exact_match_count": 72, "question_count": 256, "retrieval_calls": 131}
detector_test={"auroc": 0.8011020531400965, "auroc_bootstrap_95_percentile_interval": [0.7311197916666667, 0.864741847826087], "bootstrap_method": "class-stratified percentile bootstrap, fixed seed 42", "bootstrap_replicates": 2000, "operating_point": {"error_count": 184, "error_recall": 0.41847826086956524, "errors_caught": 77, "flag_rate": 0.328125, "flagged_count": 84, "precision": 0.9166666666666666}, "operating_point_threshold": 0.8158546813802625, "test_used_for_fit_or_threshold_selection": false}
```

Stored result and rerun compared in Python: `selection`, `test_frozen_policy`, and `detector_test` are each equal (`True`). Focus tests: `/opt/homebrew/bin/python3 -m pytest -q experiments/gate_recalibration/test_recalibration.py` → `4 passed in 1.27s`. Full suite: `/opt/homebrew/bin/python3 -m pytest -q` → `215 passed, 2 skipped, 44 warnings in 122.77s (0:02:02)`. Docs gate: `bash scripts/check_docs_lines.sh` → `OK: tüm *.md ≤ 200 satır`.

## Mimari künyesi

Giriş 10 BPE token; gizli katmanlar Transformer 4×256 + CloudLM cloud=64, hidden=512; çıkış 20.000 token; toplam parametre 22.341.697. Kol: FS grup 1 / FSG grup 3 uygulanmıyor (CloudLM çıkarımı); bütçe B=N/A. Eğitim yapılmadı, model değişmedi (`REPORT.md:24-25`, ham JSON `results/gate_recalibration.json:31-38`).

## Hüküm

**ONAY.** Yeniden kalibrasyon ve denetleyici sayıları mevcut G1 JSON'u ile birebir yeniden üretildi; odak testler, tam takım ve docs kapısı geçti. A3'nin farklı retrieval yolundaki 73/256 ve RAG karşılaştırmasındaki 72/256 farkı çözülmedi; bu fark G1 yeniden koşumunu değiştirmiyor ve iki rapor aynı sayıymış gibi birleştirilmemeli.

## Sade Anlatım

Bir önceki ayar seçimini ve yeni yardımcı denetleyiciyi, test sorularına yeniden bakarak kontrol ettik. Beklediğimiz, aynı sabit ayarın ve yardımcı denetleyici ölçülerinin aynı çıkmasıydı; tekrar koşusu bunu aynen verdi. Ayrıca yanlış cevapları işaretleme oranını ve A3'teki cevap-maskesi farkını ayrı karşılaştırma tabanlarıyla kontrol ettik; böylece farklı deneyleri tek ölçüm gibi göstermedik. Modeli eğitmedik veya değiştirmedik; yalnız CPU'da ölçtük. Küçük soru grubu ve A3/RAG arasındaki açıklanamamış bir doğru cevap farkı, daha geniş kullanım hakkında kesin hüküm vermemizi engelliyor. Sıradaki adım, A3 ve RAG retrieval uygulamalarındaki bir-soru farkının kaynağını ayrı bir denetimde belirlemek.