# LİTERATÜR / ÖN SANAT TARAMASI — v1 + v2 taslakları

**Tarih:** 2026-12-05 · **Yapan:** `patent-denetmen` agent'ı (OpenAlex API +
Google Patents ilk-ekran XHR + SerpApi google_patents 12 sorgu) ·
**Çapraz-kontrol:** ana oturum (aşağıda işaretli)

## Yöntem ve KISITLAR (dürüstlük notu)

- Akademik tarama: OpenAlex API, kanıtlı DOI/arXiv numaraları.
- Patent taraması 1. tur: Google Patents genel XHR ucu, **ilk ekran**
  (keyword sıralı, gürültülü).
- Patent taraması 2. tur (SerpApi, 2026-12-05): 12 sorgu × google_patents
  engine, sorgu başına ilk 20 sonuç; anahtar kullanıldı, loglanmadı.
- **EPO/PCT ve USPTO tam metin/CPC taraması YAPILMADI.**
- "Bulunamadı" ≠ "ön sanat yok". Bu rapor hukuki hüküm değildir;
  §102/103 (ABD) ve Art. 54/56 (EPO) değerlendirmesi vekilin işi.

## Doğrulama durumu

| Kaynak | Durum |
|---|---|
| arXiv:1612.00593 PointNet | ✓ başlık birebir doğrulandı (arxiv.org/abs/1612.00593) |
| arXiv:1911.00172 kNN-LM (ICLR 2020) | ✓ başlık birebir doğrulandı |
| arXiv:1812.02765 Mahalanobis OOD | ✓ başlık birebir doğrulandı |
| arXiv:2011.03623 Feature Removal | ✓ başlık birebir doğrulandı |
| US10755188B2 | ✓ doğrulandı (SerpApi + Google Patents doğrudan, 2 tur): "Unified nonlinear modeling approach for ML and AI (attractor assisted AI)", NxGen Partners IP LLC, buluşlu Solyman Ashrafi, prio 2017-10-18, veriliş 2020-08-25, aktif (bitiş tahmini 2038-12-28); aile devamı US11553843B2 + US12488266B2 |
| US11004202B2 | ✓ doğrulandı (SerpApi + Google Patents): "Systems and methods for semantic segmentation of 3D point clouds", Stanford, prio 2017-10-09, veriliş 2021-05-11; içerik 3D-FCNN + CRF — evrim/attractor/açıklama YOK |
| US20250118083A1 | ✓ doğrulandı (SerpApi spot-check, ana oturum): "Techniques for identification of out-of-distribution input data in neural networks" (Nvidia ailesi) |
| NASA NTRS 19910023538 | KANITSIZ (1. tur agent'ı da doğrulanmadı diye işaretledi; SerpApi turunda teyit edilmemedi) |

## Alan bazlı bulgular (A–G)

| Alan | Kaynak | Örtüşme | Gerekçe |
|---|---|---|---|
| A. Statik nokta bulutu sınıflandırma | PointNet ✓; PointNet++ arXiv:1706.02413; DGCNN doi:10.1145/3326362; US11004202B2 ✓ (Stanford, semantic segmentation) | **YÜKSEK (v1 çekirdeği)** | v1'in "set-representation reader ile buluttan çıktı" çekirdeği aynı problem sınıfı; fark: pair-geometry girişi + aynı bulutta açıklama |
| B. Zamanlı/4D nokta bulutu | Point 4D Transformer doi:10.1109/cvpr46437.2021.01398; PSTNet arXiv:2205.13713; 4D ConvNets doi:10.1109/cvpr.2019.00319 | ORTA | Sensör dizisi işleme (tracking/segmentasyon) yaygın; "latenit temsilde T adımlı evrim + attractor kararı" farklı |
| C. Attractor dinamiği | CANN derlemesi doi:10.12688/f1000research.7387.1; Hopfield karar arXiv:1404.5417; US10755188B2 ✓ (NxGen, prio 2017-10-18) | ORTA-YÜKSEK | Attractor-tabanlı karar ~40 yıllık; fark: hiyerarşik store (KMeans init) + argmin + evrim bileşimi |
| D. kNN-LM / head değişimi | kNN-LM ✓ arXiv:1911.00172; arXiv:2301.02828; NN-MT arXiv:2010.00710; Memorizing Transformers arXiv:2203.08913 | **YÜKSEK (claim 16/20)** | "Softmax'a mesafe-komşuluk ikamesi" 2019'dan beri; fark: softmax'ın TAMAMI kaldırılıyor + hiyerarşik C×V/C store + head'siz eğitim |
| E. Mesafe tabanlı OOD | Mahalanobis ✓ arXiv:1812.02765; Typicality arXiv:1906.02994; kNN-OOD doi:10.1109/icassp49357.2023.10094846; survey doi:10.1007/s11263-024-02117-4 | **YÜKSEK (kavramsal)** | d_min → OOD skoru klasik; fark: skoru üretenin evrilmiş bulutun centroid-varyansı olması |
| F. Gradyansız optimizasyon | CMA-ES arXiv:1604.00772; Evolutionary SGD arXiv:1810.06773; NoProp arXiv:2503.24322; ZOO doi:10.1145/3128572.3140448 | **YÜKSEK (claim 7 tek başına)** | Aday-kabul-geri-al + σ-adaptif = (1+1)-ES ailesi; kurtarır: ortak mini-batch + attractor-store'a uygulanma |
| G. Removal-tabanlı açıklama | Feature Removal ✓ arXiv:2011.03623 (Covert/Lundberg/Lee); perturbation survey doi:10.1016/j.patrec.2021.06.030 | **YÜKSEK (v1 açıklama + claim 9)** | "Kaldır + yeniden koş + Δçıktı" = removal ailesinin birebir tanımı; fark: T adımlı tam yeniden evrim + trajectory |
| H. OOD tespiti (patent, SerpApi turu) | US20250118083A1 ✓ + JP7725460B2 (Nvidia ailesi, prio ~2020) | ORTA (v2 öğe 4: d_min OOD) | Fark: skor eğitimle öğreniliyor, prototip-mesafe attractor değil; nokta bulutu evrimiyle bağı yok |
| I. Attractor-laten patent kümesi (SerpApi turu) | US12670330B2 / US12675638B2 / US12682176B2 / US12425044B2 (AtomBeam, 2025) | DÜŞÜK-ORTA | "Attractor basin" + hiyerarşik laten autoencoder + zamansal kodlama terimlerini yineliyor; amaç rendering/federasyon — evrim+karar+OOD bileşimi yok. Akış kümesi olarak izlenmeli |
| J. 3B ortam ayrıştırma + bellek (SerpApi turu) | US12263590B2 (Sanctuary Cognitive, 2020-10-01) | ORTA-DÜŞÜK (v2 öğe 1'e yakın) | 3B ortamda NN + uzamsal/zamansal bellek; attractor-store/head-değişimi yok |

## En tehlikeli 5 ön sanat

1. **PointNet** (arXiv:1612.00593 ✓, 2016) → v1 bağımsız claim. Savunma:
   pair-geometry encoder talebi + aynı bulutta point-removal açıklama.
2. **kNN-LM** (arXiv:1911.00172 ✓, 2019) → claim 16/20. Savunma: head'in
   çıkarımda tamamen kaldırılması + hiyerarşik store + ölçülmüş 7.8× küçülme
   (`prototype_v2/results/lm_head_params.json`; kNN-LM interpolasyon yapar,
   kaldırmaz).
3. **Mahalanobis OOD** (arXiv:1812.02765 ✓, 2018) → claim 18/21. Savunma:
   skorun karar mekanizmasından (evrilmiş centroid) türemesi, ek parametre yok.
4. **Feature Removal** (arXiv:2011.03623 ✓, 2020) → v1 açıklama + claim 9.
   Savunma: evrim-operatörlü TAM yeniden koşulum + trajectory çıkarımı.
5. **US10755188B2** ✓ "attractor assisted AI" (NxGen Partners IP, prio 2017-10-18,
   veriliş 2020-08-25; aile devamı US11553843B2 hâlâ canlı) → patent-side en yakın
   aday; zaman serisi öngörüsü, nokta bulutu evrimi/hiyerarşik store/clarity yok.
6. **US20250118083A1** ✓ (Nvidia OOD ailesi, SerpApi turu) → v2 öğe 4'e ORTA
   örtüşme; fark: öğrenmeli skor, prototip-mesafe değil.

## Boşluk analizi

Tekil öğelerin hiçbiri yeni değil. İlk-ekran taramalarında (Google Patents
XHR + SerpApi 12 sorgu, 2026-12-05)
"paylaşılan operatörlü T-adımlı latenit-evrim + hiyerarşik attractor-store
argmin karar + yapısal güven + d_min OOD + head-replacement +
removal-açıklama" **bileşimini tek kaynakta birleştiren patent/makale
BULUNAMADI**; en yakın tekil öğe patentleri (Nvidia OOD, NxGen attractor,
Sanctuary bellekli 3B parsing, AtomBeam attractor-laten kümesi) bileşenin
en fazla 1-2 parçasına dokunuyor. KSR-benzeri "aşina-birleştirme" riski
gerçek; en güçlü kozlar:
(i) tek artifact'te aynı geometrik durumdan karar+güven+OOD+açıklama,
(ii) çıkarım-zamanı head kaldırma + ölçülmüş bellek/boyut etkisi (~%40),
(iii) QUANN'ın attractor-store'a uygulanması. Yenilik iddiası kombinasyon +
ölçülmüş teknik etki üzerinden kurulmalı, tekil öğeler üzerinden değil.
Not: SerpApi google_patents anahtar-kelime sıralı ilk-ekran aramasıdır;
CPC sınıflandırmalı (G06N/G06V20) tam metin arama değildir — kombinasyon
iddiası bu yöntemle DESTEKLENİR, kanıtlanmaz.

## Sonraki adımlar

- Vekilden tam ön-sanat araması talebi (USPTO/PCT/EPO tam metin,
  sınıflandırma kodlarıyla: G06N, G06K, G06F 17).
- AtomBeam patent akışı (US12670330B2 vb., 2025) izleme listesine alındı.
- Bu rapor §102/103 hükmü içermez; nihai strateji vekil onayına bağlı.
