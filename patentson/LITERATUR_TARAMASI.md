# LİTERATÜR / ÖN SANAT TARAMASI — v1 + v2 taslakları

**Tarih:** 2026-12-05 · **Yapan:** `patent-denetmen` agent'ı (OpenAlex API +
Google Patents ilk-ekran XHR) · **Çapraz-kontrol:** ana oturum (aşağıda işaretli)

## Yöntem ve KISITLAR (dürüstlük notu)

- Akademik tarama: OpenAlex API, kanıtlı DOI/arXiv numaraları.
- Patent taraması: Google Patents genel XHR ucu üzerinden **ilk ekran**
  (keyword sıralı, gürültülü). **EPO/PCT ve USPTO tam metin taraması
  YAPILMADI** (API anahtarı yapılandırılmamış).
- "Bulunamadı" ≠ "ön sanat yok". Bu rapor hukuki hüküm değildir;
  §102/103 (ABD) ve Art. 54/56 (EPO) değerlendirmesi vekilin işi.
- SerpApi anahtarı eklenirse tam metin patent araması tekrarlanabilir.

## Doğrulama durumu

| Kaynak | Durum |
|---|---|
| arXiv:1612.00593 PointNet | ✓ başlık birebir doğrulandı (arxiv.org/abs/1612.00593) |
| arXiv:1911.00172 kNN-LM (ICLR 2020) | ✓ başlık birebir doğrulandı |
| arXiv:1812.02765 Mahalanobis OOD | ✓ başlık birebir doğrulandı |
| arXiv:2011.03623 Feature Removal | ✓ başlık birebir doğrulandı |
| US10755188B2, US11004202B2 | **KANITSIZ** — Google Patents 503/403; bağımsız teyit edilemedi |
| NASA NTRS 19910023538 | KANITSIZ (agent da doğrulanmadı diye işaretledi) |

## Alan bazlı bulgular (A–G)

| Alan | Kaynak | Örtüşme | Gerekçe |
|---|---|---|---|
| A. Statik nokta bulutu sınıflandırma | PointNet ✓; PointNet++ arXiv:1706.02413; DGCNN doi:10.1145/3326362; US11004202B2 (KANITSIZ) | **YÜKSEK (v1 çekirdeği)** | v1'in "set-representation reader ile buluttan çıktı" çekirdeği aynı problem sınıfı; fark: pair-geometry girişi + aynı bulutta açıklama |
| B. Zamanlı/4D nokta bulutu | Point 4D Transformer doi:10.1109/cvpr46437.2021.01398; PSTNet arXiv:2205.13713; 4D ConvNets doi:10.1109/cvpr.2019.00319 | ORTA | Sensör dizisi işleme (tracking/segmentasyon) yaygın; "latenit temsilde T adımlı evrim + attractor kararı" farklı |
| C. Attractor dinamiği | CANN derlemesi doi:10.12688/f1000research.7387.1; Hopfield karar arXiv:1404.5417; US10755188B2 (KANITSIZ) | ORTA-YÜKSEK | Attractor-tabanlı karar ~40 yıllık; fark: hiyerarşik store (KMeans init) + argmin + evrim bileşimi |
| D. kNN-LM / head değişimi | kNN-LM ✓ arXiv:1911.00172; arXiv:2301.02828; NN-MT arXiv:2010.00710; Memorizing Transformers arXiv:2203.08913 | **YÜKSEK (claim 16/20)** | "Softmax'a mesafe-komşuluk ikamesi" 2019'dan beri; fark: softmax'ın TAMAMI kaldırılıyor + hiyerarşik C×V/C store + head'siz eğitim |
| E. Mesafe tabanlı OOD | Mahalanobis ✓ arXiv:1812.02765; Typicality arXiv:1906.02994; kNN-OOD doi:10.1109/icassp49357.2023.10094846; survey doi:10.1007/s11263-024-02117-4 | **YÜKSEK (kavramsal)** | d_min → OOD skoru klasik; fark: skoru üretenin evrilmiş bulutun centroid-varyansı olması |
| F. Gradyansız optimizasyon | CMA-ES arXiv:1604.00772; Evolutionary SGD arXiv:1810.06773; NoProp arXiv:2503.24322; ZOO doi:10.1145/3128572.3140448 | **YÜKSEK (claim 7 tek başına)** | Aday-kabul-geri-al + σ-adaptif = (1+1)-ES ailesi; kurtarır: ortak mini-batch + attractor-store'a uygulanma |
| G. Removal-tabanlı açıklama | Feature Removal ✓ arXiv:2011.03623 (Covert/Lundberg/Lee); perturbation survey doi:10.1016/j.patrec.2021.06.030 | **YÜKSEK (v1 açıklama + claim 9)** | "Kaldır + yeniden koş + Δçıktı" = removal ailesinin birebir tanımı; fark: T adımlı tam yeniden evrim + trajectory |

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
5. **US10755188B2** "attractor-assisted AI" (KANITSIZ; agent: Nxgen Partners,
   prio 2017-10-18) → patent-side en yakın aday; zaman serisi öngörüsü,
   nokta bulutu evrimi/hiyerarşik store/clarity yok deniyor.

## Boşluk analizi

Tekil öğelerin hiçbiri yeni değil. İlk-ekran taramasında
"paylaşılan operatörlü T-adımlı latenit-evrim + hiyerarşik attractor-store
argmin karar + yapısal güven + d_min OOD + head-replacement +
removal-açıklama" **bileşimini tek kaynakta birleştiren patent/makale
BULUNAMADI**. KSR-benzeri "aşina-birleştirme" riski gerçek; en güçlü kozlar:
(i) tek artifact'te aynı geometrik durumdan karar+güven+OOD+açıklama,
(ii) çıkarım-zamanı head kaldırma + ölçülmüş bellek/boyut etkisi (~%40),
(iii) QUANN'ın attractor-store'a uygulanması. Yenilik iddiası kombinasyon +
ölçülmüş teknik etki üzerinden kurulmalı, tekil öğeler üzerinden değil.

## Sonraki adımlar

- Vekilden tam ön-sanat araması talebi (USPTO/PCT/EPO tam metin,
  sınıflandırma kodlarıyla: G06N, G06K, G06F 17).
- SerpApi/BigQuery anahtarı eklenirse patent ilk-ekran taraması derinleştirilir.
- Bu rapor §102/103 hükmü içermez; nihai strateji vekil onayına bağlı.
