"""indexscale — indeks ölçekleme eğrisi kolu (②).

Kapalı indexlm kolunun faz2-v2 (top_r=8) mekanizmasını TAZE kodla yeniden
kurar; tek değişken indeks corpus boyutudur (50K → 200K → 1.2M eğitim
cümlesi). CPU-only; `_archive/`'den import YOK, mekanizma adapte edildi.
Ayrıntı: indexscale/README.md
"""
