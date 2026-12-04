# patentson — Quann CloudLM Patent Paketleri

İki ayrı patent başvurusu, birbirine cross-reference ile bağlı:

| Paket | İcat | Durum |
|---|---|---|
| `v1/` | Statik nokta bulutu → simetrik küme temsili → reader (CloudLM) | Otoriter: vekilin PDF'i (`v1/patent_v1_original.pdf`) |
| `v2/` | Nokta bulutu evrimi + attractor (Geometric Convergence) | Başvuru-yeşili final (`v2/patent_v2.pdf`) |

## Neden iki ayrı başvuru?

- v1 metninde v2'nin anahtar kavramları sıfır: attractor=0, evolution=0,
  converge=0, out-of-distribution=0, confidence=0
  (`grep -oi` ile `v1/patent_v1.md` üzerinde sayıldı).
- v2'nin bağımsız claim 1'i evrim operatörü + attractor kararı gerektirir
  (`v2/patent_v2.md:744`); v1'in mekanizması (statik bulut → küme temsili)
  bu claim'i karşılamaz.
- Sonuç: v2, v1'i kapsamaz → iki ayrı, birbirine referans veren başvuru.
  v2'nin CROSS-REFERENCE bölümü v1'i "related application" olarak anar.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `v1/` | v1 paketi — detay için `v1/README.md` |
| `v2/` | v2 paketi — detay için `v2/README.md` |
| `vekil_mesaji.md` | Vekile yönlendirme mesajı |

## Sayfa / claim özeti

| | v1 | v2 |
|---|---|---|
| PDF (bu dizindeki) | 28 sayfa | 27 sayfa |
| Otoriter PDF | 35 sayfa (vekil) | — (bu dizindeki final) |
| Claim | 18 (bağımsız: 1, 16, 18) | 30 (bağımsız: 1, 16, 21, 25) |
| Şekil | 8 | 10 |
