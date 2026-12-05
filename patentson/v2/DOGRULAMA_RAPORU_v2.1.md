# Doğrulama Raporu — Patent v2.1 (bağımsız doğrulayıcı turu)

Künye: id: dogrulama-raporu-v2.1 · konu: [patent, v2.1, dogrulama] · durum: kapatıldı ·
sahiplik: tester-agent · güncellendi: 2026-12-05 · kaynak: tester subagent transcript'i
(sesion `ses_dbcd8637dffeBB6ivPECMn9PN2`, denenen HEAD `91defc2`).

## Sonuç

18 iddia denetlendi: **16 ✓ · 2 ✗ · 0 kanıtsız**. Her iki ✗ aynı gün kapatıldı
(commit `d6ef646`; doğrulayıcı commit'i değil, düzeltmeyi yazan commit).

## Maddeler

1. ✓ Yer tutucu yok: `grep "XXXXXXX\|[DATE]"` patent_v2.md → eşleşme yok (exit 1);
   [0001] `patent_v2.md:10` eş zamanlı başvuru ifadesi; [0002] `:12` öncelik-beyanı.
2. ✓ QUANN ana yöntemi türevsiz aday-kabul: `patent_v2.md:388-394` ([0175]-[0178]),
   `:552-568` ([0252]-[0258]); `sign(∂L/∂A_k)` yalnız `:394`'te "not a gradient-free
   method" alternatifi etiketiyle.
3. ✓ (notlu) Claim 7 `patent_v2.md:791`: "gradient-free … forward computation only …
   restores a preceding value" birebir; sign formülü/gradyan-hesaplama iddiası yok.
   Not: "gradient kelimesi yok" denemez — "gradient-free" ifadeleri meşru.
4. ✓ FIG. 8 betiği `draw_figures.py:328+`: "no gradients computed", "candidate → accept /
   roll back"; `grep sign` → sıfır eşleşme.
5. ✓ [0224] `patent_v2.md:492`: max_dist tanımı + "does not produce a probability
   distribution" + [0228] word-head "removed at inference (claim 20)" cümlesi.
6. ✓ Tablo `patent_v2.md:691`: "Point head: 256 × 16 = 4K" (512×16 değil); [0281] `:685`
   "illustrative … not measurements".
7. ✓ [0286] muhasebe `patent_v2.md:728`: 5,570,706 − 2,580,258 + 324,128 = 3,314,576 vs
   5,545,506 (~%40) — aritmetik doğrulayıcı tarafından yeniden hesaplandı ✓.
8. ✓ [0286] lookup yorumu `patent_v2.md:729` ↔ `lm_lookup_diag.json`: 196,245 pozisyon /
   709 distinct / top fraction 0.14022777 → %14,0 — birebir.
9. ✓ `prototype_v2/results/lm_lookup_diag.json:5-13`: n_positions=196245,
   n_distinct_emitted=709, vocab_size=20002, lookup_top1≈0.00866, top≈0.1402.
10. ✓ Eski küçük-örneklem yorum cümleleri metinde yok: `grep "151 distinct|3,024|1.1%"`
    → exit 1.
11. ✓ Kod↔metin eşleşmesi: `quann_cloud/src/qcloud_quann.py:200-234` (aday clamp, tek
    forward loss, ε-eşiği accept/shrink, reject/rollback/reverse/bisect/grow, nötrde random
    reverse) ↔ [0254]-[0255] `patent_v2.md:556-562`.
12. ✓ V1 uyumu: `patent_v1.md` attractor/evolution/converge/confidence = 0; [0041] `:105`,
    claim 14 `:372` "without calculating gradients … acceptance … restored" — v2.1 ile aynı
    mekanizma.
13. ✓ `Prototype_Validation_Kayitlari/` = 19 dosya (15 JSON + 2 log + 1 diag txt + rehber);
    rehberdeki JSON adları `prototype_v2/results/` ile birebir, eksik yok.
14. ✓ Zip: 52 dosya; v2/patent_v2.pdf 303,780 B; contact sheet 3730×3104, FIG_1..FIG_10
    (`make_contact_sheet.py:19`), disk kopyasıyla `cmp` aynı.
15. ✓ `patent_v2.pdf` = 29 sayfa (`mdls`); `patent_v2.md` = 893 satır.
16. ✗→kapandı: `check_docs_lines.sh` FAIL (DEVIR.md 207 > 200) → eski prototype_v2 girdisi
    sıkıştırıldı, 200 satır, kapı OK (commit `d6ef646`).
17. ✓ Git: deneme anında HEAD `91defc2`; `patent-cikti/*`, `aml/src/e2_explain.py`,
    `tabarena-bench/` dışında working tree temiz.
18. ✗→kapandı (premis düzeltmesi): "15 JSON" ifadesi OKUMA_REHBERI.md'de değil
    `patentson/v2/README.md:19` ve `DUZELTME_NOTU_vekil_geribildirimu.md:60`'da; rehber↔results
    uyumluydu ama README'deki "2 tanı" çift sayım yapıyordu → "15 JSON + 2 log + 1 tanı txt +
    rehber = 19 dosya" olarak düzeltildi (commit `d6ef646`).

## Kalan notlar

- Madde 3 nüansı: claim 7'de "gradient" kelimesi yalnızca istenen biçimiyle geçiyor
  ("gradient-free", "without computing gradients") — gradyan-hesaplama yöntemi iddiası yok.
- Bu rapor doğrulayıcı transcript'inden distile edildi; ham denetim komutları tester
  oturumunda koştu. Şüphede kalan her madde için ilgili dosya:satır yeniden okunabilir.
