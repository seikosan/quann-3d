# v2.2 Yazım Hazırlık Paketi (2026-12-15)

> **DURUM (16 Ara): YAZIM TAMAMLANDI.** C1–C5 uygulandı; D1 çözüldü (resmî
> makbuz: PCT/TR2026/051780, **09 Ara 2026** — §0'daki "13 Ara" anlatısı
> makbuzla çelişiyor → makbuz esas); D2=(c) 16×/~1.770× açık türetimli;
> D3=claim 7 korundu (OTDP notu vekilde); D4=claim 31 sona eklendi.
> Kanıt: `docs/patent/DOSYALAMA_KAYDI.md`; değişiklik listesi:
> `patentson/v2/DUZELTME_NOTU_v2_2.md`. Kalan: tester doğrulama turu
> (`DOGRULAMA_RAPORU_v2.2.md`) + vekil gönderimi.

> Amaç: `patentson/v2/patent_v2.md` (v2.1) → **v2.2** yazımına hazır olmak.
> Bu belge yazım YAPMAZ; düzeltme listesi + karar noktal + build/doğrulama hattı.
> Kaynak hüküm: `docs/patent/V2_1_PATENT_DEGERLENDIRME.md` (2026-12-13, tester
> 16✓/2✗ kapalı) + `patentson/v2/NOTLAR.md` + canlı dosya kontrolleri (15 Ara).

## 0. Mevcut durum (doğrulandı, 15 Ara 22:40)

- **v2.1 paketi donmuş:** `patentson/v2/patent_v2.md` 893 satır, 30 claim;
  PDF 29 sayfa (`patent_v2.pdf`, 5 Ara); son içerik commit'i `91defc2` (5 Ara),
  sonrası yalnız doğrulama commit'leri (`e0a5eff`).
- **v1 dosalandı: 2026-12-09** (resmî ePCT makbuzu; V2_1 notundaki "13 Ara"
  çelişkili → **makbuz esas**, sebep doğrulanmadı). Başvuru no:
  **PCT/TR2026/051780** → D1 ÇÖZÜLDÜ; kanıt: `docs/patent/DOSYALAMA_KAYDI.md`.
- **v2.1 henüz vekile gönderilmedi** (`vekil_yanit_taslak.md` gönderim bekliyor;
  V2_1 değerlendirme: "vekile gönderim öncesi son turu") → **vekite gidecek
  sürüm v2.2 olacak**, v2.1 değil. Düzeltmeler yazımdan ÖNCE değil, yazımda
  uygulanacak.
- Prototype sayıları ([0284]–[0289]) 5 Ara'dan beri değişmedi
  (`prototype_v2/results/` son mtime 6 Ara smoke) → v2.2'de güncellenmez.
- Kapsam kararı: 5 Ara sonrası yeni ölçümler (R12 significance, headroom,
  fraud deploy_v2, edge latency) **v2.2 malzemesi DEĞİL** — retrieval ekseni
  "DİZME" (ENTROPI değerlendirmesi), fraud LOO zaten v2.1 ailesinde claim'li
  (FRAUD değerlendirmesi ADIM 0). v2.2 = **yalnız düzeltme sürümü**.

## 1. Zorunlu düzeltmeler (bloomer — V2_1 değerlendirme §5)

| # | Nerede | Şu an | Yapılacak | Engel? |
|---|--------|-------|-----------|--------|
| C1 | `patent_v2.md:3` | "(v2.0)" | "(v2.2)" | mekanik |
| C2 | `patent_v2.md:10` [0001] | "to be filed concurrently herewith" | v1 13 Ara 2026'da dosalandı → gerçek başvuru no + tarih ("filed on … assigned application no. …") | **D1** |
| C3 | `patent_v2.md:98` [0039] + `:893` abstract | "approximately 100×" — hiçbir türetmeye uymuyor | açık türetmeli sayı(lar) — bkz. D2 + EK-A | **D2** |
| C4 | claim 7 `patent_v2.md:791` ↔ v1 claim 14 (`patentson/v1/patent_v1.md:372`) | aynı mekanizma (gradyansız aday-kabul/geri-alma), hedef farklı (attractor vs nokta konumu) | OTDP/çift-patent: koru + terminal disclaimer İLE daralt/sil | **D3** (vekil) |
| C5 | `NOTLAR.md:42` + `README.md:40` | "4 bağımsız" başlığı altında 5 claim listeli (7 dahil) | claim 7 BAĞIMLI → "4 bağımsız (1, 16, 21, 25)" + 7'yi bağımlı listesine taşı (V2_1 değerlendirme §2 "belge hatası") | mekanik |

## 2. Karar noktaları (yazım bunları bekler)

- **D1 — v1 başvuru no + tarih** ([0001] için). Repoda yok; vekilden/makbuzdan
  gelecek. C2 ancak bu gelince tam kapanır. Alternatif: kullanıcı "şimdilik
  eş zamanlı ifadesi kalsın" derse C2 ertelenir (önerilmez — v1 dosalandı,
  ifade artık yanlış).
- **D2 — "100×" yerine ne yazılacak?** (matematik EK-A'da)
  - (a) düz mağaza taban: **~16×** (muhafazakâr, [0221]'deki K=V store ile tutarlı)
  - (b) hiyerarşik (claim 16 embodiment'ı): **~1.700×** — varsayım açık yazılmalı
  - (c) öneri: **her ikisi türetimiyle** — "16× (flat store) … ~1.700×
    (hierarchical store, C+V/C attractor erişimi)". Ölçülen prototip başlığı
    7.8× (`[0286]`, parametre) farklı metrik — karıştırılmamalı.
- **D3 — claim 7 kaderi** (vekil kararı): v1 dosalandığı için OTDP riski gerçek.
  (a) koru + terminal disclaimer kabul et (disclaimer iki başvurunun süresini/
  icrasını bağlar — V2_1 değerlendirme §5.4), (b) claim 7'yi sil/daralt
  (QUANN gradyansız bölüm [0175]–[0178], [0252]–[0258] spec'te kalır, yalnız
  claim kaybı). Öneri: vekile sor; QUANN ayrımcı özellik olduğu için (a) eğilimli.
- **D4 — claim 1'e sistem karşılığı eklenesi mi?** (V2_1 değerlendirme §2
  önerisi). Evet ise: **claim 31 olarak SONA** ekle (araya sıkıştırmak 1–30
  numaralarını + "of claim N" çapraz atıflarını kaydırır). Cihaz üreticisine
  karşı kapsam kazancı.

## 3. Yazım iş listesi (D1–D3 cevabından sonra, mekanik sıra)

1. `patent_v2.md` üzerinde C1–C4 (D4 onaylandıysa claim 31 ekle).
2. `NOTLAR.md` + `README.md`: C5 düzeltmesi + "v2.1 → v2.2" bölümü.
3. Yeni `DUZELTME_NOTU_v2_2.md` (v2.0→v2.1 deseni gibi: ne değişti, neden).
4. Build: `/opt/homebrew/bin/python3 patentson/v2/build_pdf.py`
   (bağımlılık doğrulandı: python-docx `/opt/homebrew/bin/python3`'te VAR,
   `soffice` `/opt/homebrew/bin`'de VAR; base `python3`'te docx YOK).
   Figürler değişmiyor → `draw_figures.py`/contact sheet gerekmez.
5. Zip'i yenile (`Quann_CloudLM_Patent_Basvurulari_v1_v2.zip` deseni).
6. Doğrulama: tester subagent turu → `DOGRULAMA_RAPORU_v2.2.md`
   (örüntü: `DOGRULAMA_RAPORU_v2.1.md`, 18 iddia; her sayı file:line).
7. Kapı: `bash scripts/check_docs_lines.sh` (patentson/** muaf ama koş) +
   açık `git add` ile commit (asla `-A`; paralel oturum kuralı).
8. Vekile gönderim: güncel `vekil_yanit_taslak.md` + v2.2 paketi + yeni
   prior-art seti (bkz. §4).

## 4. Vekile eşlik edecek paket (yazımdan bağımsız, hazır)

- **Yeni prior-art (V2_1 değerlendirme §4, 13 Ara):** PRISM (arXiv:2607.00510),
  Proto-LM (2023.findings-emnlp.261), ProtoPNet (1806.10574), Modern Hopfield
  (2008.02217). En yakın patent tarafı değişmedi: US10755188B2 (NxGen) +
  AtomBeam attractor-laten ailesi.
- **Yapılmamış iş (vekilin):** EPO/PCT/USPTO tam metin taraması
  (`patentson/LITERATUR_TARAMASI.md:14-16`); §102/103 değerlendirmesi vekilindir.

## 5. Yayın kapısı (hâtırlatma — V2_1 değerlendirme §6)

`docs/paper_draft.md` (473 satır, §6.9 significance dahil) **v2.2 dosalanana
kadar yayımlanmaz** — EPO'da fiilen grace period yok; ABD'de yalnız kendi
ifşasına 1 yıl istisna. Paper hazır ama kapalı kalacak.

## EK-A — "100×" matematiği (D2 için, V=50,000 / d_model=256 / D=16)

| Yol | Çıkarım-zamanı iş (MAC/token) | Oran |
|-----|-------------------------------|------|
| Standart head (d→V) | 50,000 × 256 = 12.8M | 1× |
| Düz attractor store (K=V) | 50,000 × 16 = 800K (+N·D ihmal) | **~16×** |
| Hiyerarşik (C=256 küme + V/C≈195 kelime) | (256+195) × 16 ≈ 7.2K | **~1.700×** |
| Ölçülen prototip (V=20,002, d=128) | 330,352 vs 2,580,258 param | 7.8× (farklı metrik: param) |

"~100×" üçüne de uymuyor → formülsüz sayı, V2_1 değerlendirme §3 notu:
"ya ~16×'e çekilmeli ya da hiyerarşik varsayım açık yazılmalı".

## EK-B — Doğrulanan ortam notları (15 Ara)

- `python-docx` yalnız `/opt/homebrew/bin/python3`'te kurulu (base python3'te yok).
- `soffice` → `/opt/homebrew/bin/soffice` (LibreOffice headless PDF için hazır).
- `patentson/**` doküman bütçesinden muaf (AGENTS.md §3.7) — yine de kısa tutuldu.