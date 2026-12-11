#!/usr/bin/env python3
"""Kan (durum) raporu — sayılar MODELİN HAFIZASINDAN değil, dosyadan okunur.

Neden var: ajan, günlüğü yeniden okumadan sayı uydurdu ("eski run 1000 cümleyle
eğitildi" → günlükte 1.500.000 yazıyor) ve saniyeyi saat sandı (25.900 s → "25,9 saat").
Bu betik her sayıyı ham kaynaktan basar ve yanına kaynağını yazar; rapor bu çıktıdan
kopyalanır, hatırlanmaz.

Kullanım:  python3 scripts/durum.py [log]
  Argümansız: logs/run_*.log içinde EN SON güncellenmiş olan ve epoch satırı
  taşıyan log otomatik seçilir (en fazla 10 aday taranır).
  Argümanlı:  verilen log (göreli yol repo köküne göre çözülür).

11 Ara 2026 düzeltmesi: GUNLUK `logs/run_resume_r2_fixed.log`'a SABİTTİ (30 Eki'de
bitmiş koşu) → DEVIR makine bloğu ölü run'ı "eğitim durumu" diye basıyordu.
Artık otomatik seçim + iki log formatı desteklenir:
  eski: Epoch N/M | loss=X | ppl=Y | Zs
  yeni: Epoch N/M | loss=X | train_ppl=Y | val_ppl=Z | Ws   (R10 onward; seçim
  metriği val_ppl — AGENTS.md §4.1).
Hedef kıyası yalnız HEDEFLER sözlüğünde hedefi tanımlı run'lar için basılır.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data/turkish_wiki_1500k.txt"
# Run-özel hedefler: yalnız RESEARCH.md'de hedefi AZİZ run'lar için girilir.
HEDEFLER = {
    "run_resume_r2_fixed": 13.48,  # wiki 1500k run hedefi (RESEARCH.md)
}
# Eski format: Epoch N/M | loss=X | ppl=Y | Zs
SATIR_ESKI = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s*\|\s*loss=([\d.]+)\s*\|\s*ppl=([\d.]+)\s*\|\s*(\d+)s"
)
# Yeni format (R10+): Epoch N/M | loss=X | train_ppl=Y | val_ppl=Z | Ws
SATIR_YENI = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s*\|\s*loss=([\d.]+)\s*\|\s*train_ppl=([\d.]+)\s*\|\s*"
    r"val_ppl=([\d.]+)\s*\|\s*(\d+)s"
)


def saat(saniye: float) -> str:
    """Saniyeyi TEK birimde değil, iki birimde ver — birim karışması hata kaynağı."""
    return f"{saniye:.0f} s = {saniye/3600:.2f} saat"


def kayitlar_oku(yol: Path) -> list[tuple]:
    """(satir_no, epoch, toplam, loss, degerler_sozlugu, saniye, ham_satir) listesi."""
    kayitlar: list[tuple] = []
    for i, s in enumerate(yol.read_text(errors="replace").splitlines(), 1):
        m = SATIR_YENI.search(s)
        if m:
            kayitlar.append((i, int(m[1]), int(m[2]), float(m[3]),
                             {"train_ppl": float(m[4]), "val_ppl": float(m[5])},
                             int(m[6]), s.strip()))
            continue
        m = SATIR_ESKI.search(s)
        if m:
            kayitlar.append((i, int(m[1]), int(m[2]), float(m[3]),
                             {"ppl": float(m[4])}, int(m[5]), s.strip()))
    return kayitlar


def gunluk_sec(argv: list[str]) -> Path | None:
    if len(argv) > 1:
        yol = Path(argv[1])
        if not yol.is_absolute():
            yol = KOK / yol
        return yol if yol.is_file() else None
    loglar = sorted((KOK / "logs").glob("run_*.log"),
                    key=lambda p: p.stat().st_mtime, reverse=True)[:10]
    for yol in loglar:
        if kayitlar_oku(yol):
            return yol
    return None


def main(argv: list[str]) -> int:
    gunluk = gunluk_sec(argv)
    if gunluk is None:
        print("YOK: epoch satırı taşıyan log bulunamadı "
              "(belirtmek için: python3 scripts/durum.py <log>)", file=sys.stderr)
        return 1
    kayitlar = kayitlar_oku(gunluk)
    if not kayitlar:
        print(f"YOK: {gunluk.name} içinde epoch satırı yok", file=sys.stderr)
        return 1

    son = kayitlar[-1]
    anahtar = "val_ppl" if "val_ppl" in son[4] else "ppl"
    en_iyi = min(kayitlar, key=lambda k: k[4].get(anahtar, float("inf")))
    satir_no, epoch, toplam, loss, degerler, saniye, ham = son

    print("=== EĞİTİM DURUMU (kaynak: ham dosya) ===")
    print(f"kaynak        : logs/{gunluk.name}:{satir_no}")
    print(f"ham satır     : {ham}")
    print(f"epoch         : {epoch}/{toplam}  ({100*epoch/toplam:.0f}% tamamlandı)")
    if "ppl" in degerler:
        print(f"loss / ppl     : {loss} / {degerler['ppl']}")
    else:
        print(f"loss            : {loss}")
        print(f"train_ppl/val_ppl: {degerler['train_ppl']} / {degerler['val_ppl']}"
              f"  (checkpoint seçim metriği: val_ppl)")
    print(f"geçen süre    : {saat(saniye)}")
    kalan_ep = toplam - epoch
    if len(kayitlar) >= 2:
        hiz = (kayitlar[-1][5] - kayitlar[0][5]) / (kayitlar[-1][1] - kayitlar[0][1])
        print(f"epoch hızı    : {hiz:.0f} s/epoch ({len(kayitlar)} ölçülen epoch arası)")
        print(f"kalan tahmin  : {saat(kalan_ep * hiz)}  ({kalan_ep} epoch)")
    else:
        print("kalan tahmin  : hesaplanamadı (tek epoch kaydı)")

    print("\n=== EN İYİ KAYIT (aynı günlük) ===")
    print(f"logs/{gunluk.name}:{en_iyi[0]} → epoch {en_iyi[1]} · "
          + " · ".join(f"{k}={v}" for k, v in en_iyi[4].items()))

    print("\n=== HEDEF KIYASI ===")
    hedef = HEDEFLER.get(gunluk.stem)
    if hedef is None:
        print(f"bu run ({gunluk.stem}) için hedef tanımlı değil — hedef yalnız "
              "RESEARCH.md'de tanımlı run'larda vardır; kıyas uydurulmaz")
    else:
        ppl = son[4]["ppl"]
        print(f"hedef ppl     : {hedef} (kaynak: RESEARCH.md)")
        if ppl <= hedef:
            print(f"hüküm         : HEDEFE ULAŞILDI (ppl {ppl} ≤ {hedef})")
        else:
            print(f"hüküm         : henüz ULAŞILMADI — ppl {ppl} ↔ hedef {hedef} "
                  f"(fark {(ppl/hedef - 1)*100:+.1f}%)")

    print("\n=== VERİ (iddia değil, sayım) ===")
    if VERI.exists():
        with VERI.open(errors="replace") as f:
            n = sum(1 for _ in f)
        print(f"data/{VERI.name} : {n} satır (gerçek sayım, sabit metin değil)")
    else:
        print(f"YOK: {VERI}")

    print("\n=== KOŞU SÜRECİ ===")
    desen = gunluk.stem  # ör. run_r10_baseline_s44_fixed → kuyruk script adıyla eşleşir
    cikti = subprocess.run(["pgrep", "-fl", desen],
                           capture_output=True, text=True).stdout.strip()
    print(cikti or f"YOK: '{desen}' ile eşleşen süreç yok (koşu bitmiş ya da ölmüş olabilir)")

    print("\nKURAL: Bu çıktıda olmayan bir sayıyı rapora YAZMA. "
          "Farklı bir sayı gerekiyorsa onu da bir dosyadan/grep'ten türet ve kaynağını yaz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
