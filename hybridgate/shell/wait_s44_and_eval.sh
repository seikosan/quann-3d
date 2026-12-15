#!/bin/bash
# wait_s44_and_eval.sh — R10 SEÇENEK B kuyruğundaki combined_cap s44_fixed
# eğitimi + testi bitince ("TEST TAMAM"), hybridgate değerlendirmesini CPU'da koşar.
#
# Amaç: R11d (s42) + R11e (s43) sinyalinin ÜÇÜNCÜ seed tekrarı. retrieval ekseni
# (entropi-kapılı harmanlama) için 3-seed tablosu + anlamlılık testi adayı.
# Kullanıcı hedefi 2026-12-12: "bu 3 konuda da ilerlemeye devam etmek".
#
# PROTOKOL (wait_s43_and_eval.sh ile birebir):
#   - split tohumu = modelin eğitim tohumu (--split-seed 44). Ders: R11e ilk
#     koşusu split-tohumu kontaminetiyle geçersizdi (f55a54f düzeltmesi).
#   - 3 faz: pure taban / gated-50K / gated-full (VAL'de τ/λ seçimi, TEST tek koşu).
#   - gated-full index-size = s44 train split boyutu (158885; run_eval.py
#     min(index_size, len(train)) ile kırpar — `logs/run_r10_memory_s44_fixed.log:6`).
#   - CPU-ONLY: MPS'e dokunmaz — R10 kuyruğu (memory→combined_cap) paralel sürer.
#
# Kuyruk yolları (training/shell/run_r10_s44_fixed.sh run_arm):
#   ckpt : checkpoints/r10_200k_d64/combined_cap_s44_fixed/
#   log  : logs/run_r10_combined_cap_s44_fixed.log  (TEST TAMAM marker'ı buraya)
#
# Çıktı: logs/run_hybridgate_s44_driver.log (append-only) +
#        logs/metrics_hybridgate_{pure,gated_50k,gated_full}_*_s44split44.json
set -u
cd "$(dirname "$0")/../.." || exit 2

# INTERPRETER PIN (KRİTİK): terminal-tool background PATH'i miniforge-first olabilir
# (torch YOK). Explicit /opt/homebrew/bin/python3 (torch 2.11.0 doğrulandı) + guard.
# Aksi halde 30 saat polling'den SONRA eval çöker.
PYBIN="${PYBIN:-/opt/homebrew/bin/python3}"
S44_LOG="logs/run_r10_combined_cap_s44_fixed.log"
DRIVER="logs/run_hybridgate_s44_driver.log"
CKPT="checkpoints/r10_200k_d64/combined_cap_s44_fixed"
SPLIT_SEED=44
INDEX_FULL=159888          # s44 tam train split = 199860*0.8 (s42/s43 ile AYNI protokol; 158885 yanlıştı — memory log:6 "199860 cümle")
INTERVAL=120
MAX_HOURS=72               # güvenlik valfi: CPU contention memory'yi ~2.4x yavaslatirsa ~56s; 72s pay (42s erken bitirmesin)

header() { echo "=== [$(date '+%Y-%m-%d %H:%M')] $1 ===" | tee -a "$DRIVER"; }

# fail-fast: interpreter'da torch yoksa hemen çık (30 saat polling boşa gitmesin)
if ! "$PYBIN" -c "import torch" >/dev/null 2>&1; then
  header "FATAL: $PYBIN içinde torch yok — PYBIN'i düzelt, watcher'ı yeniden başlat"
  exit 3
fi

header "s44 bekleyicisi başladı: $S44_LOG içinde 'TEST TAMAM' bekleniyor (tarama ${INTERVAL}s, valf ${MAX_HOURS}s)"
header "interpreter: $PYBIN ($("$PYBIN" -c 'import torch,sys; print("torch",torch.__version__,"py",sys.version.split()[0])' 2>/dev/null))"
header "kuyruk: R10 SEÇENEK B (memory s44_fixed → combined_cap s44_fixed); bu bekleyici combined_cap s44'ü bekler"

WAITED=0
until grep -q "TEST TAMAM" "$S44_LOG" 2>/dev/null; do
  sleep "$INTERVAL"
  WAITED=$((WAITED + INTERVAL))
  if [ "$WAITED" -ge $((MAX_HOURS * 3600)) ]; then
    header "GÜVENLİK VALFİ: ${MAX_HOURS} saat doldu, combined_cap s44 henüz bitmedi — çıkılıyor (rc=1)"
    exit 1
  fi
done

header "combined_cap s44_fixed eğitimi+testi TAMAM — çapraz kontrol: R10 kuyruğunun kendi test PPL'i"
grep "Test PPL" "$S44_LOG" | tail -1 | tee -a "$DRIVER"

header "1/3: PURE taban (s44 ckpt, split-seed 44, tüm test, CPU)"
"$PYBIN" -u hybridgate/run_eval.py --mode pure --tag pure_r10s44split44 \
    --ckpt-dir "$CKPT" --split-seed "$SPLIT_SEED" 2>&1 | tee -a "$DRIVER"
[ "${PIPESTATUS[0]}" -ne 0 ] && { header "PURE fazı başarısız"; exit 1; }

header "2/3: GATED indeks=50K cümle (VAL'de τ/λ seçimi → TEST tek evaluation)"
"$PYBIN" -u hybridgate/run_eval.py --mode gated --tag gated_50k_s44split44 \
    --index-size 50000 --ckpt-dir "$CKPT" --split-seed "$SPLIT_SEED" 2>&1 | tee -a "$DRIVER"
[ "${PIPESTATUS[0]}" -ne 0 ] && { header "GATED-50K fazı başarısız"; exit 1; }

header "3/3: GATED indeks=tam train (${INDEX_FULL} cümle; VAL'de τ/λ seçimi)"
"$PYBIN" -u hybridgate/run_eval.py --mode gated --tag gated_full_s44split44 \
    --index-size "$INDEX_FULL" --ckpt-dir "$CKPT" --split-seed "$SPLIT_SEED" 2>&1 | tee -a "$DRIVER"
[ "${PIPESTATUS[0]}" -ne 0 ] && { header "GATED-FULL fazı başarısız"; exit 1; }

header "s44 değerlendirmesi TAMAM: logs/metrics_hybridgate_{pure_r10s44split44,gated_50k_s44split44,gated_full_s44split44}.json"
header "SONRAKİ: significance_3seed.py ile 3-seed tablosu (s42/s43/s44) + anlamlılık testi → r2"