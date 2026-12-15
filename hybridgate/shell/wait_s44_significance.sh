#!/bin/bash
# wait_s44_significance.sh — s44 hybridgate eval'i (gated_full_s44split44.json)
# oluşunca 3-seed anlamlılık testini (s42+s43+s44) kendiliğinden koşar.
#
# Zincir: wait_s44_and_eval.sh (combined_cap s44 "TEST TAMAM" → 3 eval fazı →
#         gated_full_s44split44.json)  →  BU script (3-seed significance).
# Amaç: kullanıcı uykuda iken retrieval ekseni 3-seed tablosu + anlamlılık
#       testi sabaha hazır olsun ("3 konuda da ilerlemeye devam et" hedefi).
#
# CPU-ONLY: significance_3seed.py torch'u CPU'da koşar (common.DEVICE="cpu");
#           MPS'e dokunmaz. ~22 dk (3 seed × ~443s), s44 eval bittikten SONRA.
set -u
cd "$(dirname "$0")/../.." || exit 2

# INTERPRETER PIN (wait_s44_and_eval.sh ile aynı): torch 2.11.0 / py 3.14.7
PYBIN="${PYBIN:-/opt/homebrew/bin/python3}"
S44_GATED="logs/metrics_hybridgate_gated_full_s44split44.json"
DRIVER="logs/run_significance_3seed_driver.log"
INTERVAL=120
MAX_HOURS=96               # s44 eval ~12 Ara 09:00-15:00'de beklenir; 96s geniş pay

header() { echo "=== [$(date '+%Y-%m-%d %H:%M')] $1 ===" | tee -a "$DRIVER"; }

# fail-fast: torch yoksa hemen çık (polling boşa gitmesin)
if ! "$PYBIN" -c "import torch" >/dev/null 2>&1; then
  header "FATAL: $PYBIN içinde torch yok — significance koşamaz"
  exit 3
fi

header "significance bekleyicisi başladı: $S44_GATED oluşumu bekleniyor (tarama ${INTERVAL}s, valf ${MAX_HOURS}s)"
header "interpreter: $PYBIN ($("$PYBIN" -c 'import torch,sys; print("torch",torch.__version__,"py",sys.version.split()[0])' 2>/dev/null))"

WAITED=0
until [ -f "$S44_GATED" ]; do
  sleep "$INTERVAL"
  WAITED=$((WAITED + INTERVAL))
  if [ "$WAITED" -ge $((MAX_HOURS * 3600)) ]; then
    header "GÜVENLİK VALFİ: ${MAX_HOURS} saat doldu, s44 gated_full metrics henüz yok — çıkılıyor (rc=1)"
    exit 1
  fi
done

header "s44 gated_full metrics VAR — 3-seed significance koşuyor (s42+s43+s44, CPU-only, ~22dk)"
"$PYBIN" -u hybridgate/significance_3seed.py 2>&1 | tee -a "$DRIVER"
RC=${PIPESTATUS[0]}
if [ "$RC" -ne 0 ]; then
  header "significance_3seed.py BAŞARISIZ (rc=$RC) — driver log'a bak"
  exit "$RC"
fi

header "3-seed significance TAMAM: hybridgate/results/significance_3seed.json"
header "SONRAKİ: x1 — R10 Seçenek B 3-kol kıyası + karar kuralı → RESEARCH.md (paralel ajan bitince)"