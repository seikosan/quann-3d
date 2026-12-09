#!/bin/bash
# hybridgate tam protokol sürücüsü — CPU-ONLY (MPS'e dokunmaz; R10 kuyruğu
# koşarken güvenli). AGENTS §3.4 deseni: repo köküne cd, python3 -u,
# tee -a (append-only), adım başlıkları === [tarih] N/M: ... ===.
#
# Kullanım:
#   bash hybridgate/shell/run_hybridgate.sh          # tam protokol (3 faz)
#   bash hybridgate/shell/run_hybridgate.sh --smoke  # duman (test 2K, indeks 5K)
#
# Çıktılar (her faz kendi log'unu run_eval.py yazar; bu sürücü ayrıca
# logs/run_hybridgate_driver.log'a stdout tee eder):
#   logs/metrics_hybridgate_<tag>.json
#   genmetrics/results/hybridgate_<tag>.json
set -u
cd "$(dirname "$0")/../.." || exit 2

DRIVER_LOG="logs/run_hybridgate_driver.log"
mkdir -p logs

SMOKE=0
if [ "${1:-}" = "--smoke" ]; then SMOKE=1; fi

header() {
  # $1=adim $2=toplam $3=mesaj
  echo "=== [$(date '+%Y-%m-%d %H:%M')] $1/$2: $3 ===" | tee -a "$DRIVER_LOG"
}

if [ "$SMOKE" -eq 1 ]; then
  header 1 1 "DUMAN: gated --index-size 5000 --max-eval-sentences 2000 (protokol dışı kısaltma)"
  python3 -u hybridgate/run_eval.py --mode gated --tag smoke \
      --index-size 5000 --max-eval-sentences 2000 2>&1 | tee -a "$DRIVER_LOG"
  exit "${PIPESTATUS[0]}"
fi

# Tam protokol: pure taban yeniden ölçülür, sonra iki indeks boyutu.
header 1 3 "PURE taban (R10 s42 combined+cap, tüm test, CPU)"
python3 -u hybridgate/run_eval.py --mode pure --tag pure_r10s42 \
    2>&1 | tee -a "$DRIVER_LOG"
rc1=${PIPESTATUS[0]}
[ "$rc1" -ne 0 ] && { echo "PURE fazı başarısız (rc=$rc1)"; exit "$rc1"; }

header 2 3 "GATED indeks=50K cümle (VAL'da τ/λ seçimi → TEST tek evaluation)"
python3 -u hybridgate/run_eval.py --mode gated --tag gated_50k \
    --index-size 50000 2>&1 | tee -a "$DRIVER_LOG"
rc2=${PIPESTATUS[0]}
[ "$rc2" -ne 0 ] && { echo "GATED-50K fazı başarısız (rc=$rc2)"; exit "$rc2"; }

header 3 3 "GATED indeks=tam train (~159888 cümle; VAL'da τ/λ seçimi)"
python3 -u hybridgate/run_eval.py --mode gated --tag gated_full \
    --index-size 159888 2>&1 | tee -a "$DRIVER_LOG"
rc3=${PIPESTATUS[0]}
[ "$rc3" -ne 0 ] && { echo "GATED-FULL fazı başarısız (rc=$rc3)"; exit "$rc3"; }

echo "=== tamam: logs/metrics_hybridgate_{pure_r10s42,gated_50k,gated_full}.json ===" | tee -a "$DRIVER_LOG"
