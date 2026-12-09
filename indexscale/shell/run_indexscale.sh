#!/usr/bin/env bash
# indexscale tam koşu kuyruğu: 50K → 200K → 1.2M (azami dürüst nokta).
# Repo köküne cd + python3 -u + tee -a (AGENTS §3.4).
# NOT: Tam koşuyu ANA OTURUM başlatır (bu script'i çalıştırmak için).
# Duman testi için:
#   python3 -u indexscale/run_scale.py --index-size 2000 --tag smoke \
#       --max-eval-sentences 500
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 2   # repo kökü

run_point() {
  local size="$1" tag="$2"
  local console_log="logs/run_indexscale_${tag}_console.log"
  mkdir -p logs
  echo "=== [$(date '+%Y-%m-%d %H:%M')] indexscale kuyruk başlangıcı: ${tag} (index_size=${size}) ==="
  python3 -u indexscale/run_scale.py \
      --index-size "$size" --tag "$tag" 2>&1 | tee -a "$console_log"
}

# 1/3 — 50K cümlelik indeks
run_point 50000 50k
# 2/3 — 200K cümlelik indeks
run_point 200000 200k
# 3/3 — azami dürüst nokta: 1.2M = corpus'in %80'i (AGENTS §4.1 tavanı;
# 1.5M yol haritası sayısına §4.1'e aykırı — bkz. indexscale/README.md)
run_point 1200000 1200k

echo "=== [$(date '+%Y-%m-%d %H:%M')] indexscale kuyruk bitti ==="
