#!/bin/bash
# R9 EGO deneyi: off-gradient, hata-geçitli, aktivasyon-ağırlıklı iz belleği
# (M_eff = M + alpha*T) MemoryBank'te baseline'a karşı A/B.
#   Kolu 1: baseline  (bayraklar kapalı — davranış R5/R6 ile birebir)
#   Kolu 2: EGO varyantı (--ego-trace; alpha=1.0 eta=0.05 p=2.0 threshold=0.5)
# Aynı veri/bölme (split_sentences seed=42, §4.1), aynı seed, aynı boyutlar;
# tek fark --ego-trace. Kanıt HENÜZ YOK: bu script koşutulmazsa mekanizma
# kod olarak var demektir, performans iddiası kurulamaz.
# MPS tek → ağır eğitim; bu scripti experiment agent başlatır, ana oturum KOŞMAZ.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

LOG=logs/run_r9_ego_trace_memory.log
MEM_ARGS="--vocab-size 10000 --d-model 128 --d-sentence 256 --seed 43"
EGO_ARGS="--ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5"

echo "=== [$(date)] 1/3: pin code state ===" | tee -a "$LOG"
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 contextcloud/train_memory_context.py contextcloud/task_utils.py | tee -a "$LOG"
python3 -m pytest contextcloud/tests/test_ego_trace.py -q 2>&1 | tail -1 | tee -a "$LOG"
df -h /System/Volumes/Data | tail -1 | tee -a "$LOG"

echo "=== [$(date)] 2/3: arm 1/2 baseline (ego kapalı) seed=43 ===" | tee -a "$LOG"
python3 -u contextcloud/train_memory_context.py $MEM_ARGS \
  --ckpt-name context_memory_r9_baseline_s43_best.pt 2>&1 | tee -a logs/run_r9_baseline_s43.log
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] baseline s43 FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 3/3: arm 2/2 EGO trace seed=43 ===" | tee -a "$LOG"
python3 -u contextcloud/train_memory_context.py $MEM_ARGS $EGO_ARGS \
  --ckpt-name context_memory_r9_ego_s43_best.pt 2>&1 | tee -a logs/run_r9_ego_s43.log
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] ego s43 FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] R9 EGO QUEUE COMPLETE ===" | tee -a "$LOG"
