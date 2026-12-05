#!/bin/bash
# R9b: R9 ego-trace memory A/B'sinin seed=44 tekrarı (R9 seed=43: TEST loss
# ego 3.6025 vs baseline 3.6407, Δ=−0.0382; tek seed → tekrar şartı).
# Varyant kodu DEĞİŞMEDİ: R9 ile birebir aynı argümanlar, tek fark seed=44.
#   Kolu 1: baseline  (bayraklar kapalı — davranış R5/R6 ile birebir)
#   Kolu 2: EGO varyantı (--ego-trace; alpha=1.0 eta=0.05 p=2.0 threshold=0.5)
# Aynı veri/bölme (split_sentences seed=42, §4.1), aynı boyutlar; tek fark seed.
# MPS tek → ağır eğitim; bu scripti experiment agent başlatır, ana oturum KOŞMAZ.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

LOG=logs/run_r9b_seed44_ego_trace_memory.log
MEM_ARGS="--vocab-size 10000 --d-model 128 --d-sentence 256 --seed 44"
EGO_ARGS="--ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5"

echo "=== [$(date)] 1/3: pin code state ===" | tee -a "$LOG"
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 contextcloud/train_memory_context.py contextcloud/task_utils.py | tee -a "$LOG"
python3 -m pytest contextcloud/tests/test_ego_trace.py -q 2>&1 | tail -1 | tee -a "$LOG"
df -h /System/Volumes/Data | tail -1 | tee -a "$LOG"

echo "=== [$(date)] 2/3: arm 1/2 baseline (ego kapalı) seed=44 ===" | tee -a "$LOG"
python3 -u contextcloud/train_memory_context.py $MEM_ARGS \
  --ckpt-name context_memory_r9b_baseline_s44_best.pt 2>&1 | tee -a logs/run_r9b_baseline_s44.log
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] baseline s44 FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 3/3: arm 2/2 EGO trace seed=44 ===" | tee -a "$LOG"
python3 -u contextcloud/train_memory_context.py $MEM_ARGS $EGO_ARGS \
  --ckpt-name context_memory_r9b_ego_s44_best.pt 2>&1 | tee -a logs/run_r9b_ego_s44.log
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] ego s44 FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] R9b SEED44 QUEUE COMPLETE ===" | tee -a "$LOG"
