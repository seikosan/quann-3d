#!/bin/bash
# R10 doğrulama — ego kolu + T-cap düzeltmesi (20K/5ep).
#   Amaç: run_r10_ego_diag.sh'te kanıtlanan kusurun (T sınırsız birikim →
#   |T|max 0→494, val 1426→2371 monoton kötüleşme) cap ile kapandığını
#   göstermek. Beklenen: |T|max ≤ ρ·||M|| (küçük, sınırlı), val eğrisi
#   memory-only kontrole (run_r10_mem_diag.log) yakın; NaN/overflow YOK.
#   Argümanlar kol3 ile aynı + --ego-trace-cap 0.5 + --ego-debug.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

DIAG_DIR=checkpoints/r10_diag_ego_cap_s42
BASE_BPE=checkpoints/r10_200k_d64/baseline_s42/wiki_bpe.json
LOG=logs/run_r10_ego_cap_diag.log
CORPUS=data/turkish_sentences.txt
ARGS="--max-texts 20000 --d-dim 64 --epochs 5 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5 --ego-trace-cap 0.5 --ego-debug"

mkdir -p logs "$DIAG_DIR"

echo "=== [$(date)] R10 EGO+CAP VALIDATION (20K/5ep) ===" | tee -a "$LOG"

if pgrep -af '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; doğrulama başlamıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py training/shell/run_r10_ego_cap_diag.sh | tee -a "$LOG"

cp "$BASE_BPE" "$DIAG_DIR/wiki_bpe.json"
if ! cmp -s "$BASE_BPE" "$DIAG_DIR/wiki_bpe.json"; then
  echo "=== [$(date)] BPE kopyalama doğrulaması FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 1/1: ego+cap eğitimi (seed=42, rho=0.5, --ego-debug) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 42 \
  --save-dir "$DIAG_DIR/" $ARGS $EGO_ARGS 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] ego+cap FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] R10 EGO+CAP VALIDATION COMPLETE ===" | tee -a "$LOG"
