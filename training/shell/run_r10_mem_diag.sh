#!/bin/bash
# R10 teşhis KONTROL — 20K/5ep, memory-only (--ego-trace YOK).
#   Amaç: run_r10_ego_diag.sh (ego kolu) ile aynı ölçek/seed/argümanların
#   bayraksız-memory karşılığı. Ego kolunun val eğrisinin (1426→1503)
#   ego-kaynaklı mı yoksa erken-eğitim doğallığı mı olduğunu ayırmak için.
#   Tek fark: EGO_ARGS yok (sadece --cloudlm-memory), --ego-debug yok.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

DIAG_DIR=checkpoints/r10_diag_mem_s42
BASE_BPE=checkpoints/r10_200k_d64/baseline_s42/wiki_bpe.json
LOG=logs/run_r10_mem_diag.log
CORPUS=data/turkish_sentences.txt
ARGS="--max-texts 20000 --d-dim 64 --epochs 5 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
MEM_ARGS="--cloudlm-memory"

mkdir -p logs "$DIAG_DIR"

echo "=== [$(date)] R10 MEMORY-ONLY DIAGNOSTIC CONTROL (20K/5ep) ===" | tee -a "$LOG"

if pgrep -af '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; kontrol başlamıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py training/shell/run_r10_mem_diag.sh | tee -a "$LOG"

cp "$BASE_BPE" "$DIAG_DIR/wiki_bpe.json"
if ! cmp -s "$BASE_BPE" "$DIAG_DIR/wiki_bpe.json"; then
  echo "=== [$(date)] BPE kopyalama doğrulaması FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 1/1: memory-only kontrol eğitimi (seed=42) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 42 \
  --save-dir "$DIAG_DIR/" $ARGS $MEM_ARGS 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] mem diag kontrol FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] R10 MEM DIAG CONTROL COMPLETE ===" | tee -a "$LOG"
