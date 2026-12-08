#!/bin/bash
# R10 seed tekrarları — 3 kol (baseline / memory / combined+cap) × seed 43, 44.
#   Amaç: s42'deki tek-seed sinyâli (85.41 / 86.53 / 84.38;
#   logs/run_r10_baseline_s42.log:99, logs/run_r10_memory_s42.log:81,
#   logs/run_r10_combined_cap_s42.log:82) ≥3 seed'e taşımak.
#   Protokol s42 ile birebir: R4 argüman seti + 200K/50ep + ortak BPE
#   (baseline_s42/wiki_bpe.json — canonical wiki_checkpoints_200k ile cmp eşleşti);
#   tek fark seed. combined+cap kolu --ego-trace-cap 0.5 (s42 kol3 NaN düzeltmesi,
#   commit 0ddcf3c). Epoch=50 korundu: epoch kısaltma adayı AYNI protokolü
#   bozardı; best-ckpt (val) protokolü karşılaştırmayı zaten koruyor.
#   MPS tek → 6 koşu sıralı; tahmin ~12-15 saat/koşu (toplam ~3.5-4 gün).
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

ROOT_DIR=checkpoints/r10_200k_d64
BPE_SRC="$ROOT_DIR/baseline_s42/wiki_bpe.json"
LOG=logs/run_r10_seeds4344.log
CORPUS=data/turkish_sentences.txt
R4_ARGS="--max-texts 200000 --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
MEM_ARGS="--cloudlm-memory"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5 --ego-trace-cap 0.5"

mkdir -p logs
echo "=== [$(date)] R10 SEED REPEATS (3 kol x s43/s44, 6 koşu) ===" | tee -a "$LOG"

# --- Pin: MPS tek + code state + test kapısı + disk (rerun deseni) --------------
if pgrep -af '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; kuyruk başlamıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py training/shell/run_r10_seeds4344.sh | tee -a "$LOG"
python3 -m pytest contextcloud/tests/test_ego_trace.py \
  cloudlm/tests/test_model_memory.py training/tests/test_train_wiki.py -q \
  2>&1 | tail -1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] pytest kapısı FAILED — kuyruk durdu ===" | tee -a "$LOG"
  exit 1
fi
df -h /System/Volumes/Data | tail -1 | tee -a "$LOG"
AVAIL_KB=$(df -k /System/Volumes/Data | awk 'NR==2 {print $4}')
MIN_KB=$((20 * 1024 * 1024))
if [ "$AVAIL_KB" -lt "$MIN_KB" ]; then
  echo "=== [$(date)] Disk yetersiz (${AVAIL_KB} KB < ${MIN_KB} KB) — kuyruk durdu ===" | tee -a "$LOG"
  exit 1
fi

# --- Koşu fonksiyonu: BPE kopyala+doğrula → train → test (append-only log) -----
run_arm() {
  local arm=$1 seed=$2 step=$3 args=$4
  local dir="$ROOT_DIR/${arm}_s${seed}"
  local runlog="logs/run_r10_${arm}_s${seed}.log"
  if compgen -G "$dir/*_best.pt" > /dev/null; then
    echo "=== [$(date)] ${step}/6: ${arm} s${seed} ATLANDI (best ckpt zaten var) ===" | tee -a "$LOG"
    return 0
  fi
  mkdir -p "$dir"
  cp "$BPE_SRC" "$dir/wiki_bpe.json"
  if ! cmp -s "$BPE_SRC" "$dir/wiki_bpe.json"; then
    echo "=== [$(date)] BPE kopyalama doğrulaması FAILED (${arm}_s${seed}) ===" | tee -a "$LOG"
    exit 1
  fi
  echo "=== [$(date)] ${step}/6: ${arm} seed=${seed} eğitimi ===" | tee -a "$LOG"
  python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed "$seed" \
    --save-dir "$dir/" $R4_ARGS $args 2>&1 | tee -a "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] ${arm} s${seed} train FAILED ===" | tee -a "$LOG"
    exit 1
  fi
  echo "=== [$(date)] ${step}/6: ${arm} seed=${seed} test (held-out PPL) ===" | tee -a "$LOG"
  python3 -u training/train_wiki.py --step test --corpus "$CORPUS" --max-texts 200000 \
    --seq-len 10 --batch 64 --seed "$seed" --save-dir "$dir/" \
    2>&1 | tee -a "$LOG" "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] ${arm} s${seed} test FAILED ===" | tee -a "$LOG"
    exit 1
  fi
}

run_arm baseline 43 1 ""
run_arm memory 43 2 "$MEM_ARGS"
run_arm combined_cap 43 3 "$EGO_ARGS"
run_arm baseline 44 4 ""
run_arm memory 44 5 "$MEM_ARGS"
run_arm combined_cap 44 6 "$EGO_ARGS"

echo "=== [$(date)] R10 SEED REPEATS COMPLETE (6/6) ===" | tee -a "$LOG"
