#!/bin/bash
# R10 kol3 RERUN — combined (memory+ego) + T-cap düzeltmesi, 200K/50ep seed=42.
#   Gerekçe: orijinal kol3 ep1'de çöktü (loss 8.7e19 → NaN;
#   logs/run_r10_combined_s42.log:33843). Teşhis: decay'siz T birikimi
#   sınırsız büyüdü (logs/run_r10_ego_diag.log:6551 |T|max=494).
#   Düzeltme: --ego-trace-cap 0.5 (commit 0ddcf3c); 20K/5ep doğrulama:
#   logs/run_r10_ego_cap_diag.log (CAP VALIDATION COMPLETE bekleniyor).
#   kol1/kol2 ile karşılaştırılabilirlik: R4 argüman seti + seed=42 +
#   ortak BPE birebir aynı (run_r10_cloudlm_memory.sh:28 deseni); tek
#   fark ego kolu + cap. Eski combined_s42/ ÇÖP dizini olduğu gibi kalır
#   (§3.5: _archive/dizin temizliği archiver işi) → yeni dizin:
#   combined_cap_s42/, yeni log (append-only §3.3).
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

ROOT_DIR=checkpoints/r10_200k_d64
BASE_DIR="$ROOT_DIR/baseline_s42"
COMB_DIR="$ROOT_DIR/combined_cap_s42"

LOG=logs/run_r10_cloudlm_memory_rerun.log
COMB_LOG=logs/run_r10_combined_cap_s42.log

CORPUS=data/turkish_sentences.txt
R4_ARGS="--max-texts 200000 --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5 --ego-trace-cap 0.5"

mkdir -p logs

echo "=== [$(date)] R10 KOL3 RERUN (combined+cap, 200K/50ep seed=42) ===" | tee -a "$LOG"

# --- Pin: MPS tek + code state + test kapısı + disk ---------------------------
if pgrep -af '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; rerun başlamıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py training/shell/run_r10_combined_rerun.sh | tee -a "$LOG"
python3 -m pytest contextcloud/tests/test_ego_trace.py \
  cloudlm/tests/test_model_memory.py training/tests/test_train_wiki.py -q \
  2>&1 | tail -1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] pytest kapısı FAILED — rerun durdu ===" | tee -a "$LOG"
  exit 1
fi
df -h /System/Volumes/Data | tail -1 | tee -a "$LOG"
AVAIL_KB=$(df -k /System/Volumes/Data | awk 'NR==2 {print $4}')
MIN_KB=$((20 * 1024 * 1024))
if [ "$AVAIL_KB" -lt "$MIN_KB" ]; then
  echo "=== [$(date)] Disk yetersiz (${AVAIL_KB} KB < ${MIN_KB} KB) — rerun durdu ===" | tee -a "$LOG"
  exit 1
fi

# --- Ortak BPE (§4.2 deseni): kol1 BPE'sini kopyala + doğrulama ---------------
mkdir -p "$COMB_DIR"
cp "$BASE_DIR/wiki_bpe.json" "$COMB_DIR/wiki_bpe.json"
if ! cmp -s "$BASE_DIR/wiki_bpe.json" "$COMB_DIR/wiki_bpe.json"; then
  echo "=== [$(date)] BPE kopyalama doğrulaması FAILED (combined_cap) ===" | tee -a "$LOG"
  exit 1
fi

# --- Eğitim -------------------------------------------------------------------
echo "=== [$(date)] 1/2: kol3 rerun eğitimi (--ego-trace-cap 0.5) seed=42 ===" | tee -a "$LOG"
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 42 \
  --save-dir "$COMB_DIR/" $R4_ARGS $EGO_ARGS 2>&1 | tee -a "$COMB_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] combined_cap s42 FAILED ===" | tee -a "$LOG"
  exit 1
fi

# --- Test (held-out PPL) -------------------------------------------------------
TEST_ARGS="--step test --corpus $CORPUS --max-texts 200000 --seq-len 10 --batch 64 --seed 42"
echo "=== [$(date)] 2/2: kol3 rerun test (held-out PPL) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py $TEST_ARGS --save-dir "$COMB_DIR/" \
  2>&1 | tee -a "$LOG" "$COMB_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] combined_cap test FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] R10 KOL3 RERUN COMPLETE ===" | tee -a "$LOG"
