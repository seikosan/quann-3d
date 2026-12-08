#!/bin/bash
# R10 teşhis — kol3 (combined, ego) NaN çöküşünün replikasyonu.
#   Amaç: 200K kol3'ün ep1 çöküşünü (loss 8.7e19 → NaN,
#   logs/run_r10_combined_s42.log:33843) KÜÇÜK ölçekte yeniden üretmek ve
#   mekanizmayı enstrümanlı kanıtlamak: |A| (yazma aktivasyonu) ve |T|
#   (iz belleği) ölçekleri adım adım loglanır (--ego-debug).
#   Argümanlar kol3 ile birebir aynı (--ego-debug hariç): seed=42, batch=64,
#   lr=2e-4, seq-len=10, d-model=256, d-cloud=512, layers=4, d-dim=64;
#   ego: alpha=1.0 eta=0.05 p=2.0 threshold=0.5 (run_r10_cloudlm_memory.sh:29).
#   Fark: --max-texts 20000 (vs 200000), --epochs 5 (vs 50).
# Beklenen gözlem (test edilecek hipotez, hüküm değil): gate açılışları
#   arttıkça |A|max ve |T|max üstel büyür → loss patlar → NaN.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

DIAG_DIR=checkpoints/r10_diag_ego_s42
BASE_BPE=checkpoints/r10_200k_d64/baseline_s42/wiki_bpe.json
LOG=logs/run_r10_ego_diag.log
CORPUS=data/turkish_sentences.txt
ARGS="--max-texts 20000 --d-dim 64 --epochs 5 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5 --ego-debug"

mkdir -p logs "$DIAG_DIR"

echo "=== [$(date)] R10 EGO DIAGNOSTIC REPLIKATION (20K/5ep) ===" | tee -a "$LOG"

# --- Pin: MPS tek + code state ------------------------------------------------
if pgrep -af '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; teşhis başlamıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py training/shell/run_r10_ego_diag.sh | tee -a "$LOG"

# Ortak BPE (§4.2 deseni): kol1'in BPE'sini kopyala + doğrula.
cp "$BASE_BPE" "$DIAG_DIR/wiki_bpe.json"
if ! cmp -s "$BASE_BPE" "$DIAG_DIR/wiki_bpe.json"; then
  echo "=== [$(date)] BPE kopyalama doğrulaması FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 1/1: ego diag eğitimi (seed=42, --ego-debug) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 42 \
  --save-dir "$DIAG_DIR/" $ARGS $EGO_ARGS 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] ego diag FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] R10 EGO DIAG COMPLETE ===" | tee -a "$LOG"
