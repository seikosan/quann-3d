#!/bin/bash
# R10 — CloudLM (nokta bulutu) + MemoryBank + ego-trace birleşik model.
#   Kol 1 (baseline): bayraksız CloudLM        — R4 argüman seti, seed=42
#   Kol 2 (memory):   --cloudlm-memory          — tek fark bellek enjeksiyonu
#   Kol 3 (combined): --cloudlm-memory --ego-trace — tek fark EGO iz belleği
# R4 200K/50ep argüman seti (run_r4_resume.sh:17-20): --max-texts 200000
# --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256
# --d-cloud 512 --layers 4. Corpus: train_wiki varsayılanı data/turkish_sentences.txt
# (§4.2 ana corpus, 200K; R4'ün sitelenen argüman satırı --corpus İÇERMEZ).
# Üç kol da --seed 42 → split_corpus 80/10/10 bölüneleri birebir aynı.
# Ortak BPE (§4.2 deseni, run_r3_200k.sh / run_r4_full.sh): kol1 üretir,
# kol2/3 baseline_s42/wiki_bpe.json'u cp + cmp ile kopyalar.
# MPS tek → kollar SIRALI. Bu scripti experiment agent başlatır.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

ROOT_DIR=checkpoints/r10_200k_d64
BASE_DIR="$ROOT_DIR/baseline_s42"
MEM_DIR="$ROOT_DIR/memory_s42"
COMB_DIR="$ROOT_DIR/combined_s42"

LOG=logs/run_r10_cloudlm_memory.log
BASE_LOG=logs/run_r10_baseline_s42.log
MEM_LOG=logs/run_r10_memory_s42.log
COMB_LOG=logs/run_r10_combined_s42.log

CORPUS=data/turkish_sentences.txt
R4_ARGS="--max-texts 200000 --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5"
MEM_ARGS="--cloudlm-memory"

mkdir -p logs

# --- Log çakışma yönetimi (§3.3 append-only): eski loglar SİLINMEZ/ezilmez,
# zaman damgalı adı arşivlenir → bu koşu her zaman TAZE log dosyası yazar.
STAMP=$(date +%Y%m%d_%H%M%S)
for f in "$LOG" "$BASE_LOG" "$MEM_LOG" "$COMB_LOG"; do
  if [ -e "$f" ]; then
    mv "$f" "${f%.log}.$STAMP.log"
    echo "Arşivlendi: $f → ${f%.log}.$STAMP.log"
  fi
done

echo "=== [$(date)] R10 CLOUDLM+MEMORY+EGO KUYRUĞU (stamp $STAMP) ===" | tee -a "$LOG"

echo "=== [$(date)] 1/7: pin — MPS kontrol + code state + test kapısı + disk ===" | tee -a "$LOG"
if pgrep -af '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; R10 başlamadan çıkıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 cloudlm/model.py cloudlm/model_memory.py cloudlm/tests/test_model_memory.py \
  contextcloud/memory_bank.py contextcloud/train_memory_context.py \
  training/train_wiki.py training/tests/test_train_wiki.py \
  training/shell/run_r10_cloudlm_memory.sh | tee -a "$LOG"
python3 -m pytest contextcloud/tests/test_ego_trace.py cloudlm/tests/test_model_memory.py \
  training/tests/test_train_wiki.py -q 2>&1 | tail -1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] pytest kapısı FAILED — kuyruk durdu ===" | tee -a "$LOG"
  exit 1
fi
# Disk kontrolü (R4 disk olayı emsali): 20 GB altında yer varsa DUR.
df -h /System/Volumes/Data | tail -1 | tee -a "$LOG"
AVAIL_KB=$(df -k /System/Volumes/Data | awk 'NR==2 {print $4}')
MIN_KB=$((20 * 1024 * 1024))
if [ "$AVAIL_KB" -lt "$MIN_KB" ]; then
  echo "=== [$(date)] Disk yetersiz (${AVAIL_KB} KB < ${MIN_KB} KB) — kuyruk durdu ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 2/7: kol 1/3 baseline (bayraksız) seed=42 ===" | tee -a "$LOG"
python3 -u training/train_wiki.py --step tokenizer --corpus "$CORPUS" --max-texts 200000 \
  --bpe-vocab 20000 --save-dir "$BASE_DIR/" 2>&1 | tee -a "$BASE_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] baseline tokenizer FAILED ===" | tee -a "$LOG"
  exit 1
fi
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 42 \
  --save-dir "$BASE_DIR/" $R4_ARGS 2>&1 | tee -a "$BASE_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] baseline s42 FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 3/7: kol 2/3 memory (--cloudlm-memory) seed=42 ===" | tee -a "$LOG"
# Ortak BPE (§4.2): kol1'in ürettiği BPE'yi kopyala + doğrula (run_r4_full.sh deseni)
mkdir -p "$MEM_DIR"
cp "$BASE_DIR/wiki_bpe.json" "$MEM_DIR/wiki_bpe.json"
if ! cmp -s "$BASE_DIR/wiki_bpe.json" "$MEM_DIR/wiki_bpe.json"; then
  echo "=== [$(date)] BPE kopyalama doğrulaması FAILED (memory) ===" | tee -a "$LOG"
  exit 1
fi
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 42 \
  --save-dir "$MEM_DIR/" $R4_ARGS $MEM_ARGS 2>&1 | tee -a "$MEM_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] memory s42 FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 4/7: kol 3/3 combined (--cloudlm-memory --ego-trace) seed=42 ===" | tee -a "$LOG"
mkdir -p "$COMB_DIR"
cp "$BASE_DIR/wiki_bpe.json" "$COMB_DIR/wiki_bpe.json"
if ! cmp -s "$BASE_DIR/wiki_bpe.json" "$COMB_DIR/wiki_bpe.json"; then
  echo "=== [$(date)] BPE kopyalama doğrulaması FAILED (combined) ===" | tee -a "$LOG"
  exit 1
fi
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 42 \
  --save-dir "$COMB_DIR/" $R4_ARGS $EGO_ARGS 2>&1 | tee -a "$COMB_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] combined s42 FAILED ===" | tee -a "$LOG"
  exit 1
fi

# --- Testleri: her kol için --step test (best ckpt ckpt dizininden yeniden
# kurulur: memory_config anahtarı CloudLMWithMemory'yi tetikler; ego_trace
# payload anahtarı eval ÖNCESİ geri yüklenir). Hold-out PPL kol loguna +
# kuyruk loguna yazılır. Seed=42 → split birebir eğitimle aynı (§4.1).
TEST_ARGS="--step test --corpus $CORPUS --max-texts 200000 --seq-len 10 --batch 64 --seed 42"

echo "=== [$(date)] 5/7: kol 1/3 test (held-out PPL) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py $TEST_ARGS --save-dir "$BASE_DIR/" 2>&1 | tee -a "$LOG" "$BASE_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] baseline test FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 6/7: kol 2/3 test (held-out PPL) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py $TEST_ARGS --save-dir "$MEM_DIR/" 2>&1 | tee -a "$LOG" "$MEM_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] memory test FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 7/7: kol 3/3 test (held-out PPL) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py $TEST_ARGS --save-dir "$COMB_DIR/" 2>&1 | tee -a "$LOG" "$COMB_LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] combined test FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] R10 QUEUE COMPLETE ===" | tee -a "$LOG"
