#!/bin/bash
# R10 SEÇENEK B (kullanıcı kararı 2026-12-12): aynı-seed 3 kol anlık görüntüsü.
#   Durum: baseline s44_fixed TAMAM — TEST PPL 83.51
#   (logs/run_r10_baseline_s44_fixed.log:83). Eski kuyruk (run_r10_seeds4344.sh)
#   4/6 adımda öldü (baseline s44, ep24); 5-6. adımlar hiç koşmadı →
#   memory_s44/ ve combined_cap_s44/ dizinleri yok. Ölü baseline_s44/ (eski
#   protokol, ep1-24 ckpt'leri) kanıt olarak durur (§3.2: dokunulmaz).
#   Bu kuyruk: memory s44 + combined_cap s44 DÜZELTMELİ protokolle sıfırdan.
#   Düzeltmeli protokol = clip backward-SONRASI (training/train_wiki.py:318-322,
#   denetim O1) + split-tohumu = model-tohumu (split_corpus(texts, args.seed),
#   :188). s42/s43 kol koşuları clip'sizdi (O1 probe: clip dinamiği değiştiriyor)
#   → 3-seed tablosu protokol karışık, geçersiz (RESEARCH.md:20-23).
#   Karar kuralı (RESEARCH.md Sıradaki Aksiyonlar): aynı-seed kol farkları seed
#   bandının (baseline Δ0,47) İÇİNDE kalırsa kol karşılaştırması resmen sonuçsuz
#   ilan edilir → ağırlık hybridgate + fraud'a kayar.
#   MPS tek → 2 koşu sıralı; tahmin ~13 saat (memory) + ~18 saat (combined) ≈ 31 saat.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

ROOT_DIR=checkpoints/r10_200k_d64
BPE_SRC="$ROOT_DIR/baseline_s42/wiki_bpe.json"
LOG=logs/run_r10_s44_fixed.log
CORPUS=data/turkish_sentences.txt
R4_ARGS="--max-texts 200000 --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
MEM_ARGS="--cloudlm-memory"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5 --ego-trace-cap 0.5"

mkdir -p logs
echo "=== [$(date)] R10 SEÇENEK B: memory s44_fixed + combined_cap s44_fixed (düzeltmeli protokol) ===" | tee -a "$LOG"

# --- Pin: MPS tek + code state + test kapısı + disk (rerun deseni) --------------
if pgrep -af '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; kuyruk başlamıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py training/shell/run_r10_s44_fixed.sh | tee -a "$LOG"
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
  local dir="$ROOT_DIR/${arm}_s${seed}_fixed"
  local runlog="logs/run_r10_${arm}_s${seed}_fixed.log"
  if compgen -G "$dir/*_best.pt" > /dev/null; then
    echo "=== [$(date)] ${step}/2: ${arm} s${seed} ATLANDI (best ckpt zaten var) ===" | tee -a "$LOG"
    return 0
  fi
  mkdir -p "$dir"
  cp "$BPE_SRC" "$dir/wiki_bpe.json"
  if ! cmp -s "$BPE_SRC" "$dir/wiki_bpe.json"; then
    echo "=== [$(date)] BPE kopyalama doğrulaması FAILED (${arm}_s${seed}) ===" | tee -a "$LOG"
    exit 1
  fi
  echo "=== [$(date)] ${step}/2: ${arm} seed=${seed} eğitimi (düzeltmeli protokol) ===" | tee -a "$LOG"
  python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed "$seed" \
    --save-dir "$dir/" $R4_ARGS $args 2>&1 | tee -a "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] ${arm} s${seed} train FAILED ===" | tee -a "$LOG"
    exit 1
  fi
  echo "=== [$(date)] ${step}/2: ${arm} seed=${seed} test (held-out PPL) ===" | tee -a "$LOG"
  python3 -u training/train_wiki.py --step test --corpus "$CORPUS" --max-texts 200000 \
    --seq-len 10 --batch 64 --seed "$seed" --save-dir "$dir/" \
    2>&1 | tee -a "$LOG" "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] ${arm} s${seed} test FAILED ===" | tee -a "$LOG"
    exit 1
  fi
}

run_arm memory 44 1 "$MEM_ARGS"
run_arm combined_cap 44 2 "$EGO_ARGS"

echo "=== [$(date)] R10 SEÇENEK B COMPLETE (2/2) — 3-kol kıyası: baseline 83.51 + memory + combined ===" | tee -a "$LOG"