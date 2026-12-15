#!/bin/bash
# R12: n=6 significance maratonu — combined_cap s45/s46/s47 (düzeltmeli protokol)
#   + hybridgate eval (CPU) + 6-seed significance.
#   Kullanıcı kararı 2026-12-13: "(a) n>=6 seed maratonu — yapalım".
#   GEREKÇE: 3-seed tablosu (s42/43/44) protokol-karışık — s42 ckpt 2026-12-08 09:37,
#   s43 2026-12-10 04:19 clip-fix b76ffe8'ten (2026-12-11 01:26:52 +0300) ÖNCE;
#   s44_fixed SONRA. s45/46/47 TAMAMI düzeltmeli protokol → seed-seviyesi Wilcoxon
#   n=6'da iki-yanlı exact alt-sınır p=2/64=0.031 → p<0.05 İLK KEZ ulaşılabilir.
#   Düzeltmeli protokol = clip backward-sonrası (training/train_wiki.py:318-322) +
#   split-tohumu = model-tohumu (split_corpus(texts, args.seed), :188) — güncel kod
#   bunu --seed N ile otomatik verir.
#   MPS tek → 3 koşu sıralı (her biri ~15-18 saat ≈ toplam 48-54 saat);
#   eval + significance CPU-only (hybridgate/common.py:8 DEVICE="cpu") — MPS'e dokunmaz.
#   KAPSAM NOTU: s42/s43'ün düzeltmeli rerun'ları (+~30-36 saat) bu kuyrukta DEĞİL —
#   tamamen homojen n=6 için ayrıca kullanıcı kararı gerekir (RESEARCH.md pointer).
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

ROOT_DIR=checkpoints/r10_200k_d64
BPE_SRC="$ROOT_DIR/baseline_s42/wiki_bpe.json"
LOG=logs/run_r12_seeds454647.log
CORPUS=data/turkish_sentences.txt
R4_ARGS="--max-texts 200000 --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5 --ego-trace-cap 0.5"
SEEDS="45 46 47"

mkdir -p logs
echo "=== [$(date)] R12 START: combined_cap s45/s46/s47 (düzeltmeli protokol) + eval + 6-seed significance ===" | tee -a "$LOG"

# --- Yorumlayıcı: torch'u olan python3 (miniforge'da torch YOK; /opt/homebrew'de var) ---
PY="$(command -v python3 || true)"
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  PY=/opt/homebrew/bin/python3
fi
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  echo "=== [$(date)] FATAL: torch'u import edebilen python bulunamadı ===" | tee -a "$LOG"
  exit 1
fi
TORCH_INFO=$("$PY" -c 'import torch, sys; print("torch " + torch.__version__ + " py " + sys.version.split()[0])')
echo "interpreter: $PY ($TORCH_INFO)" | tee -a "$LOG"

# --- Pin: MPS tek + code state + test kapısı + disk (run_r10_s44_fixed.sh deseni) ---
# NOT: macOS pgrep'te -a YOK (Linux procps bayrağı) → şablonun 'pgrep -af'i sessiz no-op;
# burada macOS-uyumlu 'pgrep -fl' kullanılıyor (PID + komut satırı listeler).
if pgrep -fl '[t]rain_|[e]val_' | tee -a "$LOG"; then
  echo "MPS busy: train_/eval_ süreci bulundu; kuyruk başlamıyor (MPS tek)." | tee -a "$LOG"
  exit 1
fi
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py hybridgate/gate.py hybridgate/run_eval.py \
  hybridgate/significance_3seed.py training/shell/run_r12_seeds454647.sh | tee -a "$LOG"
"$PY" -m pytest contextcloud/tests/test_ego_trace.py \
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

# --- MPS sağlık kapısı (2026-12-13 Metal crash dersi): küçük matris-op testi.
# 1. koşu (08:59) Metal "command buffer exited with error status" + "non-finite
# loss (0.0000)" skip döngüsüyle düştü; hasta GPU'da 50 epoch boyunca saatleri
# boşuna doldurmamak için burada net mesajla dur.
MPS_OUT=$("$PY" -c "import torch, math
x = torch.randn(64, 64, device='mps')
y = float((x @ x).sum())
assert math.isfinite(y), 'non-finite MPS output'
print('MPS saglik OK (op=' + str(round(y, 3)) + ')')" 2>&1)
MPS_RC=$?
echo "$MPS_OUT" | tail -3 | tee -a "$LOG"
if [ "$MPS_RC" -ne 0 ]; then
  echo "=== [$(date)] MPS saglik kapisi FAILED — Metal/GPU sici; kuyruk durdu ===" | tee -a "$LOG"
  exit 1
fi

# --- Koşu fonksiyonu: BPE kopyala+doğrula → train → test (append-only log) ---
# Başarısızlıkta exit ETMEZ: sonraki seed'e geçer, FAILED'a yazar (2 günlük kuyrukta
# tek seed'in geçici sorunu tüm maratonu öldürmesin diye).
run_arm() {
  local seed=$1 step=$2
  local dir="$ROOT_DIR/combined_cap_s${seed}_fixed"
  local runlog="logs/run_r12_combined_cap_s${seed}_fixed.log"
  if compgen -G "$dir/*_best.pt" > /dev/null; then
    echo "=== [$(date)] ${step}/7: combined_cap s${seed} ATLANDI (best ckpt zaten var) ===" | tee -a "$LOG"
    return 0
  fi
  mkdir -p "$dir"
  cp "$BPE_SRC" "$dir/wiki_bpe.json"
  if ! cmp -s "$BPE_SRC" "$dir/wiki_bpe.json"; then
    echo "=== [$(date)] BPE kopyalama doğrulaması FAILED (combined_cap_s${seed}) ===" | tee -a "$LOG"
    return 1
  fi
  echo "=== [$(date)] ${step}/7: combined_cap seed=${seed} eğitimi (düzeltmeli protokol) ===" | tee -a "$LOG"
  "$PY" -u training/train_wiki.py --step train --corpus "$CORPUS" --seed "$seed" \
    --save-dir "$dir/" $R4_ARGS $EGO_ARGS 2>&1 | tee -a "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] combined_cap s${seed} train FAILED ===" | tee -a "$LOG"
    return 1
  fi
  echo "=== [$(date)] ${step}/7: combined_cap seed=${seed} test (held-out PPL) ===" | tee -a "$LOG"
  "$PY" -u training/train_wiki.py --step test --corpus "$CORPUS" --max-texts 200000 \
    --seq-len 10 --batch 64 --seed "$seed" --save-dir "$dir/" \
    2>&1 | tee -a "$LOG" "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] combined_cap s${seed} test FAILED ===" | tee -a "$LOG"
    return 1
  fi
  return 0
}

# --- Eval fonksiyonu: pure + gated_full (CPU-only; tag deseni: r12sNNsplitNN) ---
# --index-size 159888 = tam train split (int(199860*0.8); her seed'de aynı boyut,
# farklı cümleler; run_eval.py min(index_size, len(train)) ile ayrıca kırpar).
eval_seed() {
  local seed=$1 step=$2
  local dir="$ROOT_DIR/combined_cap_s${seed}_fixed"
  if ! compgen -G "$dir/*_best.pt" > /dev/null; then
    echo "=== [$(date)] ${step}/7: s${seed} eval ATLANDI (best ckpt yok) ===" | tee -a "$LOG"
    return 0
  fi
  echo "=== [$(date)] ${step}/7: s${seed} hybridgate eval (CPU-only: pure + gated_full 159888) ===" | tee -a "$LOG"
  "$PY" -u hybridgate/run_eval.py --mode pure --tag "pure_r12s${seed}split${seed}" \
    --ckpt-dir "$dir" --split-seed "$seed" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] s${seed} pure eval FAILED ===" | tee -a "$LOG"
    return 1
  fi
  "$PY" -u hybridgate/run_eval.py --mode gated --tag "gated_full_r12s${seed}split${seed}" \
    --index-size 159888 --ckpt-dir "$dir" --split-seed "$seed" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] s${seed} gated_full eval FAILED ===" | tee -a "$LOG"
    return 1
  fi
  return 0
}

FAILED=""
step=0
for seed in $SEEDS; do
  step=$((step + 1))
  run_arm "$seed" "$step" || FAILED="$FAILED train:s$seed"
  step=$((step + 1))
  eval_seed "$seed" "$step" || FAILED="$FAILED eval:s$seed"
done

# --- 6-seed significance (CPU-only; s45/46/47 metrics varsa analiz edilir, yoksa atlanır) ---
# Çıktı AYRI dosya: significance_6seed.json — doğrulanmış 3-seed artefaktı
# (significance_3seed.json) KORUNUR (append-only ruhu; §3.2).
step=$((step + 1))
echo "=== [$(date)] ${step}/7: 6-seed significance (42,43,44,45,46,47; CPU-only) ===" | tee -a "$LOG"
"$PY" -u hybridgate/significance_3seed.py --out hybridgate/results/significance_6seed.json 2>&1 | tee -a "$LOG"
SIG_RC=${PIPESTATUS[0]}

echo "=== [$(date)] R12 SONU — başarısızlık:${FAILED:- yok} significance_rc:${SIG_RC} ===" | tee -a "$LOG"
if [ -n "$FAILED" ] || [ "$SIG_RC" -ne 0 ]; then
  exit 1
fi
exit 0