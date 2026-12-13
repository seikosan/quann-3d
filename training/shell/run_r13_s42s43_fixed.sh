#!/bin/bash
# R13: HOMOJEN DÜZELTMELİ RERUN — combined_cap s42/s43 düzeltmeli protokol.
#   Kullanıcı kararı 2026-12-13: "homojen düzeltmeli rerun yapalım".
#   GEREKÇE: 3-seed significance tablosu protokol-karışık (s42/s43 clip'siz eski
#   protokol; s44_fixed + R12'nin s45/46/47'si düzeltmeli). Tam homojen n=6 için:
#   s42_fixed + s43_fixed (bu kuyruk) + s44_fixed + s45/46/47_fixed (R12) = 6 seed.
#   R12 script başlığındaki KAPSAM NOTU buraya işaret eder ("ayrıca kullanıcı
#   kararı gerekir") — karar verildi, bu kuyruk o kapsam.
#   ZAMAN: MPS tek → R12 bitmeden BAŞLAMAZ. R12'nin son satırı beklenir:
#   logs/run_r12_seeds454647.log içinde "R12 SONU" işaretçisi (max 8 gün, sonra FAIL).
#   Sonra: 2 eğitim (~15-18 saat/kol ≈ 30-36 saat MPS) + eval (CPU-only ~1 saat).
#   Düzeltmeli protokol = clip backward-sonrası (training/train_wiki.py:318-322) +
#   split-tohumu = model-tohumu (:188) — güncel kod --seed N ile otomatik verir.
#   HOMOGHEN SIGNIFICANCE: bu kuyrukta YOK — significance_3seed.py SEEDS konfigi
#   paralel oturumun hattı (R12 shasum ile mühürlüyor); s42_fixed/s43_fixed
#   metric'leri (pure_r13sNNsplitNN / gated_full_r13sNNsplitNN) hazır olunca
#   ayrı adımda birleştirilecek (DEVIR kaydı).
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

ROOT_DIR=checkpoints/r10_200k_d64
BPE_SRC="$ROOT_DIR/baseline_s42/wiki_bpe.json"
LOG=logs/run_r13_s42s43_fixed.log
R12_LOG=logs/run_r12_seeds454647.log
CORPUS=data/turkish_sentences.txt
R4_ARGS="--max-texts 200000 --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 --seq-len 10 --d-model 256 --d-cloud 512 --layers 4"
EGO_ARGS="--cloudlm-memory --ego-trace --ego-alpha 1.0 --ego-eta 0.05 --ego-p 2.0 --ego-threshold 0.5 --ego-trace-cap 0.5"
SEEDS="42 43"

mkdir -p logs
echo "=== [$(date)] R13 START: homojen düzeltmeli rerun — combined_cap s42/s43 (R12 işaretçisi bekleniyor) ===" | tee -a "$LOG"

# --- Yorumlayıcı: torch'u olan python3 (miniforge'da yok; /opt/homebrew'de var) ---
PY="$(command -v python3 || true)"
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  PY=/opt/homebrew/bin/python3
fi
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  echo "=== [$(date)] FATAL: torch'u import edebilen python bulunamadı ===" | tee -a "$LOG"
  exit 1
fi
echo "interpreter: $PY ($("$PY" -c 'import torch, sys; print("torch " + torch.__version__ + " py " + sys.version.split()[0])'))" | tee -a "$LOG"

# --- FAZ 1: R12 tamamlanma işaretçisi (MPS tek; max 8 gün) ---
WAITED=0
MAX_WAIT=691200   # 8 gün
while ! grep -q 'R12 SONU' "$R12_LOG" 2>/dev/null; do
  if [ "$WAITED" -ge "$MAX_WAIT" ]; then
    echo "=== [$(date)] FATAL: R12 işaretçisi 8 günde gelmedi ($R12_LOG) — R13 durdu ===" | tee -a "$LOG"
    exit 1
  fi
  if [ "$WAITED" -eq 0 ]; then
    echo "=== [$(date)] R12 'SONU' işaretçisi bekleniyor ($R12_LOG); kontrol aralığı 120s ===" | tee -a "$LOG"
  fi
  sleep 120
  WAITED=$((WAITED + 120))
done
echo "=== [$(date)] R12 işaretçisi görüldü (${WAITED}s beklendi) — eğitim kolu başlıyor ===" | tee -a "$LOG"

# --- FAZ 2: eğitim süreci kalmadığından emin ol (CPU eval'leri MPS'i tutmaz;
#      sadece train_ süreçleri beklenir; max 6 saat) ---
WAITED2=0
while pgrep -fl '[t]rain_' >/dev/null 2>&1; do
  if [ "$WAITED2" -ge 21600 ]; then
    echo "=== [$(date)] FATAL: 6 saattir train_ süreci var — R13 durdu ===" | tee -a "$LOG"
    exit 1
  fi
  sleep 60
  WAITED2=$((WAITED2 + 60))
done

# --- Pin: code state + test kapısı + disk (R12 deseni; MPS-sağlık kapısı dahil) ---
git rev-parse HEAD | tee -a "$LOG"
shasum -a 256 training/train_wiki.py contextcloud/memory_bank.py \
  cloudlm/model_memory.py hybridgate/gate.py hybridgate/run_eval.py \
  training/shell/run_r13_s42s43_fixed.sh | tee -a "$LOG"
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

# --- Koşu fonksiyonu: BPE kopyala+doğrula → train → test (R12 deseni; başarısızlık
#      bir sonraki seed'i öldürmez, FAILED'a yazılır) ---
run_arm() {
  local seed=$1 step=$2
  local dir="$ROOT_DIR/combined_cap_s${seed}_fixed"
  local runlog="logs/run_r13_combined_cap_s${seed}_fixed.log"
  if compgen -G "$dir/*_best.pt" > /dev/null; then
    echo "=== [$(date)] ${step}/4: combined_cap s${seed} ATLANDI (best ckpt zaten var) ===" | tee -a "$LOG"
    return 0
  fi
  mkdir -p "$dir"
  cp "$BPE_SRC" "$dir/wiki_bpe.json"
  if ! cmp -s "$BPE_SRC" "$dir/wiki_bpe.json"; then
    echo "=== [$(date)] BPE kopyalama doğrulaması FAILED (combined_cap_s${seed}) ===" | tee -a "$LOG"
    return 1
  fi
  echo "=== [$(date)] ${step}/4: combined_cap seed=${seed} eğitimi (düzeltmeli protokol) ===" | tee -a "$LOG"
  "$PY" -u training/train_wiki.py --step train --corpus "$CORPUS" --seed "$seed" \
    --save-dir "$dir/" $R4_ARGS $EGO_ARGS 2>&1 | tee -a "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] combined_cap s${seed} train FAILED ===" | tee -a "$LOG"
    return 1
  fi
  echo "=== [$(date)] ${step}/4: combined_cap seed=${seed} test (held-out PPL) ===" | tee -a "$LOG"
  "$PY" -u training/train_wiki.py --step test --corpus "$CORPUS" --max-texts 200000 \
    --seq-len 10 --batch 64 --seed "$seed" --save-dir "$dir/" \
    2>&1 | tee -a "$LOG" "$runlog"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] combined_cap s${seed} test FAILED ===" | tee -a "$LOG"
    return 1
  fi
  return 0
}

# --- Eval: pure + gated_full (CPU-only; indeks 159888 = tam train split) ---
eval_seed() {
  local seed=$1 step=$2
  local dir="$ROOT_DIR/combined_cap_s${seed}_fixed"
  if ! compgen -G "$dir/*_best.pt" > /dev/null; then
    echo "=== [$(date)] ${step}/4: s${seed} eval ATLANDI (best ckpt yok) ===" | tee -a "$LOG"
    return 0
  fi
  echo "=== [$(date)] ${step}/4: s${seed} hybridgate eval (CPU-only: pure + gated_full 159888) ===" | tee -a "$LOG"
  "$PY" -u hybridgate/run_eval.py --mode pure --tag "pure_r13s${seed}split${seed}" \
    --ckpt-dir "$dir" --split-seed "$seed" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "=== [$(date)] s${seed} pure eval FAILED ===" | tee -a "$LOG"
    return 1
  fi
  "$PY" -u hybridgate/run_eval.py --mode gated --tag "gated_full_r13s${seed}split${seed}" \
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

echo "=== [$(date)] R13 SONU — başarısızlık:${FAILED:- yok}; homojen significance için metric'ler: logs/metrics_hybridgate_{pure,gated_full}_r13s{42,43}split{42,43}.json ===" | tee -a "$LOG"
if [ -n "$FAILED" ]; then
  exit 1
fi
exit 0