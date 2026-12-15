#!/usr/bin/env bash
# R13 significance birleştirme — PARALEL OTURUMUN R13 kuyruğu
#   (training/shell/run_r13_s42s43_fixed.sh, 13 Ara 13:15'te başlatılmış;
#   s42/s43 düzeltmeli yeniden eğitim + hybridgate eval) "R13 SONU" işaretçisiyle
#   bitince + 4 adet r13 metrics JSON oluşunca → homojen konfig yazar →
#   significance_3seed.py --config → significance_6seed_homogeneous.json.
#   GEREKÇE: diğer kuyruğun başlığı — "HOMOJEN SIGNIFICANCE: bu kuyrukta YOK ...
#   ayrı adımda birleştirilecek (DEVIR kaydı)" — birleştirme hattı bu kuyruk
#   (kullanıcı 2026-12-15: "hepsini sırayla yap" → madde (2)).
#   Karışık protokol JSON'u (significance_6seed.json) KORUNUR — çıktı AYRI dosya.
#   İDEMPOTENT: çıktı JSON zaten varsa hiçbir şey yapmaz (çift koşum yok).
#   CPU-only — MPS'e dokunmaz. Maks bekleme 10 gün (sonra FAIL).
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

LOG=logs/run_r13_significance_wait.log
R13_LOG=logs/run_r13_s42s43_fixed.log
OUT=hybridgate/results/significance_6seed_homogeneous.json
CFG=hybridgate/results/seeds_r13_homogeneous.json

mkdir -p logs
echo "=== [$(date)] R13-SIG bekleme kuyruğu başladı (işaret: '$R13_LOG' içinde 'R13 SONU') ===" | tee -a "$LOG"

if [ -f "$OUT" ]; then
  echo "=== [$(date)] çıktı zaten var ($OUT) — yapılacak iş yok (idempotent) ===" | tee -a "$LOG"
  exit 0
fi

# --- Yorumlayıcı: numpy olan python3 (R12/R13 deseni) ---
PY="$(command -v python3 || true)"
if ! "$PY" -c "import numpy" >/dev/null 2>&1; then
  PY=/opt/homebrew/bin/python3
fi
if ! "$PY" -c "import numpy" >/dev/null 2>&1; then
  echo "=== [$(date)] FATAL: numpy'suz python bulunamadı ===" | tee -a "$LOG"
  exit 1
fi

# --- FAZ 1: R13 SONU işaretçisi (max 10 gün; 120s yoklama) ---
WAITED=0
MAX_WAIT=864000
while ! grep -q 'R13 SONU' "$R13_LOG" 2>/dev/null; do
  if [ "$WAITED" -ge "$MAX_WAIT" ]; then
    echo "=== [$(date)] FATAL: R13 işaretçisi 10 günde gelmedi — bekleme kuyruğu durdu ===" | tee -a "$LOG"
    exit 1
  fi
  if [ "$WAITED" -eq 0 ]; then
    echo "=== [$(date)] R13 'SONU' işaretçisi bekleniyor (120s yoklama) ===" | tee -a "$LOG"
  fi
  sleep 120
  WAITED=$((WAITED + 120))
done
echo "=== [$(date)] R13 işaretçisi görüldü (${WAITED}s bekledi) — metrics kontrolü ===" | tee -a "$LOG"

# --- FAZ 2: 4 r13 metrics JSON (yok = diğer kuyruğun eval'i başarısız/eksik) ---
MISSING=""
for f in logs/metrics_hybridgate_pure_r13s42split42.json \
         logs/metrics_hybridgate_gated_full_r13s42split42.json \
         logs/metrics_hybridgate_pure_r13s43split43.json \
         logs/metrics_hybridgate_gated_full_r13s43split43.json; do
  if [ ! -f "$f" ]; then MISSING="$MISSING $f"; fi
done
if [ -n "$MISSING" ]; then
  echo "=== [$(date)] FATAL: metrics eksik:$MISSING — diğer kuyruğun eval fazı tamamlanmamış; significance koşulsuz durdu ===" | tee -a "$LOG"
  exit 1
fi

# --- Konfig: s42/43 = r13 (yeni düzeltmeli), s44-47 = mevcut metrics ---
cat > "$CFG" <<'EOF'
[
  {"seed": 42, "split_seed": 42,
   "ckpt": "checkpoints/r10_200k_d64/combined_cap_s42_fixed",
   "gated_metrics": "logs/metrics_hybridgate_gated_full_r13s42split42.json",
   "pure_metrics": "logs/metrics_hybridgate_pure_r13s42split42.json"},
  {"seed": 43, "split_seed": 43,
   "ckpt": "checkpoints/r10_200k_d64/combined_cap_s43_fixed",
   "gated_metrics": "logs/metrics_hybridgate_gated_full_r13s43split43.json",
   "pure_metrics": "logs/metrics_hybridgate_pure_r13s43split43.json"},
  {"seed": 44, "split_seed": 44,
   "ckpt": "checkpoints/r10_200k_d64/combined_cap_s44_fixed",
   "gated_metrics": "logs/metrics_hybridgate_gated_full_s44split44.json",
   "pure_metrics": "logs/metrics_hybridgate_pure_r10s44split44.json"},
  {"seed": 45, "split_seed": 45,
   "ckpt": "checkpoints/r10_200k_d64/combined_cap_s45_fixed",
   "gated_metrics": "logs/metrics_hybridgate_gated_full_r12s45split45.json",
   "pure_metrics": "logs/metrics_hybridgate_pure_r12s45split45.json"},
  {"seed": 46, "split_seed": 46,
   "ckpt": "checkpoints/r10_200k_d64/combined_cap_s46_fixed",
   "gated_metrics": "logs/metrics_hybridgate_gated_full_r12s46split46.json",
   "pure_metrics": "logs/metrics_hybridgate_pure_r12s46split46.json"},
  {"seed": 47, "split_seed": 47,
   "ckpt": "checkpoints/r10_200k_d64/combined_cap_s47_fixed",
   "gated_metrics": "logs/metrics_hybridgate_gated_full_r12s47split47.json",
   "pure_metrics": "logs/metrics_hybridgate_pure_r12s47split47.json"}
]
EOF

echo "=== [$(date)] homojen 6-seed significance koşiliyor (--config $CFG → $OUT) ===" | tee -a "$LOG"
"$PY" -u hybridgate/significance_3seed.py --config "$CFG" --out "$OUT" 2>&1 | tee -a "$LOG"
SIG_RC=${PIPESTATUS[0]}

echo "=== [$(date)] R13-SIG BİTTİ significance_rc:${SIG_RC} ===" | tee -a "$LOG"
exit "$SIG_RC"