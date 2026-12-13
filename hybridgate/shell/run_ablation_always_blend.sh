#!/bin/bash
# Sabit-lambda (daima-harmanla) DİYAGNOSTİK ablation — patent değerlendirmesinin
# tespit ettiği boşluk: docs/patent/ENTROPI_GATE_PATENT_DEGERLENDIRME.md
# ("gate_rate ~0.80 → etki büyük ölçüde harmanlamadan (sabit-λ ablation
# KOŞULMADI — çıkarım)"). Soru: kapı, harmanlamaya karşın ne katkıyor?
#
# Tasarım: τ=-1 (tüm tokenlar harmanlanır — kapı seçiciliği YOK), λ VAL-secili
# değerle aynı (0.3), indeks kayıtlı gated-full koşularıyla birebir (159888 —
# samples header'ları: s42/s43/s44 üçünde de index_size=159888, τ=1.5, λ=0.3).
# Protokol: diyagnostik kol — ANA iddia VAL-secili τ/λ ile kalır (kapalı kol);
# TEST her ckpt için TEK koşu. Karşılaştırma (kayıtlı gated-full TEST PPL):
# s42 68.03 / s43 67.98 / s44 67.03 (pure: 84.39 / 85.03 / 83.06).
# CPU-only: MPS'e dokunmaz (R12 kuyruğu paralel sürer).
# Interpreter: /opt/homebrew/bin/python3 (miniforge base'de pandas yok — DEVIR notu).
cd "$(dirname "$0")/../.."
set -o pipefail

PYBIN="${PYBIN:-/opt/homebrew/bin/python3}"
LOG=logs/run_hybridgate_ablation_alwaysblend.log
mkdir -p logs

echo "=== [$(date '+%F %T')] ABLATION ZİNCİRİ BAŞLADI (s44 → s43 → s42; τ=-1, λ=0.3, index 159888) ===" | tee -a "$LOG"

run_one() {
  local seed=$1 ckpt=$2 split=$3
  echo "=== [$(date '+%F %T')] ablation always-blend seed=$seed (split=$split, ckpt=$ckpt) ===" | tee -a "$LOG"
  "$PYBIN" -u hybridgate/run_eval.py --mode gated \
    --tag "ablation_alwaysblend_s${seed}split${split}" \
    --index-size 159888 --ckpt-dir "$ckpt" --split-seed "$split" \
    --force-tau=-1.0 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "=== [$(date '+%F %T')] seed=$seed FAILED (rc=$rc) — zincir durdu ===" | tee -a "$LOG"
    exit 1
  fi
}

run_one 44 checkpoints/r10_200k_d64/combined_cap_s44_fixed 44
run_one 43 checkpoints/r10_200k_d64/combined_cap_s43 43
run_one 42 checkpoints/r10_200k_d64/combined_cap_s42 42

echo "=== [$(date '+%F %T')] ABLATION ZİNCİRİ TAMAM ===" | tee -a "$LOG"