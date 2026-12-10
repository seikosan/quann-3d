#!/bin/bash
# wait_s43_and_eval.sh — R10 kuyruğundaki combined_cap s43 eğitimi + testi
# bitince ("TEST TAMAM"), hybridgate değerlendirmesini CPU'da koşar.
# Kullanıcı kararı 2026-12-09: s43 ckpt tekrarı (R11d sinyalinin tekrarı).
#
# DÜZELTME 2026-12-10: ilk koşu --split-seed vermedi → split seed=42 sabit
# kaldı; oysa s43 model seed=43 split'te eğitildi (train_wiki.py:190
# args.seed). Seed-42 test diliminin %79,7'si s43'ün train verisiydi →
# pure 38.31 artefaktı (gerçek: R10 test 85.03). Şimdi --split-seed 43 +
# *_s43split43 etiketleri; kontamine çıktılar *_INVALID-split42 olarak
# karantinada. PROTOKOL: split tohumu = modelin eğitim tohumu.
#
# Protokol `run_hybridgate.sh` ile birebir aynı (pure / gated 50K /
# gated tam-train); fark: --ckpt-dir combined_cap_s43 + --split-seed 43.
# CPU-ONLY: MPS'e dokunmaz — R10 kuyruğu paralel koşmaya devam eder.
#
# Çıktı: logs/run_hybridgate_s43_driver.log (append-only)
set -u
cd "$(dirname "$0")/../.." || exit 2

S43_LOG="logs/run_r10_combined_cap_s43.log"
DRIVER="logs/run_hybridgate_s43_driver.log"
CKPT="checkpoints/r10_200k_d64/combined_cap_s43"
INTERVAL=120
MAX_HOURS=36   # güvenlik valfi (s42 50 epoch ≈ 14.25 saat sürmüştü)

header() { echo "=== [$(date '+%Y-%m-%d %H:%M')] $1 ===" | tee -a "$DRIVER"; }

header "s43 bekleyicisi başladı: $S43_LOG içinde 'TEST TAMAM' bekleniyor (tarama ${INTERVAL}s, valf ${MAX_HOURS} saat)"

WAITED=0
until grep -q "TEST TAMAM" "$S43_LOG" 2>/dev/null; do
  sleep "$INTERVAL"
  WAITED=$((WAITED + INTERVAL))
  if [ "$WAITED" -ge $((MAX_HOURS * 3600)) ]; then
    header "GÜVENLİK VALFİ: ${MAX_HOURS} saat doldu, s43 henüz bitmedi — çıkılıyor (rc=1)"
    exit 1
  fi
done

header "s43 eğitimi+testi TAMAM — çapraz kontrol: R10'un kendi test PPL'i"
grep "Test PPL" "$S43_LOG" | tail -1 | tee -a "$DRIVER"

header "1/3: PURE taban (s43 ckpt, split-seed 43, tüm test, CPU)"
python3 -u hybridgate/run_eval.py --mode pure --tag pure_r10s43split43 \
    --ckpt-dir "$CKPT" --split-seed 43 2>&1 | tee -a "$DRIVER"
[ "${PIPESTATUS[0]}" -ne 0 ] && { header "PURE fazı başarısız"; exit 1; }

header "2/3: GATED indeks=50K cümle (VAL'de τ/λ seçimi → TEST tek evaluation)"
python3 -u hybridgate/run_eval.py --mode gated --tag gated_50k_s43split43 \
    --index-size 50000 --ckpt-dir "$CKPT" --split-seed 43 2>&1 | tee -a "$DRIVER"
[ "${PIPESTATUS[0]}" -ne 0 ] && { header "GATED-50K fazı başarısız"; exit 1; }

header "3/3: GATED indeks=tam train (159888 cümle; VAL'de τ/λ seçimi)"
python3 -u hybridgate/run_eval.py --mode gated --tag gated_full_s43split43 \
    --index-size 159888 --ckpt-dir "$CKPT" --split-seed 43 2>&1 | tee -a "$DRIVER"
[ "${PIPESTATUS[0]}" -ne 0 ] && { header "GATED-FULL fazı başarısız"; exit 1; }

header "s43 değerlendirmesi TAMAM: logs/metrics_hybridgate_{pure_r10s43split43,gated_50k_s43split43,gated_full_s43split43}.json"
