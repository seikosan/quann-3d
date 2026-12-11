#!/bin/bash
# R10 baseline s44 ENDPOINT OLCUMU (Secenek B, kullanici karari 2026-12-11).
#   Baglam: O1 probe (logs/run_o1_probe_s44.log vs logs/run_r10_baseline_s44.log,
#   ep1-3 loss: 6.6711/5.8224/5.3810 vs 6.7215/5.8898/5.4654) clip duzeltmesinin
#   egitim dinamiğini degistirdigini gosterdi — s42/s43 clip'siz kosmustu.
#   Bu kosu: baseline s44 duzeltmeli protokolle SIFIRDAN. Test PPL eski s42/s43
#   baseline ile kiyastlanir (85.41 / 84.94; logs/run_r10_baseline_s42.log:99,
#   logs/run_r10_baseline_s43.log:81): seed bandi icindeyse protokol etkisi
#   gurultu altinda → kuyruk duzeltmeli kodla surdurulur (caveat belgelenir);
#   disindaysa tam rerun karari.
#   Protokol run_r10_seeds4344.sh baseline kolusu ile birebir (R4 arguman +
#   200K/50ep + ortak BPE). Olumu bulan kosunun directory'si (baseline_s44/)
#   oldugu gibi kalir — ep1-24 checkpoint'leri eski protokol, kanit.
cd "$(dirname "$0")/../.."  # repo root
set -o pipefail

DIR=checkpoints/r10_200k_d64/baseline_s44_fixed
BPE_SRC=checkpoints/r10_200k_d64/baseline_s42/wiki_bpe.json
LOG=logs/run_r10_baseline_s44_fixed.log
CORPUS=data/turkish_sentences.txt

mkdir -p logs "$DIR"
cp "$BPE_SRC" "$DIR/wiki_bpe.json"
if ! cmp -s "$BPE_SRC" "$DIR/wiki_bpe.json"; then
  echo "=== [$(date)] BPE kopyalama FAILED — durdu ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 1/2: baseline s44_fixed egitimi (duzeltmeli protokol, 200K/50ep) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py --step train --corpus "$CORPUS" --seed 44 \
  --save-dir "$DIR/" --max-texts 200000 --d-dim 64 --epochs 50 --batch 64 --lr 2e-4 \
  --seq-len 10 --d-model 256 --d-cloud 512 --layers 4 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] baseline s44_fixed TRAIN FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] 2/2: baseline s44_fixed test (held-out PPL) ===" | tee -a "$LOG"
python3 -u training/train_wiki.py --step test --corpus "$CORPUS" --max-texts 200000 \
  --seq-len 10 --batch 64 --seed 44 --save-dir "$DIR/" 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "=== [$(date)] baseline s44_fixed TEST FAILED ===" | tee -a "$LOG"
  exit 1
fi

echo "=== [$(date)] BASELINE S44_FIXED COMPLETE ===" | tee -a "$LOG"
