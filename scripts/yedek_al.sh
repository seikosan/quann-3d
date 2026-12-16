#!/bin/bash
# quann-3d -> /Volumes/SSD-EXT artımlı (incremental) yedek. Tek komut: bash scripts/yedek_al.sh
# Guvenli: --delete YOK (kaynaktan silinen dosya yedekte kalir — temizlik archiver isidir).
# Her kosuda logs/yedek_al.log'a baslangic/bitis damgasi + rsync rc + boyut/dfs output yazar.
set -uo pipefail
SRC="${HOME}/Documents/quann-3d/"
DEST="/Volumes/SSD-EXT/quann-3d-yedek/"
DISK="/Volumes/SSD-EXT"
LOG="${HOME}/Documents/quann-3d/logs/yedek_al.log"
if [ ! -d "$DISK" ]; then
  echo "[$(date '+%F %T')] HATA: $DISK yok — dis disk takili mi?" | tee -a "$LOG"
  exit 1
fi
mkdir -p "$DEST"
echo "=== [$(date '+%F %T')] YEDEK BASLADI -> $DEST ===" | tee -a "$LOG"
rsync -a "$SRC" "$DEST" 2>>"$LOG"
RC=$?
echo "=== [$(date '+%F %T')] YEDEK BITTI (rsync rc=$RC) ===" | tee -a "$LOG"
du -sh "$DEST" 2>/dev/null | tee -a "$LOG"
df -h "$DISK" 2>/dev/null | tail -1 | tee -a "$LOG"
exit $RC