#!/bin/bash
# Doküman satır bütçesi (AGENTS.md §3.7): tüm *.md ≤200 satır.
# İstisna (formal teslimat): docs/patent/**, docs/paper_draft.md
# _archive/ hariç (bakımsız içerik). patent-cikti/ hariç: .gitignore'da
# tanımlı üretilmiş çıktı (patent hattı raporu), depo dokümanı değil
# (kullanıcı kararı 2026-11-19). patentson/ hariç: avukata giden formal
# patent teslimatı (v1+v2 başvuru dosyaları), §3.7 formal-teslimat istisnası (04 Ara).
# tabarena-bench/ hariç: untracked harici proje dizini (kendi AGENTS.md/skills'i var),
# bu deponun dokümanı değil (04 Ara).
cd "$(dirname "$0")/.." || exit 2
max=200
fail=0
while IFS= read -r f; do
  n=$(wc -l < "$f")
  if [ "$n" -gt "$max" ]; then
    echo "OVER $max: $f ($n lines)"
    fail=1
  fi
done < <(find . -name "*.md" \
  -not -path "./.git/*" \
  -not -path "./.opencode/node_modules/*" \
  -not -path "./_archive/*" \
  -not -path "./patent-cikti/*" \
  -not -path "./docs/patent/*" \
  -not -path "./patentson/*" \
  -not -path "./tabarena-bench/*" \
  -not -path "./docs/paper_draft.md")
if [ "$fail" -eq 1 ]; then
  echo "FAIL: doküman satır bütçesi aşıldı (AGENTS.md §3.7)"
  exit 1
fi
echo "OK: tüm *.md ≤ $max satır"
