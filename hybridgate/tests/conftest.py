"""hybridgate testleri: split determinizmi, kapı formülü, örnek dosyası
genmetrics parse uyumu. Hermetik — ağır corpus yüklenmez, MPS kullanılmaz
(CPU sabit; torch yalnız entropy/log_softmax için, device varsayılan CPU).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "genmetrics"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
