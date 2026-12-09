"""indexscale testleri: split determinizmi, indeks boyutu parametresi,
sample dosyasının genmetrics parse uyumu. Hermetik — ağır corpus yüklenmez,
MPS/torch kullanılmaz (CPU sabit).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "genmetrics"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
