#!/usr/bin/env python3
"""Build figures_contact_sheet.png from FIG_1..FIG_10 (2 columns x 5 rows).

Usage:  python3 patentson/v2/make_contact_sheet.py
"""
from __future__ import annotations

import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures_contact_sheet.png")
COLS, ROWS = 2, 5
MARGIN, GAP = 20, 16


def main() -> None:
    paths = [os.path.join(HERE, f"FIG_{i}.png") for i in range(1, 11)]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f"eksik figür: {p}")
    ims = [Image.open(p).convert("RGB") for p in paths]
    # scale each to a common target height (keep aspect)
    target_h = 600
    scaled = []
    for im in ims:
        w, h = im.size
        nw = max(1, round(w * target_h / h))
        scaled.append(im.resize((nw, target_h), Image.LANCZOS))
    col_w = max(im.size[0] for im in scaled[:COLS])
    col_w = max(col_w, max(im.size[0] for im in scaled[COLS:]))
    row_h = [max(scaled[r * COLS + c].size[1] for c in range(COLS)) for r in range(ROWS)]
    width = MARGIN * 2 + col_w * COLS + GAP * (COLS - 1)
    height = MARGIN * 2 + sum(row_h) + GAP * (ROWS - 1)
    sheet = Image.new("RGB", (width, height), "white")
    y = MARGIN
    for r in range(ROWS):
        x = MARGIN
        for c in range(COLS):
            im = scaled[r * COLS + c]
            sheet.paste(im, (x, y + (row_h[r] - im.size[1]) // 2))
            x += col_w + GAP
        y += row_h[r] + GAP
    sheet.save(OUT)
    print(f"yazildi: {OUT} ({width}x{height})")


if __name__ == "__main__":
    main()
