"""Persistent diagnostic for the geometric-lookup degeneracy ([0286] note).

The [0286] interpretation sentence cited a session diagnostic ("3,024-position
test sample: 151 distinct words, true next word nearest in 1.1% of positions")
that had no persistent record (RESEARCH.md:22 "diag, bu oturum"). This script
regenerates the same measurement on the FULL WikiText-2 test split so every
number in the patent text has a file-backed record.

Usage (from repo root):
  python3 -u prototype_v2/lm/diag_lookup.py 2>&1 | tee logs/run_prototype_v2_lookup_diag.log

Writes ``prototype_v2/results/lm_lookup_diag.json``:
  * ``n_positions``: valid test positions measured (full split)
  * ``n_distinct_emitted``: distinct tokens the geometric lookup emits
  * ``vocab_size``: word-attractor store size (content words + <pad> + <unk>)
  * ``lookup_top1``: fraction of positions where emitted token == true next word
  * ``n_distinct_true``: distinct true next words in the test split
  * ``top_emitted``: the 10 most frequent emitted tokens (count, fraction)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from prototype_v2.train import get_device, log_line  # noqa: E402
from prototype_v2.lm import data as lm_data  # noqa: E402
from prototype_v2.lm.config import LMConfig  # noqa: E402
from prototype_v2.lm.evaluate import collect_geo_lookup, load_model  # noqa: E402

RESULTS_DIR = ROOT / "prototype_v2" / "results"


def main() -> None:
    cfg = LMConfig()
    device = get_device()
    log_line(f"=== {cfg.tag} lookup-diag start ===")

    _, _, test_ds, _ = lm_data.load_data(cfg)
    model, ckpt = load_model("geo", cfg, device)

    vocab_size = int(ckpt["model"]["store.word_attractors"].shape[0])
    toks, _, labs = collect_geo_lookup(model, test_ds, device)

    n_positions = int(toks.shape[0])
    n_distinct_emitted = int(torch.unique(toks).numel())
    lookup_top1 = float((toks == labs).float().mean())
    n_distinct_true = int(torch.unique(labs).numel())

    # Top-10 most frequent emitted tokens (degeneracy detail).
    values, counts = torch.unique(toks, return_counts=True)
    order = counts.argsort(descending=True)[:10]
    top_emitted = [
        {
            "token_id": int(values[i]),
            "count": int(counts[i]),
            "fraction": float(counts[i]) / n_positions,
        }
        for i in order.tolist()
    ]

    record = {
        "run_tag": cfg.tag,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(
            ROOT / "prototype_v2" / "checkpoints" / cfg.tag / f"{cfg.tag}_final.pt"
        ),
        "n_positions": n_positions,
        "n_distinct_emitted": n_distinct_emitted,
        "vocab_size": vocab_size,
        "lookup_top1": lookup_top1,
        "n_distinct_true": n_distinct_true,
        "top_emitted": top_emitted,
        "config": {"D": cfg.D, "T": cfg.T, "C": cfg.C, "max_len": cfg.max_len},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "lm_lookup_diag.json"
    out.write_text(json.dumps(record, indent=2))

    log_line(
        f"DIAG | n_positions={n_positions} distinct_emitted={n_distinct_emitted}"
        f"/{vocab_size} top1={lookup_top1:.4f} distinct_true={n_distinct_true}"
    )
    log_line(f"DIAG | record -> {out.relative_to(ROOT)}")
    log_line(f"=== {cfg.tag} lookup-diag done ===")


if __name__ == "__main__":
    main()
