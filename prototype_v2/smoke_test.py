"""End-to-end smoke test (task section 5): 500 examples, 1 epoch.

Verifies the full pipeline: data -> encoder -> cloud -> T-step evolution ->
attractor decision -> all four metric groups (accuracy, OOD AUROC, ECE,
geometric query). Does NOT run the full training (that is the experiment
agent's job).

Usage (from repo root): python3 prototype_v2/smoke_test.py
"""
from __future__ import annotations

import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prototype_v2 import data as data_mod  # noqa: E402
from prototype_v2.config import Config  # noqa: E402
from prototype_v2.evaluate import (  # noqa: E402
    OODDataset,
    collect_geo,
    geometric_query_eval,
    ood_scores,
    ood_thresholds,
)
from prototype_v2.metrics import accuracy, auroc, expected_calibration_error  # noqa: E402
from prototype_v2.model import GeometricConvergenceSystem, geometric_loss  # noqa: E402
from prototype_v2.train import get_device, log_line  # noqa: E402


def main() -> int:
    cfg = replace(Config(), n_train=500, n_val=200, n_test=200, max_epochs=1, patience=1)
    device = get_device()
    tag = "prototype_v2_sst2_smoke500"
    log_line(f"=== {tag} SMOKE start (device={device}) ===")

    train_ds, val_ds, test_ds, vocab = data_mod.load_data(cfg)
    model = GeometricConvergenceSystem(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log_line(
        f"{tag} params={n_params} train={len(train_ds)} val={len(val_ds)} "
        f"test={len(test_ds)} vocab={len(vocab)}"
    )

    # --- 1 epoch of training (data -> encoder -> cloud -> T-step evolution -> decision) ---
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    model.train()
    last_loss = float("nan")
    for ids, mask, labels in DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        out = model(ids, mask)
        loss = geometric_loss(out, labels, cfg.alpha, cfg.beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    log_line(f"{tag} 1 epoch done, last loss={last_loss:.4f}")

    # --- metric group 1: test accuracy ---
    ks, confs, sigmas, dmins, labs = collect_geo(model, test_ds, device)
    acc = accuracy(ks, labs)

    # --- metric group 2: OOD AUROC (shuffle + replace corruptions, offline) ---
    thr_s, thr_d = ood_thresholds(model, val_ds, device, cfg)
    rng = random.Random(42)
    items = []
    for i in range(100):
        ids, mask, _ = test_ds[i]
        items.append((data_mod.corrupt_shuffle(ids, mask, rng), mask))
    for i in range(100):
        ids, mask, _ = test_ds[len(test_ds) - 1 - i]
        items.append((data_mod.corrupt_replace(ids, mask, len(vocab), rng, frac=0.3), mask))
    ood_ds = OODDataset(items)
    id_sc = ood_scores(model, test_ds, device, thr_s, thr_d)
    ood_sc = ood_scores(model, ood_ds, device, thr_s, thr_d)
    a = auroc(
        np.concatenate([id_sc, ood_sc]),
        np.concatenate([np.zeros(len(id_sc)), np.ones(len(ood_sc))]),
    )

    # --- metric group 3: ECE (spec confidence vs correctness) ---
    ece = expected_calibration_error(confs, ks == labs)

    # --- metric group 4: geometric query (spec section E) on 20 examples ---
    q = geometric_query_eval(model, test_ds, cfg, device, max_examples=20)

    ok = (
        np.isfinite(last_loss)
        and np.isfinite(a)
        and np.isfinite(ece)
        and bool(torch.isfinite(ks).all())
        and bool(torch.isfinite(confs).all())
        and q.get("n_examples", 0) > 0
    )
    log_line(
        f"{tag} SMOKE metrics: test_acc={acc:.4f} ood_auroc={a:.4f} ece={ece:.4f} "
        f"query(n={q.get('n_examples', 0)}): flip/rem={q.get('decision_flip_rate_per_removal', float('nan')):.4f} "
        f"var_inc/rem={q.get('variance_increase_rate_per_removal', float('nan')):.4f} "
        f"avg_critical={q.get('avg_critical_tokens_per_example', float('nan')):.2f}"
    )
    log_line(f"=== {tag} SMOKE {'PASS' if ok else 'FAIL'} ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
