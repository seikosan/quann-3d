"""Training for the v2 prototype (geometric system and softmax baseline).

Usage (from repo root):
  python3 prototype_v2/train.py --model geo
  python3 prototype_v2/train.py --model baseline

Standard backprop with Adam (spec [0174]-[0175]); early stopping on val
accuracy (task constraint). Log (append-only, AGENTS.md §11):
``logs/run_prototype_v2_sst2.log``. Checkpoints:
``prototype_v2/checkpoints/<run_tag>/`` (repo naming rule AGENTS.md §3.2).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prototype_v2 import data as data_mod  # noqa: E402
from prototype_v2.config import Config  # noqa: E402
from prototype_v2.model import (  # noqa: E402
    BaselineSoftmax,
    GeometricConvergenceSystem,
    geometric_loss,
)

LOG_PATH = ROOT / "logs" / "run_prototype_v2_sst2.log"


def get_device() -> torch.device:
    """MPS if available, else CPU (single Apple GPU constraint)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def log_line(msg: str) -> None:
    """Print and append one line to the run log (append-only, AGENTS.md §3.3)."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def run_tag_for(kind: str, cfg: Config) -> str:
    """Checkpoint/log tag: <model>_<corpus>_<config> (AGENTS.md §3.2)."""
    return cfg.tag + ("_baseline" if kind == "baseline" else "")


def evaluate(model: torch.nn.Module, ds, device: torch.device) -> float:
    """Accuracy of a model (geo or baseline) on a dataset (eval mode, no grad)."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for ids, mask, labels in DataLoader(ds, batch_size=128):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            if isinstance(model, GeometricConvergenceSystem):
                pred = model(ids, mask).k_star
            else:
                pred = model(ids, mask).argmax(dim=-1)
            correct += int((pred == labels).sum().item())
            total += labels.numel()
    return 0.0 if total == 0 else correct / total


def train_one(
    model: torch.nn.Module,
    cfg: Config,
    train_ds,
    val_ds,
    device: torch.device,
    run_tag: str,
    vocab: dict[str, int],
) -> dict:
    """Train with Adam + early stopping on val accuracy.

    Returns:
        Dict with best_val_acc, best_epoch, per-epoch history.
    """
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ckpt_dir = ROOT / "prototype_v2" / "checkpoints" / run_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_acc, best_epoch, bad = -1.0, 0, 0
    history: list[dict] = []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        gen = torch.Generator().manual_seed(cfg.seed + epoch)
        loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=gen)
        loss_sum = correct = total = 0
        t0 = time.time()
        for ids, mask, labels in loader:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            if isinstance(model, GeometricConvergenceSystem):
                out = model(ids, mask)
                loss = geometric_loss(out, labels, cfg.alpha, cfg.beta)
                pred = out.k_star
            else:
                logits = model(ids, mask)
                loss = torch.nn.functional.cross_entropy(logits, labels)
                pred = logits.argmax(dim=-1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.item()) * labels.numel()
            correct += int((pred == labels).sum().item())
            total += labels.numel()
        train_acc = correct / max(total, 1)
        val_acc = evaluate(model, val_ds, device)
        dt = time.time() - t0
        log_line(
            f"{run_tag} epoch {epoch}/{cfg.max_epochs}: "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} "
            f"train_loss={loss_sum / max(total, 1):.4f} time={dt:.1f}s"
        )
        history.append({"epoch": epoch, "train_acc": train_acc, "val_acc": val_acc})
        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "vocab": vocab,
                    "epoch": epoch,
                    "val_acc": val_acc,
                },
                ckpt_dir / f"{run_tag}_best.pt",
            )
        else:
            bad += 1
            if bad >= cfg.patience:
                log_line(f"{run_tag} early stopping at epoch {epoch} (patience {cfg.patience})")
                break
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "vocab": vocab,
            "epoch": cfg.max_epochs,
            "val_acc": best_acc,
        },
        ckpt_dir / f"{run_tag}_last.pt",
    )
    # restore the best weights for downstream evaluation
    ckpt = torch.load(ckpt_dir / f"{run_tag}_best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    return {"best_val_acc": best_acc, "best_epoch": best_epoch, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["geo", "baseline"], default="geo")
    ap.add_argument("--epochs", type=int, default=None, help="override max_epochs")
    ap.add_argument("--n-train", type=int, default=None, help="override train subset size")
    args = ap.parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg = replace(cfg, max_epochs=args.epochs)
    if args.n_train is not None:
        cfg = replace(cfg, n_train=args.n_train)
    device = get_device()
    run_tag = run_tag_for(args.model, cfg)
    log_line(f"=== {run_tag} start (device={device}, model={args.model}) ===")
    log_line(f"{run_tag} config: {json.dumps(cfg.to_dict())}")

    train_ds, val_ds, test_ds, vocab = data_mod.load_data(cfg)
    model = (
        GeometricConvergenceSystem(cfg) if args.model == "geo" else BaselineSoftmax(cfg)
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log_line(
        f"{run_tag} params={n_params} train={len(train_ds)} val={len(val_ds)} "
        f"test={len(test_ds)} vocab={len(vocab)}"
    )

    result = train_one(model, cfg, train_ds, val_ds, device, run_tag, vocab)
    test_acc = evaluate(model, test_ds, device)
    log_line(
        f"{run_tag} DONE best_val_acc={result['best_val_acc']:.4f} "
        f"(epoch {result['best_epoch']}) test_acc={test_acc:.4f}"
    )

    out_dir = ROOT / "prototype_v2" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "model": args.model,
        "run_tag": run_tag,
        "config": cfg.to_dict(),
        "n_params": n_params,
        "test_acc": test_acc,
        **result,
    }
    (out_dir / f"train_{run_tag}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
