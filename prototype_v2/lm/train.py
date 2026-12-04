"""3-phase training for the v2 prototype Experiment 2 (WikiText-2 LM).

Usage (from repo root):
  python3 prototype_v2/lm/train.py --model geo
  python3 prototype_v2/lm/train.py --model baseline

Phases (geometric model, claim 16 / [0230]):
  1. pretrain  -- hybrid loss with a PROXY geometric target pi(emb(target));
                  trains the encoder, word head, and point head.
  2. KMeans init -- collect predicted next-points Q, initialize the
                  hierarchical attractor store (frozen buffers).
  3. finetune  -- hybrid loss with the REAL store's word attractors.

Baseline: a standard causal transformer LM (same encoder, softmax head),
cross-entropy only, same epoch budget.

Log (append-only, AGENTS.md §11): ``logs/run_prototype_v2_wiki2.log``.
Checkpoints: ``prototype_v2/checkpoints/<run_tag>/`` (AGENTS.md §3.2).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from prototype_v2.train import get_device  # noqa: E402
from prototype_v2.lm import data as data_mod  # noqa: E402
from prototype_v2.lm.config import LMConfig  # noqa: E402
from prototype_v2.lm.model import BaselineLM, GeometricLM  # noqa: E402

LOG_PATH = ROOT / "logs" / "run_prototype_v2_wiki2.log"
CKPT_ROOT = ROOT / "prototype_v2" / "checkpoints"
RESULTS_DIR = ROOT / "prototype_v2" / "results"


def log_line(msg: str) -> None:
    """Print and append one line to the run log (append-only, AGENTS.md §3.3)."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def word_ce(model: torch.nn.Module, ids, mask, labels) -> torch.Tensor:
    """Mean cross-entropy of the word head over valid positions (for PPL)."""
    if isinstance(model, GeometricLM):
        h = model.encoder(ids, mask)
        logits = model.word_head(h)
    else:
        logits = model(ids, mask)
    V = logits.shape[-1]
    return F.cross_entropy(
        logits.reshape(-1, V), labels.reshape(-1), ignore_index=-100
    )


def evaluate_ppl(model: torch.nn.Module, ds, device: torch.device) -> float:
    """Perplexity = exp(mean cross-entropy) on a dataset (eval mode)."""
    model.eval()
    loss_sum = 0.0
    n_tokens = 0
    with torch.no_grad():
        for ids, mask, labels in DataLoader(ds, batch_size=128):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            ce = word_ce(model, ids, mask, labels)
            n_valid = int((labels != -100).sum())
            loss_sum += float(ce.item()) * n_valid
            n_tokens += n_valid
    mean_loss = loss_sum / max(n_tokens, 1)
    return math.exp(mean_loss)


def collect_next_points(
    model: GeometricLM, train_ds, cfg: LMConfig, device: torch.device, n_samples: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect predicted next-points Q and their targets (claim 16, [0230](1)-(2))."""
    model.eval()
    Q_list: list[torch.Tensor] = []
    t_list: list[torch.Tensor] = []
    with torch.no_grad():
        for ids, mask, labels in DataLoader(train_ds, batch_size=cfg.batch_size):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            p_next = model(ids, mask)  # (B, L, D)
            valid = labels != -100
            Q_list.append(p_next[valid].cpu())
            t_list.append(labels[valid].cpu())
            if sum(q.shape[0] for q in Q_list) >= n_samples:
                break
    Q = torch.cat(Q_list, dim=0)[:n_samples]
    targets = torch.cat(t_list, dim=0)[:n_samples]
    return Q, targets


def train_phase(
    model: torch.nn.Module,
    cfg: LMConfig,
    train_ds,
    val_ds,
    device: torch.device,
    run_tag: str,
    phase_name: str,
    use_store: bool,
    epochs: int,
    ckpt_name: str,
) -> dict:
    """Train one phase with Adam + early stopping on val PPL.

    Returns:
        Dict with best_val_ppl, best_epoch, per-epoch history. Restores the
        best weights into ``model`` on return.
    """
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ckpt_dir = CKPT_ROOT / run_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ppl, best_epoch, bad = float("inf"), 0, 0
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        gen = torch.Generator().manual_seed(cfg.seed + epoch)
        loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=gen)
        loss_sum = 0.0
        n_tokens = 0
        t0 = time.time()
        for ids, mask, labels in loader:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            if isinstance(model, GeometricLM):
                loss, _, _ = model(ids, mask, labels, use_store=use_store)
            else:
                logits = model(ids, mask)
                V = logits.shape[-1]
                loss = F.cross_entropy(
                    logits.reshape(-1, V), labels.reshape(-1), ignore_index=-100
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n_valid = int((labels != -100).sum())
            loss_sum += float(loss.item()) * n_valid
            n_tokens += n_valid
        train_loss = loss_sum / max(n_tokens, 1)
        val_ppl = evaluate_ppl(model, val_ds, device)
        dt = time.time() - t0
        log_line(
            f"{run_tag} [{phase_name}] epoch {epoch}/{epochs}: "
            f"train_loss={train_loss:.4f} val_ppl={val_ppl:.4f} time={dt:.1f}s"
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_ppl": val_ppl})
        if val_ppl < best_ppl:
            best_ppl, best_epoch, bad = val_ppl, epoch, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "vocab": None,  # vocab saved once at the end
                    "epoch": epoch,
                    "val_ppl": val_ppl,
                    "phase": phase_name,
                },
                ckpt_dir / ckpt_name,
            )
        else:
            bad += 1
            if bad >= cfg.patience:
                log_line(
                    f"{run_tag} [{phase_name}] early stopping at epoch {epoch} "
                    f"(patience {cfg.patience})"
                )
                break
    ckpt = torch.load(ckpt_dir / ckpt_name, map_location=device)
    model.load_state_dict(ckpt["model"])
    return {"best_val_ppl": best_ppl, "best_epoch": best_epoch, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["geo", "baseline"], default="geo")
    args = ap.parse_args()

    cfg = LMConfig()
    device = get_device()
    run_tag = cfg.tag + ("_baseline" if args.model == "baseline" else "")
    log_line(f"=== {run_tag} start (device={device}, model={args.model}) ===")
    log_line(f"{run_tag} config: {json.dumps(cfg.to_dict())}")

    train_ds, val_ds, test_ds, vocab = data_mod.load_data(cfg)
    model = (GeometricLM(cfg) if args.model == "geo" else BaselineLM(cfg)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log_line(
        f"{run_tag} params={n_params} train={len(train_ds)} val={len(val_ds)} "
        f"test={len(test_ds)} vocab={len(vocab)}"
    )

    if args.model == "geo":
        # Phase 1: pretrain (proxy geometric target)
        log_line(f"{run_tag} === phase 1: pretrain ({cfg.pretrain_epochs} epochs) ===")
        r1 = train_phase(
            model, cfg, train_ds, val_ds, device, run_tag,
            "pretrain", use_store=False, epochs=cfg.pretrain_epochs,
            ckpt_name=f"{run_tag}_pretrain_best.pt",
        )
        # Phase 2: KMeans store initialization (claim 16, [0230])
        log_line(f"{run_tag} === phase 2: KMeans store init (n={cfg.kmeans_samples}) ===")
        Q, targets = collect_next_points(model, train_ds, cfg, device, cfg.kmeans_samples)
        model.store.initialize(Q, targets, cfg, seed=cfg.seed)
        log_line(
            f"{run_tag} store initialized: C={cfg.C} clusters, "
            f"max_dist={float(model.store.max_dist):.4f}, "
            f"words/cluster avg={len(vocab) / cfg.C:.1f}"
        )
        # Phase 3: finetune (real store)
        log_line(f"{run_tag} === phase 3: finetune ({cfg.finetune_epochs} epochs) ===")
        r3 = train_phase(
            model, cfg, train_ds, val_ds, device, run_tag,
            "finetune", use_store=True, epochs=cfg.finetune_epochs,
            ckpt_name=f"{run_tag}_best.pt",
        )
        result = {
            "pretrain": r1,
            "finetune": r3,
            "best_val_ppl": r3["best_val_ppl"],
            "best_epoch": r3["best_epoch"],
        }
    else:
        total_epochs = cfg.pretrain_epochs + cfg.finetune_epochs
        log_line(f"{run_tag} === training ({total_epochs} epochs) ===")
        result = train_phase(
            model, cfg, train_ds, val_ds, device, run_tag,
            "train", use_store=True, epochs=total_epochs,
            ckpt_name=f"{run_tag}_best.pt",
        )

    test_ppl = evaluate_ppl(model, test_ds, device)
    log_line(
        f"{run_tag} DONE best_val_ppl={result['best_val_ppl']:.4f} "
        f"(epoch {result['best_epoch']}) test_ppl={test_ppl:.4f}"
    )

    # save the final checkpoint with the vocab
    ckpt_dir = CKPT_ROOT / run_tag
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "vocab": vocab,
            "epoch": result["best_epoch"],
            "val_ppl": result["best_val_ppl"],
            "test_ppl": test_ppl,
        },
        ckpt_dir / f"{run_tag}_final.pt",
    )

    out_dir = RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "model": args.model,
        "run_tag": run_tag,
        "config": cfg.to_dict(),
        "n_params": n_params,
        "test_ppl": test_ppl,
        **result,
    }
    (out_dir / f"train_{run_tag}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
