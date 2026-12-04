"""Metric generation for the v2 prototype (task section 3).

Usage (from repo root), after training:
  python3 prototype_v2/evaluate.py --model geo
  python3 prototype_v2/evaluate.py --model baseline

Writes/merges JSON files in ``prototype_v2/results/``:
  test_accuracy.json, ood_auroc.json, ece.json, geometric_query.json,
  summary.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prototype_v2 import data as data_mod  # noqa: E402
from prototype_v2 import geometry  # noqa: E402
from prototype_v2.config import Config  # noqa: E402
from prototype_v2.metrics import accuracy, auroc, expected_calibration_error  # noqa: E402
from prototype_v2.model import BaselineSoftmax, GeometricConvergenceSystem  # noqa: E402
from prototype_v2.train import get_device, log_line, run_tag_for  # noqa: E402

RESULTS_DIR = ROOT / "prototype_v2" / "results"


def load_model(kind: str, cfg: Config, device: torch.device) -> torch.nn.Module:
    """Load the trained best checkpoint for kind in {geo, baseline}."""
    run_tag = run_tag_for(kind, cfg)
    path = ROOT / "prototype_v2" / "checkpoints" / run_tag / f"{run_tag}_best.pt"
    ckpt = torch.load(path, map_location=device)
    model = (
        GeometricConvergenceSystem(cfg) if kind == "geo" else BaselineSoftmax(cfg)
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def collect_geo(
    model: GeometricConvergenceSystem, ds, device: torch.device, batch_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """(k_star, conf, sigma, d_min, labels) over a dataset, all on CPU.

    ``labels`` is None when the dataset yields (ids, mask) pairs without labels
    (e.g. the corrupted OOD set).
    """
    model.eval()
    ks: list[torch.Tensor] = []
    confs: list[torch.Tensor] = []
    sigmas: list[torch.Tensor] = []
    dmins: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    with torch.no_grad():
        for item in DataLoader(ds, batch_size=batch_size):
            ids, mask = item[0].to(device), item[1].to(device)
            out = model(ids, mask)
            ks.append(out.k_star.cpu())
            confs.append(out.conf.cpu())
            sigmas.append(out.variance.sqrt().cpu())
            dmins.append(out.distances.min(dim=-1).values.cpu())
            if len(item) >= 3:
                labs.append(item[2])
    return (
        torch.cat(ks),
        torch.cat(confs),
        torch.cat(sigmas),
        torch.cat(dmins),
        torch.cat(labs) if labs else None,
    )


def collect_baseline(
    model: BaselineSoftmax, ds, device: torch.device, batch_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(k_star, max-softmax-prob, labels) over a dataset, all on CPU."""
    model.eval()
    ks: list[torch.Tensor] = []
    probs: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    with torch.no_grad():
        for ids, mask, lab in DataLoader(ds, batch_size=batch_size):
            ids, mask = ids.to(device), mask.to(device)
            logits = model(ids, mask)
            p = torch.softmax(logits, dim=-1)
            ks.append(logits.argmax(dim=-1).cpu())
            probs.append(p.max(dim=-1).values.cpu())
            labs.append(lab)
    return torch.cat(ks), torch.cat(probs), torch.cat(labs)


class OODDataset(Dataset):
    """Pre-corrupted (input_ids, mask) pairs for OOD scoring."""

    def __init__(self, items: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.items[i]


def _pad(ids: list[int], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a token list to ``max_len``; return (input_ids, mask)."""
    L = len(ids)
    input_ids = torch.tensor(ids + [0] * (max_len - L), dtype=torch.long)
    mask = torch.tensor([True] * L + [False] * (max_len - L), dtype=torch.bool)
    return input_ids, mask


def make_ood_sets(
    test_ds, vocab: dict[str, int], vocab_size: int, n_per: int, seed: int = 42
) -> dict[str, OODDataset]:
    """One OOD set per corruption variant (strengthened OOD test, task 2).

    Variants (all reported -> no cherry-picking of the best-looking set):
      * ``shuffle``: permute valid tokens (in-domain, order destroyed).
      * ``replace``: replace 30% of valid tokens with random content words.
      * ``heavy``:   replace 100% of valid tokens (heavier in-domain).
      * ``char``:    character-level noise -> OOV words -> ``<unk>`` (heavier).
      * ``domain``:  AG News headlines, a different domain (true domain shift).

    The spec [0188] defines the OOD flag but NOT the OOD test set; choosing
    corruptions/domains is a design decision. Reporting every variant (not just
    the best) is the documented mitigation of the cherry-picking risk.
    """
    rng = random.Random(seed)
    max_len = test_ds.max_len
    n = len(test_ds)
    sets: dict[str, OODDataset] = {}

    items = []
    for i in range(n_per):
        ids, mask, _ = test_ds[i]
        items.append((data_mod.corrupt_shuffle(ids, mask, rng), mask))
    sets["shuffle"] = OODDataset(items)

    items = []
    for i in range(n_per):
        ids, mask, _ = test_ds[n - 1 - i]
        items.append((data_mod.corrupt_replace(ids, mask, vocab_size, rng, frac=0.3), mask))
    sets["replace"] = OODDataset(items)

    items = []
    for i in range(n_per):
        ids, mask, _ = test_ds[i]
        items.append((data_mod.corrupt_heavy(ids, mask, vocab_size, rng), mask))
    sets["heavy"] = OODDataset(items)

    items = []
    for i in range(n_per):
        text = test_ds.pairs[i][0]
        ids = data_mod.corrupt_char(text, vocab, max_len, rng)
        items.append(_pad(ids, max_len))
    sets["char"] = OODDataset(items)

    ag_texts = data_mod.load_ag_news(n_per)
    items = [_pad(data_mod.tokenize(t, vocab, max_len), max_len) for t in ag_texts]
    sets["domain"] = OODDataset(items)

    return sets


def ood_thresholds(
    model: GeometricConvergenceSystem, val_ds, device: torch.device, cfg: Config
) -> tuple[float, float]:
    """(sigma_thr, d_thr) = cfg.ood_quantile quantiles of in-distribution val scores.

    The spec [0188] uses thresholds but does not fix how to set them; the
    quantile-of-validation choice is documented in the report.
    """
    _, _, sigmas, dmins, _ = collect_geo(model, val_ds, device)
    q = cfg.ood_quantile
    return float(torch.quantile(sigmas, q).item()), float(torch.quantile(dmins, q).item())


def ood_scores(
    model: torch.nn.Module, ds, device: torch.device, sigma_thr: float, d_thr: float
) -> np.ndarray:
    """OOD score over a dataset (higher = more OOD).

    geo model: spec score [0188] in continuous form,
    max(sigma/sigma_thr, d_min/d_thr).
    baseline: energy score E = -logsumexp(logits) (patent comparison [0285]).
    """
    if isinstance(model, GeometricConvergenceSystem):
        _, _, sigmas, dmins, _ = collect_geo(model, ds, device)
        s = geometry.ood_score(sigmas, dmins, torch.tensor(sigma_thr), torch.tensor(d_thr))
        return s.numpy()
    scores: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for item in DataLoader(ds, batch_size=128):
            ids, mask = item[0].to(device), item[1].to(device)
            logits = model(ids, mask)
            scores.append(-torch.logsumexp(logits, dim=-1).cpu())
    return torch.cat(scores).numpy()


def ood_aurocs(
    model: torch.nn.Module,
    id_scores: np.ndarray,
    ood_sets: dict[str, OODDataset],
    device: torch.device,
    sigma_thr: float,
    d_thr: float,
) -> tuple[float, dict[str, float]]:
    """Combined AUROC + per-variant AUROC over the OOD sets (no cherry-picking).

    Returns:
        (combined_auroc, {variant_name: auroc}).
    """
    per_variant: dict[str, float] = {}
    all_ood: list[np.ndarray] = []
    for name, ood_ds in ood_sets.items():
        sc = ood_scores(model, ood_ds, device, sigma_thr, d_thr)
        all_ood.append(sc)
        per_variant[name] = auroc(
            np.concatenate([id_scores, sc]),
            np.concatenate([np.zeros(len(id_scores)), np.ones(len(sc))]),
        )
    all_ood = np.concatenate(all_ood)
    combined = auroc(
        np.concatenate([id_scores, all_ood]),
        np.concatenate([np.zeros(len(id_scores)), np.ones(len(all_ood))]),
    )
    return combined, per_variant


def geometric_query_eval(
    model: GeometricConvergenceSystem,
    ds,
    cfg: Config,
    device: torch.device,
    max_examples: int | None = None,
) -> dict:
    """Geometric Query (spec section E [0195]-[0204]) over a dataset.

    For each example: remove each valid point from P_0, re-run the full T-step
    evolution, compare the final state (decision, variance, confidence).
    Rates are reported per removal (over all (example, token) pairs) and per
    example (fraction of examples with at least one such removal).
    """
    model.eval()
    n_ex = n_rem = 0
    flips = var_inc = conf_dec = 0
    ex_flip = ex_var = ex_conf = 0
    crit_total = 0
    with torch.no_grad():
        for i in range(len(ds)):
            if max_examples is not None and i >= max_examples:
                break
            ids, mask, _ = ds[i]
            ids, mask = ids.to(device), mask.to(device)
            out = model(ids.unsqueeze(0), mask.unsqueeze(0), return_clouds=True)
            res = geometry.geometric_query_example(
                out.P0[0], mask, model.evolve, model.attractors(), cfg.delta_var, cfg.delta_conf
            )
            if res is None:
                continue
            n_ex += 1
            n_rem += res["n_tokens"]
            flips += int(res["flip"].sum())
            var_inc += int(res["var_increase"].sum())
            conf_dec += int(res["conf_decrease"].sum())
            ex_flip += int(bool(res["flip"].any()))
            ex_var += int(bool(res["var_increase"].any()))
            ex_conf += int(bool(res["conf_decrease"].any()))
            crit_total += int(res["critical"].sum())
    if n_ex == 0:
        return {"n_examples": 0}
    return {
        "n_examples": n_ex,
        "n_removals": n_rem,
        "decision_flip_rate_per_removal": flips / n_rem,
        "decision_flip_rate_per_example": ex_flip / n_ex,
        "variance_increase_rate_per_removal": var_inc / n_rem,
        "variance_increase_rate_per_example": ex_var / n_ex,
        "confidence_decrease_rate_per_removal": conf_dec / n_rem,
        "confidence_decrease_rate_per_example": ex_conf / n_ex,
        "avg_critical_tokens_per_example": crit_total / n_ex,
        "critical_definition": "decision flip OR variance increase > delta_var (spec [0287])",
        "delta_var": cfg.delta_var,
        "delta_conf": cfg.delta_conf,
    }


def merge_json(path: Path, updates: dict) -> None:
    """Merge ``updates`` into the JSON file at ``path`` (create if missing)."""
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(updates)
    path.write_text(json.dumps(data, indent=2))


def write_summary() -> None:
    """Rebuild summary.json from the per-metric files (whichever exist)."""
    summary: dict = {}
    for name in ("test_accuracy", "ood_auroc", "ece", "geometric_query"):
        p = RESULTS_DIR / f"{name}.json"
        if p.exists():
            summary[name] = json.loads(p.read_text())
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["geo", "baseline"], required=True)
    ap.add_argument("--n-query", type=int, default=None, help="geometric query examples (default: full test)")
    args = ap.parse_args()

    cfg = Config()
    device = get_device()
    run_tag = run_tag_for(args.model, cfg)
    log_line(f"=== {run_tag} evaluate start ===")
    _, val_ds, test_ds, vocab = data_mod.load_data(cfg)
    model = load_model(args.model, cfg, device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    n_ood = min(len(test_ds), 2000)
    n_per = max(1, n_ood // 5)  # OOD examples per corruption variant
    ood_sets = make_ood_sets(test_ds, vocab, len(vocab), n_per)

    if args.model == "geo":
        ks, confs, sigmas, dmins, labs = collect_geo(model, test_ds, device)
        acc = accuracy(ks, labs)
        ece = expected_calibration_error(confs, ks == labs)
        thr_s, thr_d = ood_thresholds(model, val_ds, device, cfg)
        id_scores = ood_scores(model, test_ds, device, thr_s, thr_d)
        a, per_variant = ood_aurocs(model, id_scores, ood_sets, device, thr_s, thr_d)
        merge_json(
            RESULTS_DIR / "test_accuracy.json",
            {"prototype": {"test_acc": acc, "n_test": len(test_ds), "run_tag": run_tag}},
        )
        merge_json(
            RESULTS_DIR / "ood_auroc.json",
            {
                "prototype": {
                    "auroc": a,
                    "per_variant": per_variant,
                    "sigma_thr": thr_s,
                    "d_thr": thr_d,
                    "n_id": len(id_scores),
                    "n_ood_per_variant": n_per,
                    "cherry_picking_note": (
                        "spec [0188] defines the OOD flag but not the OOD test set; "
                        "all corruption/domain variants are reported (no best-set selection)"
                    ),
                }
            },
        )
        merge_json(RESULTS_DIR / "ece.json", {"prototype": {"ece": ece, "n_bins": 15, "n_test": len(test_ds)}})
        q = geometric_query_eval(model, test_ds, cfg, device, max_examples=args.n_query)
        merge_json(RESULTS_DIR / "geometric_query.json", {"prototype": q})
        log_line(
            f"{run_tag} evaluate: test_acc={acc:.4f} ood_auroc={a:.4f} "
            f"per_variant={json.dumps(per_variant)} ece={ece:.4f} "
            f"query_examples={q.get('n_examples', 0)}"
        )
    else:
        ks, probs, labs = collect_baseline(model, test_ds, device)
        acc = accuracy(ks, labs)
        ece = expected_calibration_error(probs, ks == labs)
        id_sc = ood_scores(model, test_ds, device, 0.0, 0.0)
        a, per_variant = ood_aurocs(model, id_sc, ood_sets, device, 0.0, 0.0)
        merge_json(
            RESULTS_DIR / "test_accuracy.json",
            {"baseline": {"test_acc": acc, "n_test": len(test_ds), "run_tag": run_tag}},
        )
        merge_json(
            RESULTS_DIR / "ood_auroc.json",
            {
                "baseline_energy": {
                    "auroc": a,
                    "per_variant": per_variant,
                    "n_id": len(id_sc),
                    "n_ood_per_variant": n_per,
                }
            },
        )
        merge_json(RESULTS_DIR / "ece.json", {"baseline": {"ece": ece, "n_bins": 15, "n_test": len(test_ds)}})
        log_line(
            f"{run_tag} evaluate: test_acc={acc:.4f} energy_auroc={a:.4f} "
            f"per_variant={json.dumps(per_variant)} ece={ece:.4f}"
        )

    write_summary()
    log_line(f"=== {run_tag} evaluate done ===")


if __name__ == "__main__":
    main()
