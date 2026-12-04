"""Metric generation for the v2 prototype Experiment 2 (WikiText-2 LM).

Usage (from repo root), after training:
  python3 prototype_v2/lm/evaluate.py --model geo
  python3 prototype_v2/lm/evaluate.py --model baseline

Writes/merges JSON files in ``prototype_v2/results/``:
  lm_test_ppl.json, lm_geometric_accuracy.json, lm_ood_auroc.json,
  lm_ece.json, lm_head_params.json

Metrics (honest framing, see the report):
  * ``test_ppl``: perplexity of the SHARED word head (the geometric lookup
    emits discrete tokens, not a distribution, so PPL is measured on the
    word head that the hybrid loss [0227] trains alongside it).
  * ``geometric_accuracy``: top-1 next-token accuracy of the claimed
    inference path (geometric lookup, word head removed, claim 20).
  * ``ood_auroc``: d_min (distance to the nearest word attractor, claim 18)
    per sequence; in-distribution = test set, OOD = 5 corruption/domain
    variants (all reported -> no cherry-picking).
  * ``ece``: expected calibration error of the confidence (claim 17) against
    geometric-lookup correctness on the test set.
  * ``head_params``: output-head parameter counts (efficiency, [0221]).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from prototype_v2 import data as data_mod  # noqa: E402
from prototype_v2.metrics import accuracy, auroc, expected_calibration_error  # noqa: E402
from prototype_v2.train import get_device, log_line  # noqa: E402
from prototype_v2.lm import data as lm_data  # noqa: E402
from prototype_v2.lm.config import LMConfig  # noqa: E402
from prototype_v2.lm.model import BaselineLM, GeometricLM  # noqa: E402
from prototype_v2.lm.train import evaluate_ppl  # noqa: E402

CKPT_ROOT = ROOT / "prototype_v2" / "checkpoints"
RESULTS_DIR = ROOT / "prototype_v2" / "results"
_TOKEN_RE = re.compile(r"[a-z']+")
_PAD, _UNK = 0, 1


class LMOODDataset(Dataset):
    """Pre-corrupted (input_ids, mask) pairs for OOD scoring."""

    def __init__(self, items: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.items[i]


def _char_noise(word: str, rng: random.Random) -> str:
    """One random character-level edit (substitute / delete / insert / swap)."""
    if not word:
        return word
    i = rng.randrange(len(word))
    op = rng.randrange(4)
    if op == 0:  # substitute
        return word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i + 1 :]
    if op == 1:  # delete
        w = word[:i] + word[i + 1 :]
        return w if w else "a"
    if op == 2:  # insert
        return word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i:]
    j = rng.randrange(len(word))  # swap
    if i == j:
        j = (i + 1) % len(word)
    chars = list(word)
    chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


def make_lm_ood_sets(
    test_ds: lm_data.LMDataset,
    vocab: dict[str, int],
    cfg: LMConfig,
    n_per: int,
    seed: int = 42,
) -> dict[str, LMOODDataset]:
    """One OOD set per corruption variant (same 5 variants as Experiment 1).

    * ``shuffle``: permute the tokens of each sequence (order destroyed).
    * ``replace``: replace 30% of tokens with random content words.
    * ``heavy``:   replace 100% of tokens (heavier in-domain).
    * ``char``:    character-level noise -> OOV words -> ``<unk>`` (heavier).
    * ``domain``:  AG News text, a different domain (true domain shift).

    The spec [0188] defines the OOD flag but NOT the OOD test set; choosing
    corruptions/domains is a design decision. Reporting every variant (not
    just the best) is the documented mitigation of the cherry-picking risk.
    """
    rng = random.Random(seed)
    max_len = cfg.max_len
    inv_vocab = {i: w for w, i in vocab.items() if i >= 2}
    content_ids = list(inv_vocab)
    n = len(test_ds)
    sets: dict[str, LMOODDataset] = {}

    items = []
    for i in range(n_per):
        ids, mask, _ = test_ds[i]
        perm = ids.tolist()
        rng.shuffle(perm)
        items.append((torch.tensor(perm, dtype=torch.long), mask))
    sets["shuffle"] = LMOODDataset(items)

    items = []
    for i in range(n_per):
        ids, mask, _ = test_ds[n - 1 - i]
        out = [rng.choice(content_ids) if rng.random() < 0.3 else x for x in ids.tolist()]
        items.append((torch.tensor(out, dtype=torch.long), mask))
    sets["replace"] = LMOODDataset(items)

    items = []
    for i in range(n_per):
        ids, mask, _ = test_ds[i]
        out = [rng.choice(content_ids) for _ in ids.tolist()]
        items.append((torch.tensor(out, dtype=torch.long), mask))
    sets["heavy"] = LMOODDataset(items)

    items = []
    for i in range(n_per):
        ids, mask, _ = test_ds[i]
        out = []
        for x in ids.tolist():
            if x >= 2 and x in inv_vocab:
                out.append(vocab.get(_char_noise(inv_vocab[x], rng), _UNK))
            else:
                out.append(_UNK)
        items.append((torch.tensor(out, dtype=torch.long), mask))
    sets["char"] = LMOODDataset(items)

    ag_texts = data_mod.load_ag_news(n_per)
    stream: list[int] = []
    for t in ag_texts:
        stream.extend(vocab.get(w, _UNK) for w in _TOKEN_RE.findall(t.lower()))
    seqs = [stream[i : i + max_len] for i in range(0, len(stream) - max_len + 1, max_len)]
    seqs = seqs[:n_per]
    items = [
        (torch.tensor(s, dtype=torch.long), torch.ones(max_len, dtype=torch.bool))
        for s in seqs
    ]
    sets["domain"] = LMOODDataset(items)

    return sets


def dmin_scores(
    model: GeometricLM, ds, device: torch.device, batch_size: int = 64
) -> np.ndarray:
    """Per-sequence mean d_min over valid positions (higher = more OOD)."""
    model.eval()
    scores: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size):
            ids, mask = batch[0].to(device), batch[1].to(device)
            _, _, d_min = model.predict(ids, mask)  # (B, L)
            m = mask.float()
            s = (d_min * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
            scores.append(s.cpu())
    return torch.cat(scores).numpy()


def energy_scores(
    model: BaselineLM, ds, device: torch.device, batch_size: int = 64
) -> np.ndarray:
    """Per-sequence mean energy score E = -logsumexp(logits) (baseline OOD)."""
    model.eval()
    scores: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size):
            ids, mask = batch[0].to(device), batch[1].to(device)
            logits = model(ids, mask)
            e = -torch.logsumexp(logits, dim=-1)  # (B, L)
            m = mask.float()
            s = (e * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
            scores.append(s.cpu())
    return torch.cat(scores).numpy()


def collect_geo_lookup(
    model: GeometricLM, ds, device: torch.device, batch_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(tokens, conf, labels) over valid positions, all on CPU."""
    model.eval()
    toks: list[torch.Tensor] = []
    confs: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    with torch.no_grad():
        for ids, mask, labels in DataLoader(ds, batch_size=batch_size):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            tokens, conf, _ = model.predict(ids, mask)
            valid = labels != -100
            toks.append(tokens[valid].cpu())
            confs.append(conf[valid].cpu())
            labs.append(labels[valid].cpu())
    return torch.cat(toks), torch.cat(confs), torch.cat(labs)


def collect_baseline(
    model: BaselineLM, ds, device: torch.device, batch_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(argmax tokens, max softmax prob, labels) over valid positions."""
    model.eval()
    ks: list[torch.Tensor] = []
    probs: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    with torch.no_grad():
        for ids, mask, labels in DataLoader(ds, batch_size=batch_size):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            logits = model(ids, mask)
            p = torch.softmax(logits, dim=-1)
            ks.append(logits.argmax(dim=-1).cpu())
            probs.append(p.max(dim=-1).values.cpu())
            labs.append(labels.cpu())
    ks, probs, labs = torch.cat(ks), torch.cat(probs), torch.cat(labs)
    valid = labs != -100
    return ks[valid], probs[valid], labs[valid]


def load_model(
    model_type: str, cfg: LMConfig, device: torch.device
) -> tuple[torch.nn.Module, dict]:
    """Load the final checkpoint (model weights + vocab) for a run tag."""
    run_tag = cfg.tag + ("_baseline" if model_type == "baseline" else "")
    ckpt = torch.load(CKPT_ROOT / run_tag / f"{run_tag}_final.pt", map_location=device)
    model = (GeometricLM(cfg) if model_type == "geo" else BaselineLM(cfg)).to(device)
    if model_type == "geo":
        # cluster_word_ids is a variable-length buffer (C, W_max) whose shape
        # is set at store-init time; resize it to the checkpoint's shape before
        # the strict load, and restore the initialized flag (a plain attribute,
        # not part of the state_dict).
        model.store.cluster_word_ids = ckpt["model"]["store.cluster_word_ids"].to(device)
        model.store.initialized = True
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def merge_json(path: Path, updates: dict) -> None:
    """Merge ``updates`` into the JSON file at ``path`` (create if missing)."""
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(updates)
    path.write_text(json.dumps(data, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["geo", "baseline"], required=True)
    args = ap.parse_args()

    cfg = LMConfig()
    device = get_device()
    run_tag = cfg.tag + ("_baseline" if args.model == "baseline" else "")
    log_line(f"=== {run_tag} evaluate start ===")
    _, val_ds, test_ds, vocab = lm_data.load_data(cfg)
    model, ckpt = load_model(args.model, cfg, device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    n_ood = min(len(test_ds), 2000)
    n_per = max(1, n_ood // 5)  # OOD sequences per corruption variant
    ood_sets = make_lm_ood_sets(test_ds, vocab, cfg, n_per)

    if args.model == "geo":
        ppl = evaluate_ppl(model, test_ds, device)
        toks, confs, labs = collect_geo_lookup(model, test_ds, device)
        acc = accuracy(toks, labs)
        ece = expected_calibration_error(confs, toks == labs)
        id_scores = dmin_scores(model, test_ds, device)
        per_variant: dict[str, float] = {}
        all_ood: list[np.ndarray] = []
        for name, ood_ds in ood_sets.items():
            sc = dmin_scores(model, ood_ds, device)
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
        head = model.count_output_head_params()
        merge_json(
            RESULTS_DIR / "lm_test_ppl.json",
            {"prototype": {"test_ppl": ppl, "run_tag": run_tag}},
        )
        merge_json(
            RESULTS_DIR / "lm_geometric_accuracy.json",
            {
                "prototype": {
                    "test_acc": acc,
                    "n_test_positions": int(toks.numel()),
                    "run_tag": run_tag,
                }
            },
        )
        merge_json(
            RESULTS_DIR / "lm_ood_auroc.json",
            {
                "prototype": {
                    "auroc": combined,
                    "per_variant": per_variant,
                    "n_id": len(id_scores),
                    "n_ood_per_variant": n_per,
                    "cherry_picking_note": (
                        "spec [0188] defines the OOD flag but not the OOD test set; "
                        "all corruption/domain variants are reported (no best-set selection)"
                    ),
                }
            },
        )
        merge_json(
            RESULTS_DIR / "lm_ece.json",
            {"prototype": {"ece": ece, "n_bins": 15, "n_test_positions": int(toks.numel())}},
        )
        merge_json(RESULTS_DIR / "lm_head_params.json", {"prototype": head})
        log_line(
            f"{run_tag} evaluate: test_ppl={ppl:.4f} geo_acc={acc:.4f} "
            f"ood_auroc={combined:.4f} per_variant={json.dumps(per_variant)} "
            f"ece={ece:.4f}"
        )
    else:
        ppl = evaluate_ppl(model, test_ds, device)
        ks, probs, labs = collect_baseline(model, test_ds, device)
        acc = accuracy(ks, labs)
        ece = expected_calibration_error(probs, ks == labs)
        id_sc = energy_scores(model, test_ds, device)
        per_variant = {}
        all_ood = []
        for name, ood_ds in ood_sets.items():
            sc = energy_scores(model, ood_ds, device)
            all_ood.append(sc)
            per_variant[name] = auroc(
                np.concatenate([id_sc, sc]),
                np.concatenate([np.zeros(len(id_sc)), np.ones(len(sc))]),
            )
        all_ood = np.concatenate(all_ood)
        combined = auroc(
            np.concatenate([id_sc, all_ood]),
            np.concatenate([np.zeros(len(id_sc)), np.ones(len(all_ood))]),
        )
        merge_json(
            RESULTS_DIR / "lm_test_ppl.json",
            {"baseline": {"test_ppl": ppl, "run_tag": run_tag}},
        )
        merge_json(
            RESULTS_DIR / "lm_geometric_accuracy.json",
            {"baseline": {"test_acc": acc, "n_test_positions": int(ks.numel()), "run_tag": run_tag}},
        )
        merge_json(
            RESULTS_DIR / "lm_ood_auroc.json",
            {
                "baseline_energy": {
                    "auroc": combined,
                    "per_variant": per_variant,
                    "n_id": len(id_sc),
                    "n_ood_per_variant": n_per,
                }
            },
        )
        merge_json(
            RESULTS_DIR / "lm_ece.json",
            {"baseline": {"ece": ece, "n_bins": 15, "n_test_positions": int(ks.numel())}},
        )
        log_line(
            f"{run_tag} evaluate: test_ppl={ppl:.4f} acc={acc:.4f} "
            f"energy_auroc={combined:.4f} per_variant={json.dumps(per_variant)} "
            f"ece={ece:.4f}"
        )

    log_line(f"=== {run_tag} evaluate done ===")


if __name__ == "__main__":
    main()
